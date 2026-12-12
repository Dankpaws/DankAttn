"""Real Inkling tokenizer and HTTP server with deterministic scripted engine replies."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]


def main(pack):
    tok = Tokenizer.from_file(str(pack / "tokenizer.json"))
    ids = tok.encode("<|message_model|><|content_thinking|>reason<|end_message|>"
                     "<|message_model|><|content_text|>answer<|end_message|>"
                     "<|content_model_end_sampling|>", add_special_tokens=False).ids
    with tempfile.TemporaryDirectory() as d:
        engine = Path(d, "engine")
        shutil.copy(ROOT / "tests/fake/fake_engine.py", engine)
        engine.chmod(0o700)
        replies = Path(d, "replies.json")
        replies.write_text(json.dumps([ids]))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen([sys.executable, str(ROOT / "server/inkling2_server.py"),
                                 "--pack", str(pack), "--engine", str(engine), "--port", str(port)],
                                env=dict(os.environ, FAKE_REPLIES=str(replies)))
        try:
            for _ in range(100):
                try:
                    with urlopen(base+"/health", timeout=1):
                        break
                except OSError:
                    if proc.poll() is not None:
                        raise RuntimeError("server exited")
                    time.sleep(.1)
            else:
                raise TimeoutError("waiting for server")
            for stream in [False, True]:
                payload = dict(messages=[dict(role="user", content="hi")], stream=stream, max_tokens=64, n=2)
                req = Request(base+"/v1/chat/completions", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
                with urlopen(req, timeout=10) as r:
                    text = r.read().decode()
                if stream:
                    parts = [json.loads(s[6:])["choices"][0] for s in text.splitlines()
                             if s.startswith("data: ") and s != "data: [DONE]"]
                    output = [tuple("".join(c["delta"].get(key, "") for c in parts if c["index"] == i)
                                    for key in ("reasoning_content", "content")) for i in range(2)]
                else:
                    output = [(c["message"].get("reasoning_content"), c["message"]["content"])
                              for c in json.loads(text)["choices"]]
                print(f"stream={stream} {output}")
                if output != [("reason", "answer")] * 2:
                    raise RuntimeError("Inkling channel mismatch")
        finally:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
