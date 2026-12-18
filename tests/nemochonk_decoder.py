"""Run the C++ decoder harness without installing vision or HTTP dependencies."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def check_decoder(work):
    src = ROOT/"engine/nemochonk"
    request = (src/"serve.inc").read_text().split("static int serve(")[0]
    model = (src/"nemochonk.mm").read_text()
    prompt = model[model.index("void Model::discard_prompt("):model.index("void Model::reset(")]
    state_and_validate = model[model.index("void Model::save("):model.index("void Model::step(")]
    methods = model[model.index("Tokens Model::draft_multi("):].split("} // namespace")[0]
    (work/"decoder_methods.inc").write_text(request + prompt + state_and_validate + methods.replace("@autoreleasepool", ""))
    exe = work/"decoder"
    subprocess.run([os.environ.get("CXX") or "c++", "-std=c++20", "-I", ROOT, "-I", work,
                    ROOT/"tests/nemochonk_decoder.cpp", "-o", exe], check=True)
    subprocess.run([exe], check=True, stdout=subprocess.DEVNULL, cwd=work)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check_decoder(Path(tmp))
