"""Start a front end on its own kernel-assigned TCP port for err_check.sh."""
from pathlib import Path
import runpy
import socket
import sys
from unittest.mock import patch

import uvicorn


def main(port_file, script, *args):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        host, port = listener.getsockname()

        # Run the real CLI, including its argument parsing and app setup.
        # Pass the reserved socket straight to Uvicorn. Closing it first
        # would give a concurrent test a chance to take the same port.
        def serve(app, **options):
            if (options.get("host"), options.get("port")) != (host, port):
                raise ValueError("expected the selected loopback address")
            server = uvicorn.Server(uvicorn.Config(app, **options))
            tmp = Path(port_file + ".tmp")
            tmp.write_text(f"{port}\n")
            tmp.replace(port_file)
            server.run(sockets=[listener])

        sys.path[0] = str(Path(script).resolve().parent)
        sys.argv = [script, *args, "--port", str(port)]
        with patch.object(uvicorn, "run", serve):
            runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main(*sys.argv[1:])
