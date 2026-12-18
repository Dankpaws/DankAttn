"""Run with the Prime pack path to check mask pacing after a forced span."""
import os
import select
import struct
import subprocess
import sys


def check(pack):
    env = dict(os.environ, DANKATTN_NC_LANES="2", DANKATTN_CAP="4096")
    with subprocess.Popen(["build/dankattn-nemochonk", pack, "serve"], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as proc:
        def expect(rid, word):
            if not select.select([proc.stdout], [], [], 120)[0]:
                raise TimeoutError("waiting for engine")
            got = struct.unpack("<II", proc.stdout.read(8))
            assert got == (rid, word), got

        try:
            expect(0, 0xFFFFFFFD)
            proc.stdin.write(struct.pack("<4s8IffIQ", b"OPUS", 1, 3, 1, 1000, 1001,
                                         3, 64, 0, 0., 1., 0, 42))
            proc.stdin.write(struct.pack("<4sIII", b"OPFF", 1, 1, 1234))
            expect(1, 1234)
            proc.stdin.write(struct.pack("<4sIII", b"OPMK", 1, 1, 2345))
            expect(1, 2345)
            # No token may be sampled until we supply a new control.
            assert not select.select([proc.stdout], [], [], 0.25)[0], "mask reused"
            proc.stdin.write(struct.pack("<4sIII", b"OPMK", 1, 1, 3456))
            expect(1, 3456)
            expect(1, 0xFFFFFFFF)
            proc.stdin.close()
            assert proc.wait(timeout=15) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
    print("lane controls PASS")


if __name__ == "__main__":
    check(sys.argv[1])
