import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    cmd = [sys.executable, os.path.join(HERE, "run.py"), "--stages", "demos,drl"] + sys.argv[1:]
    r = subprocess.run(cmd, cwd=HERE)
    raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
