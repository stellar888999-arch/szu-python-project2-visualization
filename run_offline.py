"""Reproduce Tasks 1–4 from the Windows wheels shipped in the repository."""

from pathlib import Path
import subprocess
import sys
import sysconfig
import venv


ROOT = Path(__file__).resolve().parent
VENV = ROOT / "tmp" / "offline-venv"
RESULTS = ROOT / "tmp" / "reproduction"


def main():
    if sys.version_info[:2] != (3, 12) or sysconfig.get_platform() != "win-amd64":
        print("The bundled wheels require 64-bit Python 3.12 for Windows.", file=sys.stderr)
        return 1

    python = VENV / "Scripts" / "python.exe"
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(VENV)

    subprocess.run(
        [str(python), "-I", "-m", "pip", "--isolated", "--disable-pip-version-check",
         "--no-cache-dir", "install", "--no-index", "--find-links", "vendor/wheels",
         "-r", "vendor/windows-cp312.txt"],
        cwd=ROOT,
        check=True,
    )

    runs = (
        ("main.py", "--completed", "--out", str(RESULTS / "outputs")),
        ("run_extensions.py", "--out", str(RESULTS / "outputs"),
         "--evidence", str(RESULTS / "evidence")),
        ("-m", "unittest", "discover", "-v"),
    )
    for args in runs:
        subprocess.run([str(python), *args], cwd=ROOT, check=True)

    print(f"Results: {RESULTS}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except KeyboardInterrupt:
        sys.exit(130)
