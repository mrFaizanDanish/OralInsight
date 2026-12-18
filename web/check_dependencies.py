"""Check that every package in requirements.txt is installed, and install the ones that are missing.

Run:  python check_dependencies.py            check and install what is missing
      python check_dependencies.py --check    only report, install nothing
Exit code 0 when everything needed is present at the end.
"""
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"


def wanted():
    for line in REQUIREMENTS.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, _, version = line.partition("==")
            yield name.strip(), version.strip()


def installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def pip(name, version):
    """On Linux the ordinary PyTorch brings several GB for NVIDIA cards: without such a card the small one is enough."""
    small = name in ("torch", "torchvision") and sys.platform == "linux" and not shutil.which("nvidia-smi")
    source = ["--index-url", "https://download.pytorch.org/whl/cpu"] if small else []
    return subprocess.call([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *source,
                            f"{name}=={version}" if version else name]) == 0


def main():
    only_check = "--check" in sys.argv
    if sys.version_info < (3, 12):
        print(f"Python 3.12 or newer is needed; this is {sys.version.split()[0]}.")
        return 1
    missing = []
    for name, version in wanted():
        have = installed(name)
        print(f"  {name:14s} {'installed ' + have if have else 'MISSING'}")
        if have is None:
            missing.append((name, version))
    if not missing:
        print("All packages are installed.")
        return 0
    if only_check:
        print("Missing:", ", ".join(name for name, _ in missing))
        return 1
    for name, version in missing:
        print(f"\nInstalling {name} ...", flush=True)
        # the tested version first; if this Python has no build of it, the newest one that fits
        if not (version and pip(name, version)) and not pip(name, ""):
            print(f"Could not install {name}. Check the internet connection and run this again.")
    still = [name for name, _ in missing if installed(name) is None]
    if still:
        print("\nStill missing:", ", ".join(still))
        return 1
    print("\nAll packages are installed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
