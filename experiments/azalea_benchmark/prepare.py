"""Fetch the pinned Azalea source and pretrained policy for the local benchmark."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


REVISION = "aea0e6f76f2d76e2c527163c88268c5a6e7dfd8b"
UPSTREAM = "https://github.com/jseppanen/azalea.git"
RUNTIME = Path(".cache/hex-experiment/azalea-runtime")
SOURCE = RUNTIME / f"azalea-{REVISION}"
CHECKPOINT = SOURCE / "models/hex11-20180712-3362.policy.pth"
CHECKPOINT_SHA256 = "ad2adbdbd6a219a3b6c3105f566366de80b22a6055b6fcae764ed0deb73c6510"
COMPATIBILITY_EDITS = (
    ("game/hex.py", "from numba import njit, jitclass, int32",
     "from numba import njit, int32\nfrom numba.experimental import jitclass"),
    ("network.py", "v.view(v.size(0), -1)", "v.flatten(1)"),
    ("network.py", "p.view(p.size(0), -1)", "p.flatten(1)"),
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def adapt(checkout):
    for file, old, new in COMPATIBILITY_EDITS:
        path = checkout / "azalea" / file
        text = path.read_text()
        if text.count(new) == 1 and old not in text:
            continue
        if text.count(old) != 1:
            raise ValueError(f"Could not adapt Azalea source file {file}")
        path.write_text(text.replace(old, new))


def prepare(repository):
    if SOURCE.exists():
        if digest(CHECKPOINT) != CHECKPOINT_SHA256:
            raise ValueError("Existing Azalea checkpoint did not match its pinned SHA-256")
        adapt(SOURCE)
        print(f"Azalea already prepared in {SOURCE}")
        return
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RUNTIME) as temporary:
        checkout = Path(temporary)
        subprocess.run(["git", "init", "--quiet"], cwd=checkout, check=True)
        remote = str(repository.resolve()) if repository is not None else UPSTREAM
        subprocess.run(["git", "fetch", "--quiet", "--depth=1", remote, REVISION], cwd=checkout, check=True)
        subprocess.run(["git", "checkout", "--quiet", "--detach", REVISION], cwd=checkout, check=True)
        if digest(checkout / CHECKPOINT.relative_to(SOURCE)) != CHECKPOINT_SHA256:
            raise ValueError("Azalea checkpoint did not match its pinned SHA-256")
        adapt(checkout)
        shutil.rmtree(checkout / ".git")
        checkout.rename(SOURCE)
    print(f"Prepared Azalea in {SOURCE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, help="use a local Azalea Git checkout as the source")
    prepare(parser.parse_args().repository)
