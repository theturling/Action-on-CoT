"""Install the pinned Linux training dependencies without visiting a package index.

Run with the existing Python that can import CUDA-enabled torch, numpy and PIL.
The new virtual environment gets the original site packages after its own pins.
"""

import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import venv
import zipfile
from pathlib import Path

SHA256 = "6ebea63aa42a4239a9bf07afed48e50a9a2e043eb6b0843a467c69d2582ea055"
SIZE = 41384500
MINORS = ("3.11", "3.12")


def verified(bundle):
    if bundle.stat().st_size != SIZE:
        raise ValueError("Incomplete wheel archive or Git LFS pointer")
    data = bundle.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Wheel archive does not match the release checksum")
    archive = zipfile.ZipFile(io.BytesIO(data))
    rows = json.loads(archive.read("manifest.json"))["wheels"]
    for r in rows:
        name = r["file"]
        if Path(name).name != name or not name.endswith(".whl"):
            raise ValueError("Invalid wheel path")
        if hashlib.sha256(archive.read(name)).hexdigest() != r["sha256"]:
            raise ValueError(f"Wheel hash mismatch for {name}")
    for minor in MINORS:
        names = [r["package"] for r in rows if minor in r["python"]]
        if len(names) != len(set(names)) or len(names) != 37:
            raise ValueError(f"Expected 37 pinned dependencies for Python {minor}")
    print(f"Verified {len(rows)} wheels, archive SHA-256 {SHA256}", flush=True)
    return archive, rows


def bootstrap(directory):
    """Run only in a fresh environment. The pure Python installer is itself pinned."""
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Expected a fresh virtual environment")
    wheels = sorted(directory.glob("*.whl"))
    [helper] = directory.glob("installer-*.whl")
    sys.path.insert(0, str(helper))
    from installer import install
    from installer.destinations import SchemeDictionaryDestination
    from installer.sources import WheelFile
    from installer.utils import get_launcher_kind

    scheme = sysconfig.get_paths()
    scheme["headers"] = str(Path(sys.prefix) / "include")
    destination = SchemeDictionaryDestination(
        scheme_dict=scheme,
        interpreter=sys.executable,
        script_kind=get_launcher_kind(),
    )
    for wheel in wheels:
        with WheelFile.open(wheel) as source:
            install(source, destination, {})


def prepare(target, archive, selected):
    # A nested venv normally loses access to the parent env's CUDA libraries.
    base = [
        str(Path(p).absolute())
        for p in sys.path
        if Path(p).name in ("site-packages", "dist-packages") and Path(p).is_dir()
    ]
    if not base or any("\n" in p or "\r" in p for p in base):
        raise ValueError("No usable parent site-packages directories")
    info = {"parent": sys.executable, "libraries": base, "bundle": SHA256}
    marker = target / ".aoc-runtime.json"
    python = target / "bin/python"
    if marker.exists() and json.loads(marker.read_text()) == info:
        return python
    if target.exists():
        raise FileExistsError(f"Choose a new --venv directory, preserving {target}")
    target.mkdir(parents=True)
    try:
        venv.EnvBuilder(symlinks=True, with_pip=False).create(target)
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            for r in selected:
                (Path(tmp) / r["file"]).write_bytes(archive.read(r["file"]))
            subprocess.run(
                [
                    python,
                    "-I",
                    "-c",
                    "import runpy,sys,pathlib; runpy.run_path(sys.argv[1])['bootstrap'](pathlib.Path(sys.argv[2]))",
                    Path(__file__).resolve(),
                    tmp,
                ],
                check=True,
            )
        site = Path(
            subprocess.check_output(
                [
                    python,
                    "-I",
                    "-c",
                    "import sysconfig; print(sysconfig.get_path('purelib'))",
                ],
                text=True,
            ).strip()
        )
        if not site.resolve().is_relative_to(target):
            raise RuntimeError("Unexpected installation prefix")
        (site / "aoc-parent.pth").write_text("\n".join(base) + "\n")
        marker.write_text(json.dumps(info, indent=2) + "\n")
    except BaseException:
        # Only the directory created by this invocation may be cleaned up.
        shutil.rmtree(target, ignore_errors=True)
        raise
    return python


def smoke(python, selected):
    imports = """
import sys, json
from importlib.metadata import version
from packaging.version import Version
for pkg, want in json.loads(sys.argv[1]).items():
    if version(pkg) != want:
        raise RuntimeError(f"Wrong version of {pkg}, expected {want}")
import torch, numpy, PIL, accelerate
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration
for pkg, minimum in [('torch', '2.8'), ('numpy','1.26'), ('Pillow','10.0.1')]:
    if Version(version(pkg)) < Version(minimum):
        raise RuntimeError(f"Base interpreter needs {pkg}>={minimum}")
print("Qwen4 imports OK. PyTorch", torch.__version__, "CUDA build", torch.version.cuda)
"""
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    pins = json.dumps({r["package"]: r["version"] for r in selected})
    subprocess.run([python, "-I", "-c", imports, pins], check=True, env=env)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("--venv", type=Path, default=Path(".aoc-env"))
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="Check archive and all wheel hashes without installing",
    )
    a = p.parse_args()
    archive, rows = verified(a.bundle)
    with archive:
        if a.verify_only:
            return
        minor = f"{sys.version_info.major}.{sys.version_info.minor}"
        if not (
            minor in MINORS
            and platform.python_implementation() == "CPython"
            and sys.platform == "linux"
            and platform.machine() == "x86_64"
            and platform.libc_ver()[0] == "glibc"
        ):
            p.error("Requires CPython 3.11 or 3.12 on glibc x86_64 Linux")
        selected = [r for r in rows if minor in r["python"]]
        python = prepare(a.venv.resolve(), archive, selected)
    smoke(python, selected)
    print("Ready", python)


if __name__ == "__main__":
    main()
