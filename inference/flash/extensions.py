"""Build the small, torch-independent CUDA helpers outside the source tree."""

from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch


def cuda_home():
    root = os.environ.get("CUDA_HOME")
    nvcc = shutil.which("nvcc")
    return Path(root) if root else Path(nvcc).resolve().parents[1] if nvcc else Path("/usr/local/cuda")


def build(name):
    return _build(name, torch.cuda.get_device_capability())


@lru_cache
def _build(name, caps):
    source = Path(__file__).with_name(name)
    cuda = cuda_home()
    digest = sha256(source.read_bytes())

    if source.suffix == ".cu":
        flags = [
            str(cuda / "bin/nvcc"),
            "-O3",
            "-std=c++17",
            "--shared",
            "--cudart",
            "shared",
            "-Xcompiler=-fPIC",
            f"-arch=sm_{caps[0]}{caps[1]}",
            str(source),
        ]
    else:
        flags = [
            os.environ.get("CXX", "c++"),
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(source),
            "-I" + str(cuda / "include"),
            "-L" + str(cuda / "lib64"),
            "-lcublasLt",
        ]
    digest.update(repr((flags, torch.version.cuda)).encode())
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "versal" / "flash"
    cache.mkdir(exist_ok=True, parents=True, mode=0o700)
    target = cache / f"{source.stem}-{digest.hexdigest()[:20]}.so"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            artifact = Path(tmp) / target.name
            subprocess.run([*flags, "-o", str(artifact)], check=True)
            artifact.replace(target)
    return str(target)
