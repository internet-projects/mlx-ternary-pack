"""Fingerprints for a 1.75-bit model folder.

``write_manifest(dir)`` stores ``trit-manifest.json``: the SHA-256 of every
file, and of every tensor (its raw bytes, with name, dtype and shape), plus
the kit version and the repack's bit-exact check result when given.
``verify_manifest(dir)`` recomputes and reports any difference, so anyone can
check a download, or that a shard was not changed, tensor by tensor.

CLI: ``mlx-ternary-pack verify DIR_OR_REPO``.
"""

from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

import mlx.core as mx

NAME = "trit-manifest.json"
SKIP = {NAME, "repack-check.json", ".gitattributes"}


def _file_sha(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _tensor_sha(v: mx.array) -> str:
    import numpy as np

    if v.dtype == mx.bfloat16:
        v = v.view(mx.uint16)
    return hashlib.sha256(np.ascontiguousarray(np.array(v)).tobytes()).hexdigest()


def _scan(d: Path):
    files, tensors = {}, {}
    for f in sorted(p for p in d.iterdir() if p.is_file() and p.name not in SKIP):
        files[f.name] = _file_sha(f)
    for f in sorted(glob.glob(str(d / "*.safetensors"))):
        for k, v in mx.load(f).items():
            tensors[k] = {"file": Path(f).name, "dtype": str(v.dtype).split(".")[-1],
                          "shape": list(v.shape), "sha256": _tensor_sha(v)}
    return files, tensors


def write_manifest(model_dir, check=None) -> Path:
    from . import __version__

    d = Path(model_dir)
    files, tensors = _scan(d)
    out = {"format": "mlx-ternary-pack manifest", "version": 1, "kit_version": __version__,
           "files": files, "tensors": tensors}
    if check:
        out["check"] = check
    p = d / NAME
    p.write_text(json.dumps(out, indent=1) + "\n")
    return p


def verify_manifest(model_dir, files_only=False):
    """Returns (ok, problems). README.md and the manifest itself may differ."""
    d = Path(model_dir)
    m = json.loads((d / NAME).read_text())
    problems = []
    files, tensors = ({f.name: _file_sha(f) for f in d.iterdir() if f.is_file() and f.name not in SKIP}, None) \
        if files_only else _scan(d)
    for name, sha in m["files"].items():
        if name == "README.md":
            continue
        if name not in files:
            problems.append(f"missing file {name}")
        elif files[name] != sha:
            problems.append(f"file changed {name}")
    if tensors is not None:
        for k, t in m["tensors"].items():
            got = tensors.get(k)
            if got is None:
                problems.append(f"missing tensor {k}")
            elif got["sha256"] != t["sha256"] or got["shape"] != t["shape"] or got["dtype"] != t["dtype"]:
                problems.append(f"tensor changed {k}")
        for k in set(tensors) - set(m["tensors"]):
            problems.append(f"extra tensor {k}")
    return not problems, problems
