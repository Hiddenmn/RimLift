"""Small shared utilities for portable, restartable experiments."""

from __future__ import annotations
import json, hashlib, os, sys, time
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import numpy as np
import torch, cv2

HERE = Path(__file__).resolve().parent


def default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return obj.name
    raise TypeError(type(obj))


def dump(data):
    return json.dumps(
        data,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=default,
        allow_nan=False,
    )


def fingerprint(data):
    return hashlib.sha256(dump(data).encode("utf-8")).hexdigest()


def sha(file):
    with Path(file).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_hash(file):
    return hashlib.sha256(Path(file).read_text(encoding="utf8").encode("utf8")).hexdigest()


def freeze_code():
    return {f.name: source_hash(f) for f in sorted(HERE.glob("*.py"))}


def signature(items):
    s = hashlib.sha256()
    for item in items:
        v = np.ascontiguousarray(item)
        s.update(dump([v.shape, v.dtype.str]).encode())
        s.update(v)
    return s.hexdigest()


def network_hash(model):
    return signature(v.detach().cpu().numpy() for k, v in sorted(model.state_dict().items()))


def json_file(path, info):
    # Commit the metadata last, after all arrays. A killed fit is regenerated.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(f".{os.getpid()}.tmp")
    stage.write_text(dump(info) + "\n", encoding="utf8", newline="\n")
    stage.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tensor_file(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(state, stage)
    stage.replace(path)
    return sha(path)


def array_file(path, **fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(f".{os.getpid()}.tmp")
    with stage.open("wb") as f:
        np.savez_compressed(f, **fields)
    stage.replace(path)
    return sha(path)


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def setup(deterministic=False):
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Re-training needs a BF16 CUDA GPU. Statistical analysis does not.")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    versions = dict(
        python=sys.version.split()[0],
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(0),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        cv2=cv2.__version__,
        cudnn_deterministic=bool(deterministic),
        deterministic_interpolation=bool(deterministic),
    )
    for tool in ("numpy", "scipy", "pillow", "numba", "torchvision"):
        try:
            versions[tool] = version(tool)
        except PackageNotFoundError:
            versions[tool] = "unknown"
    return versions
