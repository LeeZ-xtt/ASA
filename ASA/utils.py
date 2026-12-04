"""Small shared utilities used by both training entry points."""

import hashlib
import random
from pathlib import Path

import numpy as np
import torch

SAE_PROFILE = "seed-reference-sae-v1"
SDE_PROFILE = "seed-sde-channel-mask-v2"
METHOD_PROFILE = "seed-bearing-v2"
FAULT_VIEW_PROFILE = "seed-fault-views-v2"
FAULT_CLASS_PROFILE = "seed-fault-class-v1"
FAULT_VIEW_READABLE_PROFILES = ("seed-fault-views-v1", FAULT_VIEW_PROFILE, FAULT_CLASS_PROFILE)


def file_sha256(path: str | Path) -> str:
    """Hash a file without loading large checkpoints into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
