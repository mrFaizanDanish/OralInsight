"""Shared paths and settings for the training scripts.

The app folder holds the code and the finished models; the training data lives beside it in
OralInsight_archive (or wherever the ORAL_INSIGHT_DATA environment variable points).
"""
import os
import sys
from pathlib import Path

import torch

APP = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("ORAL_INSIGHT_DATA") or APP.parent / "OralInsight_archive")
RUNS = DATA / "runs"
OUT = DATA / "training_runs"      # logs, checkpoints and scores of each training run
MODELS = APP / "models"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CPU_THREADS = os.cpu_count() or 1
WORKERS = max(1, CPU_THREADS - 2)  # CPU threads that load and augment images for the GPU


def describe() -> str:
    gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "none"
    return f"device={DEVICE} gpu={gpu} cpu_threads={CPU_THREADS} data_workers={WORKERS}"


def held_out_part(group: str) -> str:
    """Split held-out patients in two: "tune" (choose epochs, cut-offs, which model to keep) and
    "test" (never used for any choice; only for the final reported scores)."""
    import hashlib
    value = int.from_bytes(hashlib.sha256(("tune-test:" + str(group)).encode()).digest()[:8], "big") / 2**64
    return "tune" if value < 0.5 else "test"


def is_dev_patient(group: str) -> bool:
    """About 8% of the training patients, set aside as the "dev" set: the new models choose their
    best epoch and their cut-offs on these, so the held-out patients stay untouched for scoring."""
    import hashlib
    value = int.from_bytes(hashlib.sha256(("dev:" + str(group)).encode()).digest()[:8], "big") / 2**64
    return value < 0.08
