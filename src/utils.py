"""Utilidades comunes: semillas, dispositivo, métricas, guardado de resultados."""
from __future__ import annotations

import json
import os
import platform
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, confusion_matrix, precision_score, recall_score


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_num_workers() -> int:
    n = os.cpu_count() or 2
    if platform.system() == "Windows":
        return min(2, n)
    return min(4, n)


def count_params(model: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


@contextmanager
def timer():
    t = {"start": time.perf_counter()}
    yield t
    t["elapsed"] = time.perf_counter() - t["start"]


def topk_accuracy(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    k = min(k, probs.shape[1])
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float((topk == y[:, None]).any(axis=1).mean())


def classification_metrics(probs: np.ndarray, y: np.ndarray, num_classes: int) -> dict:
    pred = probs.argmax(1)
    L = list(range(num_classes))
    kw = dict(labels=L, zero_division=0)
    return {
        "top1": float((pred == y).mean()),
        "top5": topk_accuracy(probs, y, 5),
        "macro_precision": float(precision_score(y, pred, average="macro", **kw)),
        "macro_recall": float(recall_score(y, pred, average="macro", **kw)),
        "macro_f1": float(f1_score(y, pred, average="macro", **kw)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", **kw)),
        "per_class_precision": [float(v) for v in precision_score(y, pred, average=None, **kw)],
        "per_class_recall": [float(v) for v in recall_score(y, pred, average=None, **kw)],
        "per_class_f1": [float(v) for v in f1_score(y, pred, average=None, **kw)],
        "confusion": confusion_matrix(y, pred, labels=list(range(num_classes))).tolist(),
    }


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"
