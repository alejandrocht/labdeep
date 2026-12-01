"""Datos UCF101: localizar/extraer el dataset, indexar videos, split oficial por grupos,
extraer frames a un .npy (memmap) y Datasets/augmentations de PyTorch.

Funciona con cualquiera de las dos fuentes:
  * UCF101.rar oficial (crcv.ucf.edu)  -> carpeta UCF-101/<Clase>/v_<Clase>_gXX_cYY.avi
  * archive.zip de Kaggle                -> carpetas train/ val/ test/ + CSVs
La clase y el grupo se leen del NOMBRE del archivo, así que la estructura de carpetas da igual.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from torch.utils.data import Dataset, Sampler
from tqdm.auto import tqdm

VIDEO_EXTS = {".avi", ".mp4", ".mkv", ".mov", ".webm"}
NAME_RE = re.compile(r"v_([A-Za-z0-9]+)_g(\d+)_c(\d+)", re.IGNORECASE)

# Split oficial 1 de UCF101: grupos 1-7 = test. De los grupos de train (8-25)
# separamos 8-10 como validación (sin mezclar grupos -> sin fuga de información).
TEST_GROUPS = set(range(1, 8))
VAL_GROUPS = set(range(8, 11))


# --------------------------------------------------------------------------- #
# 1) Localizar / descomprimir
# --------------------------------------------------------------------------- #
def resolve_data_root(data: str | Path, extract_dir: Path) -> Path:
    """Devuelve una carpeta con los videos. Acepta carpeta, .zip o .rar."""
    p = Path(data).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"No existe la ruta de datos: {p}")
    if p.is_dir():
        return p

    extract_dir = Path(extract_dir)
    marker = extract_dir / ".extracted_ok"
    if marker.exists():
        print(f"[datos] Ya descomprimido en {extract_dir}")
        return extract_dir
    extract_dir.mkdir(parents=True, exist_ok=True)

    suffix = p.suffix.lower()
    if suffix == ".zip":
        print(f"[datos] Descomprimiendo {p.name} en {extract_dir} (solo la primera vez)...")
        with zipfile.ZipFile(p) as zf:
            members = [m for m in zf.infolist() if Path(m.filename).suffix.lower() in VIDEO_EXTS]
            for m in tqdm(members, desc="unzip"):
                zf.extract(m, extract_dir)
    elif suffix == ".rar":
        print(f"[datos] Descomprimiendo {p.name} en {extract_dir} (solo la primera vez)...")
        cmds = []
        if shutil.which("unrar"):
            cmds.append(["unrar", "x", "-o+", "-inul", str(p), str(extract_dir) + "/"])
        if shutil.which("7z"):
            cmds.append(["7z", "x", "-y", f"-o{extract_dir}", str(p)])
        if shutil.which("unar"):
            cmds.append(["unar", "-f", "-o", str(extract_dir), str(p)])
        if shutil.which("bsdtar"):
            cmds.append(["bsdtar", "-xf", str(p), "-C", str(extract_dir)])
        if not cmds:
            raise RuntimeError(
                "Para leer el .rar necesitas 'unrar', '7z', 'unar' o 'bsdtar' instalado. "
                "Alternativa: descomprímelo a mano y pasa la carpeta con --data, o usa el archive.zip de Kaggle."
            )
        ok = False
        for cmd in cmds:
            if subprocess.run(cmd).returncode == 0:
                ok = True
                break
        if not ok:
            raise RuntimeError(f"No se pudo descomprimir {p}")
    else:
        raise ValueError(f"Formato no soportado: {p.suffix} (usa carpeta, .zip o .rar)")

    marker.write_text("ok")
    return extract_dir


def download_with_kagglehub(dataset: str = "matthewjansen/ucf101-action-recognition") -> Path:
    import kagglehub  # import diferido: solo si se usa --download

    path = kagglehub.dataset_download(dataset)
    print(f"[datos] Descargado en {path}")
    return Path(path)


# --------------------------------------------------------------------------- #
# 2) Indexar y hacer split
# --------------------------------------------------------------------------- #
def index_videos(root: Path) -> pd.DataFrame:
    rows, seen = [], set()
    for f in sorted(Path(root).rglob("*")):
        if f.suffix.lower() not in VIDEO_EXTS or not f.is_file():
            continue
        m = NAME_RE.search(f.stem)
        if not m:
            continue
        if f.name.lower() in seen:  # duplicados (p.ej. mismo clip en dos carpetas)
            continue
        seen.add(f.name.lower())
        cls_raw, g, c = m.group(1), int(m.group(2)), int(m.group(3))
        key = cls_raw.lower()  # normaliza HandStandPushups / HandstandPushups
        parent = f.parent.name
        display = parent if parent.lower() == key else cls_raw
        rows.append({"path": str(f), "fname": f.name, "cls_key": key, "cls_name": display, "group": g, "clip": c})
    if not rows:
        raise RuntimeError(f"No se encontraron videos UCF101 (v_<Clase>_gXX_cYY.avi) en {root}")
    df = pd.DataFrame(rows)
    # nombre "bonito" por clase = el más frecuente
    names = df.groupby("cls_key")["cls_name"].agg(lambda s: s.value_counts().index[0])
    df["cls_name"] = df["cls_key"].map(names)
    return df


def make_split(df: pd.DataFrame, num_classes: int | None = None, max_per_class: int | None = None,
               seed: int = 42) -> tuple[pd.DataFrame, list[str]]:
    classes = sorted(df["cls_key"].unique())
    if num_classes:
        classes = classes[:num_classes]
    df = df[df["cls_key"].isin(classes)].copy()
    if max_per_class:
        df = df.sample(frac=1.0, random_state=seed).groupby("cls_key").head(max_per_class)
    df["split"] = "train"
    df.loc[df["group"].isin(VAL_GROUPS), "split"] = "val"
    df.loc[df["group"].isin(TEST_GROUPS), "split"] = "test"
    key_to_idx = {k: i for i, k in enumerate(classes)}
    df["label"] = df["cls_key"].map(key_to_idx).astype(int)
    class_names = [df.loc[df.cls_key == k, "cls_name"].iloc[0] for k in classes]
    df = df.sort_values(["split", "label", "fname"]).reset_index(drop=True)
    return df, class_names


# --------------------------------------------------------------------------- #
# 3) Extraer frames
# --------------------------------------------------------------------------- #
def _resize_center_crop(frame: np.ndarray, size: int) -> np.ndarray:
    h, w = frame.shape[:2]
    s = size / min(h, w)
    nh, nw = max(size, round(h * s)), max(size, round(w * s))
    frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    y0, x0 = (nh - size) // 2, (nw - size) // 2
    return frame[y0:y0 + size, x0:x0 + size]


def read_clip(path: str, num_frames: int, size: int) -> tuple[np.ndarray, bool]:
    """Lee `num_frames` frames uniformemente espaciados. Devuelve (T,H,W,3) uint8 RGB y ok."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: list[np.ndarray] = []
    if n > 0:
        targets = np.linspace(0, n - 1, num_frames).round().astype(int)
        want: dict[int, int] = {}
        for t in targets:
            want[int(t)] = want.get(int(t), 0) + 1
        last = int(targets.max())
        i = 0
        while i <= last:
            if not cap.grab():
                break
            if i in want:
                ok, f = cap.retrieve()
                if ok:
                    f = _resize_center_crop(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), size)
                    frames.extend([f] * want[i])
            i += 1
    else:  # contador de frames no disponible: leer todo
        allf = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            allf.append(f)
        if allf:
            idx = np.linspace(0, len(allf) - 1, num_frames).round().astype(int)
            frames = [_resize_center_crop(cv2.cvtColor(allf[j], cv2.COLOR_BGR2RGB), size) for j in idx]
    cap.release()
    if not frames:
        return np.zeros((num_frames, size, size, 3), np.uint8), False
    while len(frames) < num_frames:  # video más corto de lo que decía el header
        frames.append(frames[-1])
    return np.stack(frames[:num_frames]), True


def extract_frames(df: pd.DataFrame, out_path: Path, num_frames: int, size: int,
                   n_jobs: int = -1, chunk: int = 256) -> np.ndarray:
    """Guarda todos los clips en un .npy (N,T,H,W,3) uint8. Reanudable por chunks."""
    out_path = Path(out_path)
    done_marker = out_path.with_suffix(".done")
    if out_path.exists() and done_marker.exists():
        arr = np.load(out_path, mmap_mode="r")
        if arr.shape == (len(df), num_frames, size, size, 3):
            print(f"[frames] Cache encontrado: {out_path} {arr.shape}")
            return np.ones(len(df), bool)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    progress_file = out_path.with_suffix(".progress")
    start = 0
    if out_path.exists() and progress_file.exists():
        arr = np.load(out_path, mmap_mode="r+")
        if arr.shape == (len(df), num_frames, size, size, 3):
            start = int(progress_file.read_text())
            print(f"[frames] Reanudando desde el clip {start}")
        else:
            arr = None
    if start == 0:
        arr = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8,
                                        shape=(len(df), num_frames, size, size, 3))
    ok_flags = np.ones(len(df), bool)
    paths = df["path"].tolist()
    gb = len(df) * num_frames * size * size * 3 / 1e9
    print(f"[frames] Extrayendo {len(df)} clips x {num_frames} frames @ {size}px -> {out_path} (~{gb:.1f} GB)")
    with Parallel(n_jobs=n_jobs, backend="loky") as par:
        for s in tqdm(range(start, len(df), chunk), desc="extrayendo frames"):
            e = min(s + chunk, len(df))
            res = par(delayed(read_clip)(paths[i], num_frames, size) for i in range(s, e))
            for j, (clip, ok) in enumerate(res):
                arr[s + j] = clip
                ok_flags[s + j] = ok
            arr.flush()
            progress_file.write_text(str(e))
    del arr
    done_marker.write_text("ok")
    if progress_file.exists():
        progress_file.unlink()
    bad = (~ok_flags).sum()
    if bad:
        print(f"[frames] AVISO: {bad} videos no se pudieron leer (quedaron en negro)")
    return ok_flags


# --------------------------------------------------------------------------- #
# 4) Datasets / samplers / preprocesamiento en GPU
# --------------------------------------------------------------------------- #
class ClipDataset(Dataset):
    """Lee clips uint8 del memmap. Se abre de forma diferida (compatible con workers en Windows)."""

    def __init__(self, frames_path: Path, indices: np.ndarray, labels: np.ndarray):
        self.frames_path = str(frames_path)
        self.indices = np.asarray(indices)
        self.labels = np.asarray(labels)
        self._arr = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self._arr is None:
            self._arr = np.load(self.frames_path, mmap_mode="r")
        x = torch.from_numpy(np.array(self._arr[self.indices[i]]))
        return x, int(self.labels[i]), int(self.indices[i])


class PKSampler(Sampler):
    """Batches con P clases x K ejemplos (necesario para minar tripletas dentro del batch)."""

    def __init__(self, labels: np.ndarray, p: int, k: int, batches_per_epoch: int | None = None, seed: int = 0):
        self.labels = np.asarray(labels)
        self.classes = np.unique(self.labels)
        self.by_class = {c: np.where(self.labels == c)[0] for c in self.classes}
        self.p, self.k = min(p, len(self.classes)), k
        self.batches = batches_per_epoch or max(1, len(self.labels) // (self.p * self.k))
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.batches

    def __iter__(self):
        for _ in range(self.batches):
            cls = self.rng.choice(self.classes, self.p, replace=False)
            batch = []
            for c in cls:
                pool = self.by_class[c]
                batch.extend(self.rng.choice(pool, self.k, replace=len(pool) < self.k).tolist())
            yield batch


def gpu_preprocess(x: torch.Tensor, device: torch.device, train: bool, crop: int,
                   out_size: int | None = None, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                   normalize: bool = True) -> torch.Tensor:
    """(B,T,H,W,3) uint8 -> (B,3,T,S,S) float. Crop aleatorio + flip en train; crop central en eval."""
    x = x.to(device, non_blocking=True).permute(0, 4, 1, 2, 3).float().div_(255.0)
    B, C, T, H, W = x.shape
    crop = min(crop, H, W)
    if crop < H or crop < W:
        if train:
            ys = torch.randint(0, H - crop + 1, (B,)).tolist()
            xs = torch.randint(0, W - crop + 1, (B,)).tolist()
            x = torch.stack([x[b, :, :, ys[b]:ys[b] + crop, xs[b]:xs[b] + crop] for b in range(B)])
        else:
            y0, x0 = (H - crop) // 2, (W - crop) // 2
            x = x[..., y0:y0 + crop, x0:x0 + crop]
    if train:
        flip = torch.rand(B, device=device) < 0.5
        x = torch.where(flip[:, None, None, None, None], x.flip(-1), x)
    if out_size and out_size != crop:
        x = F.interpolate(x, size=(T, out_size, out_size), mode="trilinear", align_corners=False)
    if normalize:
        m = torch.tensor(mean, device=device).view(1, 3, 1, 1, 1)
        s = torch.tensor(std, device=device).view(1, 3, 1, 1, 1)
        x = (x - m) / s
    return x
