"""Pasos del laboratorio. Cada paso guarda sus resultados en outputs/ y se puede reanudar."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from . import data as D
from .models import (PretrainedFrameViT, SiameseEncoder, VideoAutoencoder, VideoViT,
                     batch_hard_triplet_loss)
from .utils import (classification_metrics, count_params, fmt_time, get_device, load_json,
                    save_json, seed_everything)

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Contexto compartido entre pasos
# --------------------------------------------------------------------------- #
@dataclass
class Ctx:
    args: object
    out: Path
    device: torch.device
    df: pd.DataFrame
    class_names: list
    frames_path: Path

    @property
    def num_classes(self):
        return len(self.class_names)

    def split_idx(self, split):
        return self.df.index[self.df["split"] == split].to_numpy()

    def labels(self, idx):
        return self.df.loc[idx, "label"].to_numpy()

    def path(self, *parts) -> Path:
        p = self.out.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def load_ctx(args) -> Ctx:
    out = Path(args.out)
    meta = out / "cache" / "meta.csv"
    if not meta.exists():
        raise RuntimeError("Primero corre el paso 'prepare' (python run.py prepare --data ...)")
    df = pd.read_csv(meta)
    info = load_json(out / "cache" / "info.json")
    return Ctx(args, out, get_device(), df, info["class_names"], Path(info["frames_path"]))


def _loader(ctx, idx, bs, shuffle, drop_last=False, sampler=None):
    ds = D.ClipDataset(ctx.frames_path, idx, ctx.labels(idx))
    kw = dict(num_workers=ctx.args.workers, pin_memory=ctx.device.type == "cuda",
              persistent_workers=ctx.args.workers > 0)
    if sampler is not None:
        return DataLoader(ds, batch_sampler=sampler, **kw)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, drop_last=drop_last, **kw)


def _amp(ctx):
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=ctx.device.type == "cuda")


def _cosine_warmup(optimizer, total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def _sync(ctx):
    if ctx.device.type == "cuda":
        torch.cuda.synchronize()


# --------------------------------------------------------------------------- #
# Paso 0: preparar datos
# --------------------------------------------------------------------------- #
def step_prepare(args):
    seed_everything(args.seed)
    out = Path(args.out)
    if args.download:
        root = D.download_with_kagglehub()
    else:
        if not args.data:
            raise SystemExit("Indica --data <carpeta | archive.zip | UCF101.rar> o usa --download")
        root = D.resolve_data_root(args.data, out / "cache" / "extracted")
    print(f"[prepare] Indexando videos en {root} ...")
    df_all = D.index_videos(root)
    print(f"[prepare] {len(df_all)} videos, {df_all.cls_key.nunique()} clases encontradas")
    df, class_names = D.make_split(df_all, args.num_classes, args.max_per_class, args.seed)
    print(df.groupby("split").size().rename("clips").to_string())
    frames_path = out / "cache" / f"frames_T{args.num_frames}_S{args.frame_size}_C{len(class_names)}_N{len(df)}.npy"
    ok = D.extract_frames(df, frames_path, args.num_frames, args.frame_size, n_jobs=args.n_jobs)
    df["readable"] = ok
    df.to_csv(out / "cache" / "meta.csv", index=False)
    save_json({"class_names": class_names, "frames_path": str(frames_path), "num_frames": args.num_frames,
               "frame_size": args.frame_size, "counts": df.split.value_counts().to_dict()},
              out / "cache" / "info.json")
    # muestra visual de frames
    try:
        import matplotlib.pyplot as plt
        arr = np.load(frames_path, mmap_mode="r")
        rng = np.random.default_rng(0)
        pick = rng.choice(len(df), min(4, len(df)), replace=False)
        fig, axes = plt.subplots(len(pick), args.num_frames, figsize=(args.num_frames * 1.6, len(pick) * 1.8))
        axes = np.atleast_2d(axes)
        for r, i in enumerate(pick):
            for t in range(args.num_frames):
                axes[r, t].imshow(arr[i, t]); axes[r, t].axis("off")
            axes[r, 0].set_title(df.cls_name[i], fontsize=8, loc="left")
        (out / "figures").mkdir(parents=True, exist_ok=True)
        plt.tight_layout(); plt.savefig(out / "figures" / "00_muestra_frames.png", dpi=110); plt.close()
    except Exception as e:  # la figura es opcional
        print(f"[prepare] (no se pudo guardar la muestra de frames: {e})")
    print("[prepare] Listo.")


# --------------------------------------------------------------------------- #
# Entrenamiento genérico de clasificadores (ViT)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict(ctx, model, loader, prep):
    model.eval()
    probs, ys = [], []
    _sync(ctx); t0 = time.perf_counter()
    for x, y, _ in loader:
        with _amp(ctx):
            logits = model(prep(x, False))
        probs.append(logits.float().softmax(-1).cpu())
        ys.append(y)
    _sync(ctx)
    elapsed = time.perf_counter() - t0
    probs, ys = torch.cat(probs).numpy(), torch.cat(ys).numpy()
    return probs, ys, elapsed / max(1, len(ys)) * 1000


def train_classifier(ctx, name, model, prep, param_groups, epochs, bs, warmup_epochs, label_smoothing=0.1,
                     extra_info=None):
    args = ctx.args
    tr, va, te = ctx.split_idx("train"), ctx.split_idx("val"), ctx.split_idx("test")
    dl_tr = _loader(ctx, tr, bs, True, drop_last=len(tr) > bs)
    dl_va, dl_te = _loader(ctx, va, bs * 2, False), _loader(ctx, te, bs * 2, False)
    model.to(ctx.device)
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.999))
    steps = epochs * len(dl_tr)
    sched = _cosine_warmup(opt, steps, warmup_epochs * len(dl_tr))
    scaler = torch.amp.GradScaler("cuda", enabled=ctx.device.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    ckpt = ctx.path("checkpoints", f"{name}.pt")
    hist, best, t_start = [], -1.0, time.perf_counter()
    print(f"[{name}] params={count_params(model)/1e6:.2f}M | train={len(tr)} val={len(va)} test={len(te)} | "
          f"epochs={epochs} bs={bs} device={ctx.device}")
    for ep in range(1, epochs + 1):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        pbar = tqdm(dl_tr, desc=f"[{name}] epoch {ep}/{epochs}", leave=False)
        for x, y, _ in pbar:
            x, y = prep(x, True), y.to(ctx.device)
            with _amp(ctx):
                logits = model(x)
                loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(y); tc += (logits.argmax(1) == y).sum().item(); tn += len(y)
            pbar.set_postfix(loss=f"{tl/tn:.3f}", acc=f"{tc/tn:.3f}")
        vp, vy, _ = predict(ctx, model, dl_va, prep)
        vloss = float(F.nll_loss(torch.log(torch.from_numpy(vp) + 1e-9), torch.from_numpy(vy)))
        vacc = float((vp.argmax(1) == vy).mean())
        hist.append({"epoch": ep, "train_loss": tl / tn, "train_acc": tc / tn, "val_loss": vloss, "val_acc": vacc})
        flag = ""
        if vacc > best:
            best = vacc; torch.save(model.state_dict(), ckpt); flag = "  <- mejor"
        print(f"[{name}] ep {ep:3d} | train loss {tl/tn:.3f} acc {tc/tn:.3f} | val loss {vloss:.3f} acc {vacc:.3f}{flag}")
    train_time = time.perf_counter() - t_start
    model.load_state_dict(torch.load(ckpt, map_location=ctx.device))
    probs, ys, ms = predict(ctx, model, dl_te, prep)
    res = classification_metrics(probs, ys, ctx.num_classes)
    res.update({"name": name, "params": count_params(model), "train_time_s": train_time,
                "infer_ms_per_clip": ms, "best_val_acc": best, "history": hist, "epochs": epochs})
    if extra_info:
        res.update(extra_info)
    save_json(res, ctx.path("metrics", f"{name}.json"))
    np.savez_compressed(ctx.path("preds", f"{name}.npz"), probs=probs.astype(np.float16), y=ys)
    print(f"[{name}] TEST top1={res['top1']:.4f} top5={res['top5']:.4f} macroF1={res['macro_f1']:.4f} "
          f"| entrenamiento {fmt_time(train_time)} | {ms:.1f} ms/clip")
    return res


# --------------------------------------------------------------------------- #
# Paso 1: ViT desde cero
# --------------------------------------------------------------------------- #
def step_vit_scratch(args):
    seed_everything(args.seed)
    ctx = load_ctx(args)
    model = VideoViT(ctx.num_classes, num_frames=args.num_frames, img_size=args.crop, patch=args.patch,
                     tubelet=args.tubelet, dim=args.vit_dim, depth=args.vit_depth, heads=args.vit_heads,
                     drop=0.1, drop_path=0.1)

    def prep(x, train):
        return D.gpu_preprocess(x, ctx.device, train, args.crop, None, IMAGENET_MEAN, IMAGENET_STD)

    decay = [p for n, p in model.named_parameters() if p.ndim > 1 and "pos_embed" not in n and "cls_token" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim > 1 and "pos_embed" not in n and "cls_token" not in n)]
    groups = [{"params": decay, "lr": args.lr_scratch, "weight_decay": 0.05},
              {"params": no_decay, "lr": args.lr_scratch, "weight_decay": 0.0}]
    return train_classifier(ctx, "vit_scratch", model, prep, groups, args.epochs_scratch, args.bs_scratch,
                            args.warmup_scratch,
                            extra_info={"model": "VideoViT desde cero", "arch": {
                                "dim": args.vit_dim, "depth": args.vit_depth, "heads": args.vit_heads,
                                "patch": args.patch, "tubelet": args.tubelet, "img": args.crop}})


# --------------------------------------------------------------------------- #
# Paso 2: ViT preentrenado
# --------------------------------------------------------------------------- #
def _pretrained_vit(ctx, args):
    return PretrainedFrameViT(ctx.num_classes, args.pt_model, pretrained=not args.no_pretrained_weights,
                              num_frames=args.num_frames, temporal_depth=1, grad_checkpointing=args.grad_ckpt)


def step_vit_pretrained(args):
    seed_everything(args.seed)
    ctx = load_ctx(args)
    model = _pretrained_vit(ctx, args)
    cfg = model.data_config()
    mean, std, size = cfg["mean"], cfg["std"], cfg["input_size"][-1]

    def prep(x, train):
        return D.gpu_preprocess(x, ctx.device, train, args.crop, size, mean, std)

    groups = model.param_groups(args.lr_pt_backbone, args.lr_pt_head, 0.05)
    return train_classifier(ctx, "vit_pretrained", model, prep, groups, args.epochs_pt, args.bs_pt,
                            args.warmup_pt, extra_info={"model": f"{args.pt_model} (ImageNet) + Transformer temporal",
                                                        "pretrained_weights": not args.no_pretrained_weights})


# --------------------------------------------------------------------------- #
# Paso 3: features congeladas del ViT preentrenado (para la siamesa y para XGBoost-extra)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def step_features(args):
    seed_everything(args.seed)
    ctx = load_ctx(args)
    out = ctx.path("cache", "vit_frame_features.npy")
    if out.exists() and not args.force:
        print(f"[features] Ya existen: {out}")
        return
    model = _pretrained_vit(ctx, args).to(ctx.device).eval()
    cfg = model.data_config()
    idx = ctx.df.index.to_numpy()
    dl = _loader(ctx, idx, args.bs_features, False)
    feats = np.zeros((len(idx), args.num_frames, model.feat_dim), np.float16)
    for x, _, ii in tqdm(dl, desc="[features] ViT congelado"):
        with _amp(ctx):
            f = model.frame_features(D.gpu_preprocess(x, ctx.device, False, args.crop, cfg["input_size"][-1],
                                                      cfg["mean"], cfg["std"]))
        feats[ii.numpy()] = f.float().cpu().numpy().astype(np.float16)
    np.save(out, feats)
    print(f"[features] Guardado {out} {feats.shape}")


# --------------------------------------------------------------------------- #
# Paso 4: red siamesa con triplet loss -> recuperación de videos similares
# --------------------------------------------------------------------------- #
def retrieval_metrics(q, ql, g, gl, ks=(1, 5, 10)):
    """q,g: embeddings L2-normalizados. Devuelve Recall@k (hit rate), Precision@k y mAP."""
    q, g = torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(g, dtype=torch.float32)
    ql, gl = torch.as_tensor(ql), torch.as_tensor(gl)
    res = {f"recall@{k}": 0.0 for k in ks} | {f"precision@{k}": 0.0 for k in ks}
    ap_sum, n = 0.0, len(q)
    for s in range(0, n, 512):
        sim = q[s:s + 512] @ g.T
        order = sim.argsort(dim=1, descending=True)
        rel = (gl[order] == ql[s:s + 512, None]).float()
        for k in ks:
            kk = min(k, rel.shape[1])
            res[f"recall@{k}"] += rel[:, :kk].amax(1).sum().item()
            res[f"precision@{k}"] += rel[:, :kk].mean(1).sum().item()
        ranks = torch.arange(1, rel.shape[1] + 1, dtype=torch.float32)
        prec = rel.cumsum(1) / ranks
        ap = (prec * rel).sum(1) / rel.sum(1).clamp(min=1)
        ap_sum += ap.sum().item()
    res = {k: v / n for k, v in res.items()}
    res["mAP"] = ap_sum / n
    return res, None


@torch.no_grad()
def _embed(model, feats, device, bs=512):
    model.eval()
    out = []
    for s in range(0, len(feats), bs):
        out.append(model(torch.as_tensor(feats[s:s + bs], dtype=torch.float32, device=device)).cpu())
    return torch.cat(out).numpy()


def step_siamese(args):
    seed_everything(args.seed)
    ctx = load_ctx(args)
    fpath = ctx.out / "cache" / "vit_frame_features.npy"
    if not fpath.exists():
        step_features(args)
    feats = np.load(fpath).astype(np.float32)
    tr, va, te = ctx.split_idx("train"), ctx.split_idx("val"), ctx.split_idx("test")
    ytr, yva, yte = ctx.labels(tr), ctx.labels(va), ctx.labels(te)
    Ftr = torch.tensor(feats[tr])
    # estandarización con estadísticas de train
    mu, sd = Ftr.mean((0, 1), keepdim=True), Ftr.std((0, 1), keepdim=True) + 1e-6
    norm = lambda a: ((torch.as_tensor(a) - mu) / sd).numpy()
    Ntr, Nva, Nte = norm(feats[tr]), norm(feats[va]), norm(feats[te])

    # Línea base SIN entrenamiento: promedio temporal de las features del ViT + similitud coseno
    base = lambda a: F.normalize(torch.as_tensor(a).mean(1), dim=-1).numpy()
    baseline, _ = retrieval_metrics(base(Nte), yte, base(Ntr), ytr)
    print(f"[siamese] Línea base (features ViT promediadas, sin triplet): mAP={baseline['mAP']:.4f} "
          f"R@1={baseline['recall@1']:.4f}")

    model = SiameseEncoder(feats.shape[-1], args.num_frames, args.siam_dim, 2, 4, args.emb_dim).to(ctx.device)
    sampler = D.PKSampler(ytr, args.siam_p, args.siam_k, seed=args.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_siam, weight_decay=0.05)
    sched = _cosine_warmup(opt, args.epochs_siam * len(sampler), 2 * len(sampler))
    Ttr, Ytr = torch.tensor(Ntr), torch.tensor(ytr)
    ckpt = ctx.path("checkpoints", "siamese.pt")
    hist, best, t0 = [], -1.0, time.perf_counter()
    print(f"[siamese] params={count_params(model)/1e6:.2f}M | batch P={sampler.p} x K={sampler.k} | "
          f"epochs={args.epochs_siam} margin={args.margin}")
    for ep in range(1, args.epochs_siam + 1):
        model.train()
        tot, act, n = 0.0, 0.0, 0
        for b in sampler:
            x, y = Ttr[b].to(ctx.device), Ytr[b].to(ctx.device)
            # augmentations en el espacio de features: ruido + "frame dropout"
            x = x + 0.1 * torch.randn_like(x)
            keep = (torch.rand(x.shape[0], x.shape[1], 1, device=ctx.device) > 0.15).float()
            x = x * keep + x.mean(1, keepdim=True) * (1 - keep)
            emb = model(x)
            loss, active, dap, dan = batch_hard_triplet_loss(emb, y, args.margin)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); act += active.item(); n += 1
        val, _ = retrieval_metrics(_embed(model, Nva, ctx.device), yva, _embed(model, Ntr, ctx.device), ytr)
        hist.append({"epoch": ep, "loss": tot / n, "active_triplets": act / n, "val_mAP": val["mAP"],
                     "val_recall@1": val["recall@1"]})
        flag = ""
        if val["mAP"] > best:
            best = val["mAP"]; torch.save(model.state_dict(), ckpt); flag = "  <- mejor"
        print(f"[siamese] ep {ep:3d} | triplet loss {tot/n:.4f} | tripletas activas {act/n:.2%} | "
              f"val mAP {val['mAP']:.4f} R@1 {val['recall@1']:.4f}{flag}")
    train_time = time.perf_counter() - t0
    model.load_state_dict(torch.load(ckpt, map_location=ctx.device))
    Etr, Ete = _embed(model, Ntr, ctx.device), _embed(model, Nte, ctx.device)
    test, _ = retrieval_metrics(Ete, yte, Etr, ytr)
    print(f"[siamese] TEST (query=test, galería=train): mAP={test['mAP']:.4f} R@1={test['recall@1']:.4f} "
          f"R@5={test['recall@5']:.4f} R@10={test['recall@10']:.4f}")
    np.savez_compressed(ctx.path("preds", "siamese_embeddings.npz"), train=Etr, test=Ete, ytr=ytr, yte=yte,
                        idx_tr=tr, idx_te=te)
    save_json({"name": "siamese", "test": test, "baseline_sin_triplet": baseline, "history": hist,
               "params": count_params(model), "train_time_s": train_time, "emb_dim": args.emb_dim,
               "margin": args.margin, "P": sampler.p, "K": sampler.k}, ctx.path("metrics", "siamese.json"))
    _plot_retrieval(ctx, Ete, yte, te, Etr, ytr, tr)
    _plot_tsne(ctx, base(Nte), Ete, yte)


def _plot_retrieval(ctx, Ete, yte, te, Etr, ytr, tr, n_queries=6, k=5):
    import matplotlib.pyplot as plt
    arr = np.load(ctx.frames_path, mmap_mode="r")
    rng = np.random.default_rng(1)
    qs = rng.choice(len(te), min(n_queries, len(te)), replace=False)
    mid = arr.shape[1] // 2
    fig, axes = plt.subplots(len(qs), k + 1, figsize=(2.2 * (k + 1), 2.3 * len(qs)))
    axes = np.atleast_2d(axes)
    for r, qi in enumerate(qs):
        sims = Etr @ Ete[qi]
        top = np.argsort(-sims)[:k]
        axes[r, 0].imshow(arr[te[qi], mid]); axes[r, 0].set_title(f"CONSULTA\n{ctx.class_names[yte[qi]]}", fontsize=8)
        for c, j in enumerate(top, start=1):
            ok = ytr[j] == yte[qi]
            axes[r, c].imshow(arr[tr[j], mid])
            axes[r, c].set_title(f"#{c} {ctx.class_names[ytr[j]]}\nsim={sims[j]:.2f}", fontsize=7,
                                 color="green" if ok else "red")
            for s in axes[r, c].spines.values():
                s.set_edgecolor("green" if ok else "red"); s.set_linewidth(3)
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])
    plt.suptitle("Recuperación de videos similares (red siamesa + triplet loss)", fontsize=11)
    plt.tight_layout(); plt.savefig(ctx.path("figures", "04_recuperacion_ejemplos.png"), dpi=110); plt.close()


def _plot_tsne(ctx, base_te, Ete, yte, max_classes=10):
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    classes = np.unique(yte)[:max_classes]
    m = np.isin(yte, classes)
    if m.sum() < 10:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, X, title in [(axes[0], base_te[m], "Antes: features ViT promediadas"),
                         (axes[1], Ete[m], "Después: embeddings siameses (triplet)")]:
        Z = TSNE(2, perplexity=min(30, max(5, m.sum() // 4)), init="pca", random_state=0).fit_transform(X)
        for c in classes:
            mm = yte[m] == c
            ax.scatter(Z[mm, 0], Z[mm, 1], s=10, label=ctx.class_names[c])
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    axes[1].legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout(); plt.savefig(ctx.path("figures", "04_tsne_embeddings.png"), dpi=110); plt.close()


# --------------------------------------------------------------------------- #
# Paso 5: encoder-decoder (autoencoder) -> vector latente
# --------------------------------------------------------------------------- #
def step_autoencoder(args):
    seed_everything(args.seed)
    ctx = load_ctx(args)
    S = args.ae_size
    model = VideoAutoencoder(args.num_frames, S, args.latent_dim, args.ae_width).to(ctx.device)

    def prep(x, train):   # [0,1], sin normalizar (el decoder usa sigmoide)
        return D.gpu_preprocess(x, ctx.device, train, x.shape[2], S, normalize=False)

    tr, va = ctx.split_idx("train"), ctx.split_idx("val")
    dl_tr = _loader(ctx, tr, args.bs_ae, True, drop_last=len(tr) > args.bs_ae)
    dl_va = _loader(ctx, va, args.bs_ae * 2, False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_ae, weight_decay=1e-4)
    sched = _cosine_warmup(opt, args.epochs_ae * len(dl_tr), len(dl_tr))
    scaler = torch.amp.GradScaler("cuda", enabled=ctx.device.type == "cuda")
    ckpt = ctx.path("checkpoints", "autoencoder.pt")
    hist, best, t0 = [], float("inf"), time.perf_counter()
    print(f"[autoencoder] params={count_params(model)/1e6:.2f}M | entrada 3x{args.num_frames}x{S}x{S} -> "
          f"latente {args.latent_dim} | epochs={args.epochs_ae}")
    for ep in range(1, args.epochs_ae + 1):
        model.train(); tl, n = 0.0, 0
        for x, _, _ in tqdm(dl_tr, desc=f"[autoencoder] epoch {ep}/{args.epochs_ae}", leave=False):
            x = prep(x, True)
            with _amp(ctx):
                rec, _ = model(x)
                loss = F.mse_loss(rec.float(), x)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(x); n += len(x)
        model.eval(); vl, vn = 0.0, 0
        with torch.no_grad():
            for x, _, _ in dl_va:
                x = prep(x, False)
                with _amp(ctx):
                    rec, _ = model(x)
                vl += F.mse_loss(rec.float(), x, reduction="sum").item() / x[0].numel(); vn += len(x)
        hist.append({"epoch": ep, "train_mse": tl / n, "val_mse": vl / vn})
        flag = ""
        if vl / vn < best:
            best = vl / vn; torch.save(model.state_dict(), ckpt); flag = "  <- mejor"
        print(f"[autoencoder] ep {ep:3d} | train MSE {tl/n:.5f} | val MSE {vl/vn:.5f}{flag}")
    train_time = time.perf_counter() - t0
    model.load_state_dict(torch.load(ckpt, map_location=ctx.device)); model.eval()

    # extraer vectores latentes de TODOS los clips (sin augmentations)
    idx = ctx.df.index.to_numpy()
    Z = np.zeros((len(idx), args.latent_dim), np.float32)
    dl = _loader(ctx, idx, args.bs_ae * 2, False)
    _sync(ctx); te0 = time.perf_counter()
    with torch.no_grad():
        for x, _, ii in tqdm(dl, desc="[autoencoder] extrayendo latentes"):
            with _amp(ctx):
                z = model.encode(prep(x, False))
            Z[ii.numpy()] = z.float().cpu().numpy()
    _sync(ctx)
    enc_ms = (time.perf_counter() - te0) / len(idx) * 1000
    np.save(ctx.path("cache", "ae_latents.npy"), Z)
    enc_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("encoder_conv", "to_latent")))
    save_json({"name": "autoencoder", "history": hist, "best_val_mse": best, "params": count_params(model),
               "encoder_params": enc_params, "train_time_s": train_time, "encode_ms_per_clip": enc_ms,
               "latent_dim": args.latent_dim, "input": [3, args.num_frames, S, S]},
              ctx.path("metrics", "autoencoder.json"))
    # figura de reconstrucciones
    import matplotlib.pyplot as plt
    te = ctx.split_idx("test")[:: max(1, len(ctx.split_idx("test")) // 3)][:3]
    x, _, _ = next(iter(_loader(ctx, te, len(te), False)))
    with torch.no_grad():
        xx = prep(x, False); rec, _ = model(xx)
    xx, rec = xx.float().cpu().numpy(), rec.float().cpu().numpy()
    T = xx.shape[2]
    fig, axes = plt.subplots(2 * len(te), T, figsize=(T * 1.4, 2 * len(te) * 1.5))
    for r in range(len(te)):
        for t in range(T):
            axes[2 * r, t].imshow(xx[r, :, t].transpose(1, 2, 0)); axes[2 * r, t].axis("off")
            axes[2 * r + 1, t].imshow(np.clip(rec[r, :, t].transpose(1, 2, 0), 0, 1)); axes[2 * r + 1, t].axis("off")
        axes[2 * r, 0].set_title(f"original: {ctx.class_names[ctx.df.label[te[r]]]}", fontsize=8, loc="left")
        axes[2 * r + 1, 0].set_title("reconstrucción", fontsize=8, loc="left")
    plt.tight_layout(); plt.savefig(ctx.path("figures", "05_autoencoder_reconstrucciones.png"), dpi=110); plt.close()


# --------------------------------------------------------------------------- #
# Paso 6: XGBoost sobre los vectores latentes
# --------------------------------------------------------------------------- #
def _fit_xgb(ctx, args, X, name, extra):
    import xgboost as xgb
    tr, va, te = ctx.split_idx("train"), ctx.split_idx("val"), ctx.split_idx("test")
    ytr, yva, yte = ctx.labels(tr), ctx.labels(va), ctx.labels(te)
    use_gpu = ctx.device.type == "cuda"
    clf = xgb.XGBClassifier(
        n_estimators=args.xgb_trees, learning_rate=args.xgb_lr, max_depth=args.xgb_depth,
        subsample=0.8, colsample_bytree=0.6, min_child_weight=1, reg_lambda=1.0,
        objective="multi:softprob", eval_metric=["mlogloss", "merror"], tree_method="hist",
        device="cuda" if use_gpu else "cpu", early_stopping_rounds=args.xgb_early, n_jobs=-1,
        random_state=args.seed)
    print(f"[{name}] XGBoost: X_train={X[tr].shape} | clases={ctx.num_classes} | device={'cuda' if use_gpu else 'cpu'}")
    t0 = time.perf_counter()
    clf.fit(X[tr], ytr, eval_set=[(X[tr], ytr), (X[va], yva)], verbose=max(1, args.xgb_trees // 10))
    train_time = time.perf_counter() - t0
    t1 = time.perf_counter()
    probs = clf.predict_proba(X[te])
    ms = (time.perf_counter() - t1) / len(te) * 1000
    res = classification_metrics(probs, yte, ctx.num_classes)
    ev = clf.evals_result()
    hist = [{"round": i + 1, "train_mlogloss": ev["validation_0"]["mlogloss"][i],
             "val_mlogloss": ev["validation_1"]["mlogloss"][i],
             "train_acc": 1 - ev["validation_0"]["merror"][i],
             "val_acc": 1 - ev["validation_1"]["merror"][i]} for i in range(len(ev["validation_1"]["mlogloss"]))]
    best_it = int(getattr(clf, "best_iteration", len(hist) - 1))
    res.update({"name": name, "train_time_s": train_time, "infer_ms_per_clip_xgb": ms,
                "best_iteration": best_it, "n_trees": (best_it + 1) * ctx.num_classes,
                "history": hist, "best_val_acc": max(h["val_acc"] for h in hist), **extra})
    res["infer_ms_per_clip"] = ms + extra.get("encode_ms_per_clip", 0.0)
    save_json(res, ctx.path("metrics", f"{name}.json"))
    np.savez_compressed(ctx.path("preds", f"{name}.npz"), probs=probs.astype(np.float16), y=yte)
    clf.save_model(ctx.path("checkpoints", f"{name}.json"))
    print(f"[{name}] TEST top1={res['top1']:.4f} top5={res['top5']:.4f} macroF1={res['macro_f1']:.4f} "
          f"| entrenamiento {fmt_time(train_time)} | mejor iteración {best_it+1}")
    return res


def step_xgboost(args):
    seed_everything(args.seed)
    ctx = load_ctx(args)
    zpath = ctx.out / "cache" / "ae_latents.npy"
    if not zpath.exists():
        raise RuntimeError("Primero corre el paso 'autoencoder'")
    ae = load_json(ctx.out / "metrics" / "autoencoder.json")
    Z = np.load(zpath)
    _fit_xgb(ctx, args, Z, "xgb_autoencoder",
             {"model": "Autoencoder 3D (latente) + XGBoost", "params": ae["encoder_params"],
              "encode_ms_per_clip": ae["encode_ms_per_clip"],
              "train_time_s_encoder": ae["train_time_s"]})
    # Experimento extra (control): XGBoost sobre features del ViT preentrenado congelado
    fpath = ctx.out / "cache" / "vit_frame_features.npy"
    if fpath.exists() and not args.skip_xgb_vit:
        f = np.load(fpath).astype(np.float32)
        X = np.concatenate([f.mean(1), f.std(1)], axis=1)
        _fit_xgb(ctx, args, X, "xgb_vit_features",
                 {"model": "Features ViT preentrenado (congelado) + XGBoost", "params": None})


# --------------------------------------------------------------------------- #
# Paso 7: comparación ViT vs XGBoost + reporte
# --------------------------------------------------------------------------- #
LABELS = {"vit_scratch": "ViT desde cero", "vit_pretrained": "ViT preentrenado",
          "xgb_autoencoder": "AE + XGBoost", "xgb_vit_features": "ViT-feat + XGBoost (extra)"}


def _prf_from_confusion(cm):
    cm = np.asarray(cm, float)
    tp = np.diag(cm)
    prec = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return prec, rec, f1, cm.sum(1)


def _plot_confusion(ax, cm, class_names, title):
    cm = np.asarray(cm, float)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    n = len(class_names)
    ax.set_title(title, fontsize=10); ax.set_xlabel("predicho"); ax.set_ylabel("real")
    if n <= 30:
        ax.set_xticks(range(n), class_names, rotation=90, fontsize=6 if n > 15 else 8)
        ax.set_yticks(range(n), class_names, fontsize=6 if n > 15 else 8)
    if n <= 15:
        for i in range(n):
            for j in range(n):
                if cm[i, j] > 0:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                            color="white" if cmn[i, j] > 0.5 else "black")
    return im


def _plot_overfitting(ctx, R):
    """Curvas train vs validación de TODOS los modelos para diagnosticar sobreajuste."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    panels = []
    for k in ["vit_scratch", "vit_pretrained"]:
        if k in R:
            h = R[k]["history"]; ep = [e["epoch"] for e in h]
            panels.append((f"{LABELS[k]}: loss", "época", ep, [e["train_loss"] for e in h], [e["val_loss"] for e in h], "min"))
            panels.append((f"{LABELS[k]}: accuracy", "época", ep, [e["train_acc"] for e in h], [e["val_acc"] for e in h], "max"))
    for k in ["xgb_autoencoder", "xgb_vit_features"]:
        if k in R:
            h = R[k]["history"]; rd = [e["round"] for e in h]
            panels.append((f"{LABELS[k]}: log-loss", "ronda de boosting", rd, [e["train_mlogloss"] for e in h],
                           [e["val_mlogloss"] for e in h], "min"))
            if "train_acc" in h[0]:
                panels.append((f"{LABELS[k]}: accuracy", "ronda de boosting", rd, [e["train_acc"] for e in h],
                               [e["val_acc"] for e in h], "max"))
    for fname, title in [("autoencoder", "Autoencoder: MSE de reconstrucción")]:
        p = ctx.out / "metrics" / f"{fname}.json"
        if p.exists():
            h = load_json(p)["history"]
            panels.append((title, "época", [e["epoch"] for e in h], [e["train_mse"] for e in h], [e["val_mse"] for e in h], "min"))
    p = ctx.out / "metrics" / "siamese.json"
    if p.exists():
        h = load_json(p)["history"]
        panels.append(("Siamesa: triplet loss (train) / mAP (val)", "época", [e["epoch"] for e in h],
                       [e["loss"] for e in h], [e["val_mAP"] for e in h], "max"))
    if not panels:
        return
    cols = 2
    rows = math.ceil(len(panels) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (title, xl, x, tr, va, mode) in zip(axes, panels):
        ax.plot(x, tr, "-o", ms=3, label="train")
        ax.plot(x, va, "-o", ms=3, label="validación")
        best = int(np.argmin(va) if mode == "min" else np.argmax(va))
        ax.axvline(x[best], color="gray", ls="--", lw=1, label=f"mejor val ({x[best]})")
        ax.set_title(title, fontsize=10); ax.set_xlabel(xl); ax.legend(fontsize=7); ax.grid(alpha=.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes[len(panels):]:
        ax.axis("off")
    plt.suptitle("Diagnóstico de sobreajuste: curvas de entrenamiento vs validación", fontsize=12)
    plt.tight_layout(); plt.savefig(ctx.path("figures", "07_overfitting_curvas.png"), dpi=120); plt.close()


def step_compare(args):
    import matplotlib.pyplot as plt
    ctx = load_ctx(args)
    R = {}
    for k in LABELS:
        p = ctx.out / "metrics" / f"{k}.json"
        if p.exists():
            R[k] = load_json(p)
    if not R:
        raise RuntimeError("No hay métricas todavía. Corre los pasos anteriores.")
    names = list(R)
    rows = []
    for k in names:
        r = R[k]
        prec, rec, f1, sup = _prf_from_confusion(r["confusion"])
        r["_prec"], r["_rec"], r["_f1"] = prec, rec, f1
        # reporte por clase (precision / recall / F1 / soporte)
        pd.DataFrame({"clase": ctx.class_names, "precision": prec, "recall": rec, "f1": f1,
                      "soporte": sup.astype(int)}).to_csv(ctx.path("metrics", f"reporte_por_clase_{k}.csv"), index=False)
        tt = r["train_time_s"] + r.get("train_time_s_encoder", 0.0)
        last = r["history"][-1]
        gap = (last.get("train_acc", np.nan) - last.get("val_acc", np.nan))
        rows.append({"Modelo": LABELS[k], "Accuracy": r["top1"], "Top-5": r["top5"],
                     "Precision": float(prec.mean()), "Recall": float(rec.mean()), "F1": float(f1.mean()),
                     "Brecha train-val": gap,
                     "Parámetros (M)": (r["params"] / 1e6) if r.get("params") else np.nan,
                     "Entrenamiento": fmt_time(tt), "Entren. (s)": tt,
                     "Inferencia (ms/clip)": r["infer_ms_per_clip"]})
    table = pd.DataFrame(rows)
    table.to_csv(ctx.path("metrics", "comparacion.csv"), index=False)

    # 1) barras: accuracy, precision, recall, F1 (macro)
    mets = ["Accuracy", "Precision", "Recall", "F1", "Top-5"]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    w = 0.8 / len(mets)
    xs = np.arange(len(names))
    for i, m in enumerate(mets):
        bars = ax.bar(xs + (i - (len(mets) - 1) / 2) * w, table[m], w, label=m)
        ax.bar_label(bars, fmt="%.2f", fontsize=6)
    ax.set_xticks(xs, table["Modelo"], fontsize=9); ax.set_ylim(0, 1.08); ax.legend(ncol=5, fontsize=8)
    ax.set_ylabel("score en test (macro)")
    ax.set_title(f"UCF101 ({ctx.num_classes} clases) - Accuracy, Precision, Recall y F1 en test")
    plt.tight_layout(); plt.savefig(ctx.path("figures", "07_comparacion_metricas.png"), dpi=120); plt.close()

    # 2) eficiencia
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].barh(table["Modelo"], table["Entren. (s)"] / 60); axes[0].set_xlabel("minutos de entrenamiento")
    axes[1].barh(table["Modelo"], table["Inferencia (ms/clip)"]); axes[1].set_xlabel("ms por clip (inferencia)")
    plt.tight_layout(); plt.savefig(ctx.path("figures", "07_comparacion_eficiencia.png"), dpi=120); plt.close()

    # 3) sobreajuste: curvas train vs val de todos los modelos
    _plot_overfitting(ctx, R)

    # 4) matriz de confusión de CADA modelo + panel conjunto
    for k in names:
        fig, ax = plt.subplots(figsize=(8, 7) if ctx.num_classes <= 30 else (10, 9))
        im = _plot_confusion(ax, R[k]["confusion"], ctx.class_names,
                             f"{LABELS[k]} - matriz de confusión (normalizada por fila)\naccuracy={R[k]['top1']:.3f}")
        plt.colorbar(im, ax=ax, fraction=0.046)
        plt.tight_layout(); plt.savefig(ctx.path("figures", f"07_confusion_{k}.png"), dpi=120); plt.close()
    cols = min(2, len(names)); rws = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(rws, cols, figsize=(7 * cols, 6.3 * rws))
    axes = np.atleast_1d(axes).ravel()
    for ax, k in zip(axes, names):
        _plot_confusion(ax, R[k]["confusion"], ctx.class_names, f"{LABELS[k]} (acc={R[k]['top1']:.3f})")
    for ax in axes[len(names):]:
        ax.axis("off")
    plt.tight_layout(); plt.savefig(ctx.path("figures", "07_matrices_confusion.png"), dpi=110); plt.close()

    # 5) precision / recall / F1 por clase: mejor ViT vs AE+XGBoost
    vit_keys = [k for k in names if k.startswith("vit")]
    best_vit = max(vit_keys, key=lambda k: R[k]["top1"]) if vit_keys else None
    lines = []
    if best_vit and "xgb_autoencoder" in R:
        fv, fx = R[best_vit]["_f1"], R["xgb_autoencoder"]["_f1"]
        diff = fv - fx
        order = np.argsort(diff)
        n = min(10, ctx.num_classes // 2 or 1)
        sel = np.concatenate([order[:n], order[-n:]])
        fig, ax = plt.subplots(figsize=(9, 0.32 * len(sel) + 1.5))
        ax.barh([ctx.class_names[i] for i in sel], diff[sel], color=["tab:orange" if d < 0 else "tab:blue" for d in diff[sel]])
        ax.axvline(0, color="k", lw=.8)
        ax.set_xlabel(f"F1({LABELS[best_vit]}) - F1(AE + XGBoost)")
        ax.set_title("Clases con mayor diferencia (azul: gana ViT, naranja: gana XGBoost)")
        plt.tight_layout(); plt.savefig(ctx.path("figures", "07_f1_por_clase.png"), dpi=120); plt.close()
        if ctx.num_classes <= 30:
            fig, axes = plt.subplots(1, 3, figsize=(15, 0.28 * ctx.num_classes + 2), sharey=True)
            yy = np.arange(ctx.num_classes)
            for ax, (m, a, b) in zip(axes, [("Precision", R[best_vit]["_prec"], R["xgb_autoencoder"]["_prec"]),
                                            ("Recall", R[best_vit]["_rec"], R["xgb_autoencoder"]["_rec"]),
                                            ("F1", fv, fx)]):
                ax.barh(yy - 0.2, a, 0.4, label=LABELS[best_vit]); ax.barh(yy + 0.2, b, 0.4, label="AE + XGBoost")
                ax.set_title(m); ax.set_xlim(0, 1)
            axes[0].set_yticks(yy, ctx.class_names, fontsize=7); axes[0].invert_yaxis(); axes[2].legend(fontsize=7)
            plt.tight_layout(); plt.savefig(ctx.path("figures", "07_prf_por_clase.png"), dpi=120); plt.close()
        best_v = [ctx.class_names[i] for i in np.argsort(-fv)[:5]]
        worst_v = [ctx.class_names[i] for i in np.argsort(fv)[:5]]
        best_x = [ctx.class_names[i] for i in np.argsort(-fx)[:5]]
        worst_x = [ctx.class_names[i] for i in np.argsort(fx)[:5]]
        lines += [f"- Clases donde **{LABELS[best_vit]}** gana por más F1: " + ", ".join(ctx.class_names[i] for i in order[::-1][:5]),
                  f"- Clases donde **AE + XGBoost** gana (o pierde por menos): " + ", ".join(ctx.class_names[i] for i in order[:5]),
                  f"- Mejores clases {LABELS[best_vit]}: {', '.join(best_v)} | peores: {', '.join(worst_v)}",
                  f"- Mejores clases AE + XGBoost: {', '.join(best_x)} | peores: {', '.join(worst_x)}",
                  f"- Clases en las que el ViT supera a XGBoost: {(diff > 0).sum()} de {ctx.num_classes}"]

    _write_report(ctx, R, table, best_vit, lines)
    print(table.drop(columns=["Entren. (s)"]).round(4).to_string(index=False))
    print(f"[compare] Reporte: {ctx.out / 'REPORTE.md'}")


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                metric = c in ("Top-1", "Top-5", "Macro-F1", "mAP") or c.startswith(("recall", "precision"))
                vals.append("—" if np.isnan(v) else (f"{v:.4f}" if metric else f"{v:,.2f}"))
            else:
                vals.append(str(v))
        out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out)


def _write_report(ctx, R, table, best_vit, class_lines):
    info = load_json(ctx.out / "cache" / "info.json")
    md = [f"# Reporte automático – UCF101 ({ctx.num_classes} clases)", "",
          f"Split oficial por grupos (test = g01–g07, val = g08–g10, train = g11–g25). "
          f"Clips: {info['counts']}. Frames por clip: {info['num_frames']} @ {info['frame_size']}px.", "",
          "## 1. Clasificación: ViT vs XGBoost (test)", "",
          _md_table(table.drop(columns=["Entren. (s)"])), "",
          "Accuracy = top-1. Precision, Recall y F1 son promedios macro (todas las clases pesan igual). "
          "Brecha train-val = accuracy de train menos accuracy de validación en la última época (indicador de sobreajuste). "
          "Detalle por clase en `metrics/reporte_por_clase_<modelo>.csv`.", "",
          "![métricas](figures/07_comparacion_metricas.png)", "",
          "### Sobreajuste (train vs validación)", "", "![overfitting](figures/07_overfitting_curvas.png)", "",
          "### Matrices de confusión", "", "![confusión](figures/07_matrices_confusion.png)", "",
          "### Precision / Recall / F1 por clase", "", "![f1 por clase](figures/07_f1_por_clase.png)", "",
          "![prf por clase](figures/07_prf_por_clase.png)", "",
          "### Eficiencia", "", "![eficiencia](figures/07_comparacion_eficiencia.png)", ""]
    if "vit_scratch" in R and "vit_pretrained" in R:
        d = R["vit_pretrained"]["top1"] - R["vit_scratch"]["top1"]
        md += ["### Observaciones automáticas", "",
               f"- ViT preentrenado vs ViT desde cero: **{d*100:+.1f} puntos** de accuracy."]
        for k in ["vit_scratch", "vit_pretrained"]:
            h = R[k]["history"]; last = h[-1]; bi = int(np.argmax([e["val_acc"] for e in h]))
            md += [f"- {LABELS[k]}: train acc {last['train_acc']:.3f} vs val acc {last['val_acc']:.3f} "
                   f"(brecha {last['train_acc']-last['val_acc']:+.3f}); mejor val en la época {h[bi]['epoch']} de {len(h)}"
                   + (" → la validación dejó de mejorar antes del final: señal de sobreajuste." if bi < len(h) - 2 else ".")]
    if best_vit and "xgb_autoencoder" in R:
        d = R[best_vit]["top1"] - R["xgb_autoencoder"]["top1"]
        md += [f"- {LABELS[best_vit]} vs AE + XGBoost: diferencia de **{d*100:+.1f} puntos** de top-1."]
    if "xgb_vit_features" in R and "xgb_autoencoder" in R:
        d = R["xgb_vit_features"]["top1"] - R["xgb_autoencoder"]["top1"]
        md += [f"- Control: el MISMO XGBoost con features del ViT preentrenado obtiene {R['xgb_vit_features']['top1']:.3f} "
               f"({d*100:+.1f} pts vs latentes del AE). Si esta diferencia es grande, la limitación está en la "
               f"**representación** (el AE aprende a reconstruir píxeles, no a separar acciones), no en XGBoost."]
    md += class_lines + [""]
    if (ctx.out / "metrics" / "siamese.json").exists():
        s = load_json(ctx.out / "metrics" / "siamese.json")
        t = pd.DataFrame([{"Modelo": "Línea base (features ViT, sin entrenar)", **s["baseline_sin_triplet"]},
                          {"Modelo": "Red siamesa + triplet loss", **s["test"]}])
        md += ["## 2. Recuperación de videos similares (red siamesa, triplet loss)", "",
               "Consulta = clips de test, galería = clips de train. Recall@k = % de consultas con al menos un "
               "video de la misma clase en el top-k.", "", _md_table(t), "",
               "![ejemplos](figures/04_recuperacion_ejemplos.png)", "", "![tsne](figures/04_tsne_embeddings.png)", ""]
    if (ctx.out / "metrics" / "autoencoder.json").exists():
        a = load_json(ctx.out / "metrics" / "autoencoder.json")
        md += ["## 3. Encoder-decoder", "", f"- Entrada {a['input']} → latente de {a['latent_dim']} dims. "
               f"Mejor MSE de validación: {a['best_val_mse']:.5f}.", "",
               "![reconstrucciones](figures/05_autoencoder_reconstrucciones.png)", ""]
    (ctx.out / "REPORTE.md").write_text("\n".join(md), encoding="utf-8")
