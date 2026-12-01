"""Punto de entrada del laboratorio UCF101.

Ejemplos:
    python run.py all --data /ruta/archive.zip            # todo el flujo (101 clases)
    python run.py all --data /ruta/UCF-101                # carpeta ya descomprimida
    python run.py all --download                          # descarga desde Kaggle con kagglehub
    python run.py all --data ... --num_classes 10         # prueba rápida con 10 clases
    python run.py vit_pretrained                          # un solo paso (requiere 'prepare' antes)

Pasos (en orden): prepare, vit_scratch, vit_pretrained, features, siamese, autoencoder, xgboost, compare
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback

from src import experiments as E
from src.utils import default_num_workers, fmt_time

STEPS = {
    "prepare": E.step_prepare,
    "vit_scratch": E.step_vit_scratch,
    "vit_pretrained": E.step_vit_pretrained,
    "features": E.step_features,
    "siamese": E.step_siamese,
    "autoencoder": E.step_autoencoder,
    "xgboost": E.step_xgboost,
    "compare": E.step_compare,
}


def build_parser():
    p = argparse.ArgumentParser(description="Laboratorio UCF101: ViT, red siamesa (triplet) y AE + XGBoost")
    p.add_argument("steps", nargs="+", help=f"'all' o uno o más de: {', '.join(STEPS)}")
    g = p.add_argument_group("datos")
    g.add_argument("--data", help="carpeta con los videos, archive.zip (Kaggle) o UCF101.rar (oficial)")
    g.add_argument("--download", action="store_true", help="descargar con kagglehub (matthewjansen/ucf101-action-recognition)")
    g.add_argument("--out", default="outputs", help="carpeta de salida (cache, checkpoints, métricas, figuras)")
    g.add_argument("--num_classes", type=int, default=None, help="usar solo las primeras N clases (default: 101)")
    g.add_argument("--max_per_class", type=int, default=None, help="máximo de clips por clase (pruebas)")
    g.add_argument("--num_frames", type=int, default=8)
    g.add_argument("--frame_size", type=int, default=128, help="tamaño al que se guardan los frames")
    g.add_argument("--crop", type=int, default=112, help="recorte usado por los ViT")
    g.add_argument("--workers", type=int, default=default_num_workers())
    g.add_argument("--n_jobs", type=int, default=-1, help="procesos para extraer frames")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--force", action="store_true", help="recalcular features aunque existan")

    g = p.add_argument_group("ViT desde cero")
    g.add_argument("--epochs_scratch", type=int, default=40)
    g.add_argument("--bs_scratch", type=int, default=32)
    g.add_argument("--lr_scratch", type=float, default=5e-4)
    g.add_argument("--warmup_scratch", type=int, default=5)
    g.add_argument("--vit_dim", type=int, default=256)
    g.add_argument("--vit_depth", type=int, default=6)
    g.add_argument("--vit_heads", type=int, default=4)
    g.add_argument("--patch", type=int, default=16)
    g.add_argument("--tubelet", type=int, default=2)

    g = p.add_argument_group("ViT preentrenado")
    g.add_argument("--pt_model", default="vit_small_patch16_224.augreg_in21k_ft_in1k", help="nombre timm")
    g.add_argument("--epochs_pt", type=int, default=6)
    g.add_argument("--bs_pt", type=int, default=8, help="clips por batch (x num_frames imágenes)")
    g.add_argument("--lr_pt_backbone", type=float, default=3e-5)
    g.add_argument("--lr_pt_head", type=float, default=5e-4)
    g.add_argument("--warmup_pt", type=int, default=1)
    g.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (menos VRAM, más lento)")
    g.add_argument("--no_pretrained_weights", action="store_true", help="SOLO para pruebas sin internet")
    g.add_argument("--bs_features", type=int, default=32)

    g = p.add_argument_group("red siamesa")
    g.add_argument("--epochs_siam", type=int, default=40)
    g.add_argument("--siam_p", type=int, default=16, help="clases por batch")
    g.add_argument("--siam_k", type=int, default=4, help="clips por clase en el batch")
    g.add_argument("--siam_dim", type=int, default=256)
    g.add_argument("--emb_dim", type=int, default=128)
    g.add_argument("--margin", type=float, default=0.2)
    g.add_argument("--lr_siam", type=float, default=1e-3)

    g = p.add_argument_group("encoder-decoder + XGBoost")
    g.add_argument("--epochs_ae", type=int, default=30)
    g.add_argument("--bs_ae", type=int, default=32)
    g.add_argument("--lr_ae", type=float, default=1e-3)
    g.add_argument("--ae_size", type=int, default=64)
    g.add_argument("--ae_width", type=int, default=32)
    g.add_argument("--latent_dim", type=int, default=256)
    g.add_argument("--xgb_trees", type=int, default=600)
    g.add_argument("--xgb_lr", type=float, default=0.1)
    g.add_argument("--xgb_depth", type=int, default=6)
    g.add_argument("--xgb_early", type=int, default=40)
    g.add_argument("--skip_xgb_vit", action="store_true", help="omitir el experimento extra XGBoost+features ViT")

    p.add_argument("--smoke", action="store_true", help="configuración diminuta para verificar que todo corre")
    return p


def apply_smoke(a):
    a.epochs_scratch, a.epochs_pt, a.epochs_siam, a.epochs_ae = 2, 1, 3, 2
    a.warmup_scratch, a.warmup_pt = 1, 0
    a.vit_dim, a.vit_depth, a.vit_heads = 64, 2, 2
    a.pt_model = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"
    a.bs_scratch, a.bs_pt, a.bs_ae, a.bs_features = 8, 4, 8, 8
    a.xgb_trees, a.xgb_early = 20, 5
    a.siam_p, a.siam_k = 4, 4


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.smoke:
        apply_smoke(args)
    steps = list(STEPS) if args.steps == ["all"] else args.steps
    for s in steps:
        if s not in STEPS:
            raise SystemExit(f"Paso desconocido: {s}. Opciones: all, {', '.join(STEPS)}")
    t0 = time.perf_counter()
    for s in steps:
        print("\n" + "=" * 80 + f"\n>>> PASO: {s}\n" + "=" * 80, flush=True)
        ts = time.perf_counter()
        try:
            STEPS[s](args)
        except Exception:
            traceback.print_exc()
            print(f"\n[ERROR] Falló el paso '{s}'. Puedes relanzar solo ese paso: python run.py {s} --out {args.out} ...")
            sys.exit(1)
        print(f">>> {s} terminado en {fmt_time(time.perf_counter() - ts)}", flush=True)
    print(f"\nTodo listo en {fmt_time(time.perf_counter() - t0)}. Resultados en: {args.out}/REPORTE.md")


if __name__ == "__main__":
    main()
