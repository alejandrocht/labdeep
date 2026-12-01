"""Modelos del laboratorio.

1. VideoViT            -> ViT para video implementado DESDE CERO (tubelets 3D + Transformer).
2. PretrainedFrameViT  -> ViT preentrenado en ImageNet (timm) aplicado por frame + Transformer temporal.
3. SiameseEncoder      -> Red siamesa (pesos compartidos) que proyecta un video a un embedding L2.
4. VideoAutoencoder    -> Encoder-decoder convolucional 3D con vector latente (para XGBoost).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Bloques Transformer escritos a mano
# --------------------------------------------------------------------------- #
class DropPath(nn.Module):
    """Stochastic depth: apaga ramas residuales completas durante el entrenamiento."""

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class MultiHeadSelfAttention(nn.Module):
    """Atención multi-cabeza: softmax(Q K^T / sqrt(d)) V, implementada explícitamente."""

    def __init__(self, dim: int, heads: int, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert dim % heads == 0, "dim debe ser divisible por heads"
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                      # (B, heads, N, head_dim)
        attn = (q @ k.transpose(-2, -1)) * self.scale          # (B, heads, N, N)
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)      # concatena cabezas
        return self.proj_drop(self.proj(out))


class MLP(nn.Module):
    def __init__(self, dim: int, ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        hidden = int(dim * ratio)
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, dim), nn.Dropout(drop))

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Bloque pre-norm: x + Attn(LN(x)) ; x + MLP(LN(x))."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, drop: float = 0.0,
                 attn_drop: float = 0.0, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, heads, attn_drop, drop)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio, drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Conv3d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out")
        if m.bias is not None:
            nn.init.zeros_(m.bias)


# --------------------------------------------------------------------------- #
# 1) ViT para video desde cero
# --------------------------------------------------------------------------- #
class TubeletEmbedding(nn.Module):
    """Divide el video en tubos (t x p x p) y proyecta cada uno a un token de dimensión `dim`."""

    def __init__(self, in_ch: int, dim: int, tubelet: int, patch: int):
        super().__init__()
        self.proj = nn.Conv3d(in_ch, dim, kernel_size=(tubelet, patch, patch), stride=(tubelet, patch, patch))

    def forward(self, x):                      # (B, C, T, H, W)
        x = self.proj(x)                       # (B, D, T', H', W')
        return x.flatten(2).transpose(1, 2)    # (B, N, D)


class VideoViT(nn.Module):
    def __init__(self, num_classes: int, num_frames: int = 8, img_size: int = 112, patch: int = 16,
                 tubelet: int = 2, dim: int = 256, depth: int = 6, heads: int = 4, mlp_ratio: float = 4.0,
                 drop: float = 0.1, drop_path: float = 0.1):
        super().__init__()
        assert img_size % patch == 0 and num_frames % tubelet == 0
        self.embed = TubeletEmbedding(3, dim, tubelet, patch)
        n_tokens = (num_frames // tubelet) * (img_size // patch) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens + 1, dim))
        self.pos_drop = nn.Dropout(drop)
        dpr = [drop_path * i / max(1, depth - 1) for i in range(depth)]
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, mlp_ratio, drop, 0.0, dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(_init_weights)

    def forward_features(self, x):
        x = self.embed(x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = self.pos_drop(torch.cat([cls, x], dim=1) + self.pos_embed)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 0]               # token CLS

    def forward(self, x):
        return self.head(self.forward_features(x))


# --------------------------------------------------------------------------- #
# 2) ViT preentrenado (por frame) + Transformer temporal
# --------------------------------------------------------------------------- #
class PretrainedFrameViT(nn.Module):
    def __init__(self, num_classes: int, model_name: str = "vit_small_patch16_224.augreg_in21k_ft_in1k",
                 pretrained: bool = True, num_frames: int = 8, temporal_depth: int = 1, drop: float = 0.1,
                 grad_checkpointing: bool = False):
        super().__init__()
        import timm

        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        if grad_checkpointing:
            self.backbone.set_grad_checkpointing(True)
        d = self.backbone.num_features
        self.feat_dim = d
        self.temporal_pos = nn.Parameter(torch.zeros(1, num_frames, d))
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)
        self.temporal = nn.ModuleList([TransformerBlock(d, max(1, d // 64), 4.0, drop) for _ in range(temporal_depth)])
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(d, num_classes)
        for m in [*self.temporal, self.norm, self.head]:
            m.apply(_init_weights)

    def data_config(self) -> dict:
        import timm

        return timm.data.resolve_data_config({}, model=self.backbone)

    def frame_features(self, x):                # x: (B, C, T, H, W)
        B, C, T, H, W = x.shape
        f = self.backbone(x.transpose(1, 2).reshape(B * T, C, H, W))
        return f.view(B, T, -1)                  # (B, T, d)

    def forward(self, x):
        f = self.frame_features(x) + self.temporal_pos[:, : x.shape[2]]
        for blk in self.temporal:
            f = blk(f)
        return self.head(self.drop(self.norm(f.mean(1))))

    def param_groups(self, lr_backbone: float, lr_head: float, wd: float):
        bb = [p for p in self.backbone.parameters() if p.requires_grad]
        rest = [p for n, p in self.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        return [{"params": bb, "lr": lr_backbone, "weight_decay": wd},
                {"params": rest, "lr": lr_head, "weight_decay": wd}]


# --------------------------------------------------------------------------- #
# 3) Red siamesa (triplet loss)
# --------------------------------------------------------------------------- #
class SiameseEncoder(nn.Module):
    """Rama compartida f(.) de la red siamesa. Recibe las features por frame de un video
    (T, d_in) y devuelve un embedding normalizado (L2) de `emb_dim` dimensiones.
    Ancla, positivo y negativo pasan por ESTA MISMA red (mismos pesos)."""

    def __init__(self, in_dim: int, num_frames: int = 8, dim: int = 256, depth: int = 2, heads: int = 4,
                 emb_dim: int = 128, drop: float = 0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim))
        self.pos = nn.Parameter(torch.zeros(1, num_frames, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, 4.0, drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, emb_dim))
        self.apply(_init_weights)

    def forward(self, f):                       # (B, T, d_in)
        x = self.inp(f) + self.pos[:, : f.shape[1]]
        for blk in self.blocks:
            x = blk(x)
        return F.normalize(self.proj(self.norm(x).mean(1)), dim=-1)


def batch_hard_triplet_loss(emb: torch.Tensor, labels: torch.Tensor, margin: float = 0.2):
    """Triplet loss con minado 'batch-hard' (Hermans et al., 2017).
    Para cada ancla: positivo MÁS LEJANO de su clase y negativo MÁS CERCANO de otra clase.
    L = mean( max(0, d(a,p) - d(a,n) + margin) )."""
    d = torch.cdist(emb, emb)                                     # distancias euclídeas
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    d_ap = d.masked_fill(~same | eye, float("-inf")).max(1).values
    d_an = d.masked_fill(same, float("inf")).min(1).values
    valid = torch.isfinite(d_ap) & torch.isfinite(d_an)
    losses = F.relu(d_ap - d_an + margin)[valid]
    loss = losses.mean() if len(losses) else emb.sum() * 0
    active = (losses > 0).float().mean() if len(losses) else torch.tensor(0.0)
    return loss, active, d_ap[valid].mean(), d_an[valid].mean()


# --------------------------------------------------------------------------- #
# 4) Encoder-decoder convolucional 3D
# --------------------------------------------------------------------------- #
def _conv(cin, cout, stride):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm3d(cout), nn.LeakyReLU(0.1, True))


def _deconv(cin, cout, kernel, stride, padding):
    return nn.Sequential(nn.ConvTranspose3d(cin, cout, kernel, stride, padding, bias=False),
                         nn.BatchNorm3d(cout), nn.LeakyReLU(0.1, True))


class VideoAutoencoder(nn.Module):
    """Encoder: (3,T,S,S) -> vector latente z (latent_dim). Decoder: z -> (3,T,S,S).
    Requiere T múltiplo de 8 y S múltiplo de 16 (p.ej. T=8, S=64)."""

    def __init__(self, num_frames: int = 8, size: int = 64, latent_dim: int = 256, width: int = 32):
        super().__init__()
        assert num_frames % 8 == 0 and size % 16 == 0, "usa T múltiplo de 8 y tamaño múltiplo de 16"
        w = width
        self.encoder_conv = nn.Sequential(
            _conv(3, w, (1, 2, 2)),          # T,   S/2
            _conv(w, 2 * w, (2, 2, 2)),      # T/2, S/4
            _conv(2 * w, 4 * w, (2, 2, 2)),  # T/4, S/8
            _conv(4 * w, 8 * w, (2, 2, 2)),  # T/8, S/16
        )
        self.enc_shape = (8 * w, num_frames // 8, size // 16, size // 16)
        flat = math.prod(self.enc_shape)
        self.to_latent = nn.Linear(flat, latent_dim)
        self.from_latent = nn.Sequential(nn.Linear(latent_dim, flat), nn.LeakyReLU(0.1, True))
        self.decoder_conv = nn.Sequential(
            _deconv(8 * w, 4 * w, 4, 2, 1),                    # x2 en T,H,W
            _deconv(4 * w, 2 * w, 4, 2, 1),
            _deconv(2 * w, w, 4, 2, 1),
            nn.ConvTranspose3d(w, 3, (3, 4, 4), (1, 2, 2), (1, 1, 1)),  # x2 solo en H,W
            nn.Sigmoid(),
        )

    def encode(self, x):
        return self.to_latent(self.encoder_conv(x).flatten(1))

    def decode(self, z):
        return self.decoder_conv(self.from_latent(z).view(-1, *self.enc_shape))

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z
