"""Protocol v3 GPU Neural NIDS Backbone (RTX 4090): Feature-Gated Residual MLP (ResMLP)
Trains on all 16 periods (UNSW, ToN, CIC, HIKARI) x 2 seeds:
- Full-field ResMLP evaluated under zero-fill (F0_MLP) and train-mean fill (F1_MLP)
- Core-only ResMLP (CORE_MLP)
- Group-Dropout Feature-Gated ResMLP (GD_MLP) across all 5 template partitions (p0..p4)
- Also benchmarks GPU batch inference and template-switch latency.
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from common import *
from prepare_hikari import hik_mask_cols, hik_missing_cols

OUT = ROOT / 'results' / 'pool_v3'
ALL_PERIODS = ['UNSW4', 'UNSW5', 'UNSW6', 'UNSW7', 'ToN2', 'ToN3', 'ToN4', 'ToN5',
               'CIC0', 'CIC1', 'CIC6', 'CIC7', 'HIK0', 'HIK1', 'HIK2', 'HIK3']
PSEEDS = (0, 1, 2, 3, 4)
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class FeatureGatedResMLP(nn.Module):
    """Residual MLP with learned feature-group mask gating for incomplete telemetry NIDS."""
    def __init__(self, d_in, d_mask, hidden=256, dropout=0.1):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(d_mask, d_in), nn.Sigmoid()) if d_mask > 0 else None
        self.in_proj = nn.Sequential(nn.Linear(d_in + d_mask, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.b1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.b2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, m=None):
        if self.gate is not None and m is not None:
            x = x * self.gate(m)
            h = self.in_proj(torch.cat([x, m], dim=-1))
        else:
            h = self.in_proj(x)
        h = self.act(h + self.b1(h))
        h = self.act(h + self.b2(h))
        return self.head(h).squeeze(-1)


def preprocess(xtr, ev):
    # Signed log1p stabilizes heavy-tailed byte/rate counts; fit mean/std strictly on train
    def slog(a):
        return np.sign(a) * np.log1p(np.abs(a))
    tr = slog(xtr.astype(np.float32))
    e = slog(ev.astype(np.float32))
    mu = tr.mean(0, keepdims=True)
    sd = tr.std(0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return np.clip((tr - mu) / sd, -10.0, 10.0), np.clip((e - mu) / sd, -10.0, 10.0)


def build_col_masks(period, d):
    m_miss = hik_missing_cols if period.startswith('HIK') else missing_cols
    cm = np.ones((NT, d), dtype=np.float32)
    gm = np.zeros((NT, NG), dtype=np.float32)
    for m in range(NT):
        mc = m_miss(m)
        if len(mc):
            cm[m, mc] = 0.0
        gm[m] = mask_bits(m)
    return torch.tensor(cm, device=DEV), torch.tensor(gm, device=DEV)


def train_mlp(xtr_t, ytr_t, d_in, d_mask, seed, E_list=None, cm_t=None, gm_t=None, epochs=25, bs=1024):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = FeatureGatedResMLP(d_in, d_mask, hidden=256, dropout=0.1).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    n = xtr_t.shape[0]
    E_t = torch.tensor(E_list, dtype=torch.long, device=DEV) if E_list is not None else None
    net.train()
    for _ in range(epochs):
        # 2 passes per epoch for GD (fresh dynamic masks each step = 50 mask-augmented passes!)
        passes = 2 if E_t is not None else 1
        for _ in range(passes):
            perm = torch.randperm(n, device=DEV)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                xb, yb = xtr_t[idx], ytr_t[idx]
                if E_t is not None:
                    mk = E_t[torch.randint(0, len(E_t), (len(idx),), device=DEV)]
                    xb = xb * cm_t[mk]
                    mb = gm_t[mk]
                else:
                    mb = None
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(net(xb, mb), yb)
                loss.backward()
                opt.step()
        sched.step()
    net.eval()
    return net


@torch.no_grad()
def score_all_templates(net, ev_t, cm_t, gm_t, use_mask=True, fill_val=0.0):
    ne = ev_t.shape[0]
    out = np.zeros((NT, ne), dtype=np.float32)
    bs = 4096
    for m in range(NT):
        col_m = cm_t[m:m + 1]
        if isinstance(fill_val, (int, float)) and fill_val == 0.0:
            xm = ev_t * col_m
        else:
            xm = ev_t * col_m + (1.0 - col_m) * fill_val
        mb = gm_t[m:m + 1].expand(bs, -1) if use_mask else None
        preds = []
        for i in range(0, ne, bs):
            xb = xm[i:i + bs]
            mbi = mb[:len(xb)] if use_mask else None
            preds.append(torch.sigmoid(net(xb, mbi)).cpu().numpy())
        out[m] = np.concatenate(preds)
    return out


def unit(period, seed):
    path = OUT / f'{period}_mlp_s{seed}.npz'
    if path.exists():
        return str(path)
    t0 = time.time()
    d = np.load(ROOT / 'data' / 'periods' / f'{period}_raw.npz')
    x, y, g = d['x'].astype(np.float32), d['y'], d['g']
    xtr, ytr, xca, xte = x[g == 0], y[g == 0], x[g == 1], x[g == 2]
    ev = np.vstack([xca, xte])
    xtr_s, ev_s = preprocess(xtr, ev)
    # Also compute standardized representation of raw zero (for F0 zero-fill in raw space!)
    zero_raw_s = preprocess(xtr, np.zeros((1, x.shape[1]), dtype=np.float32))[1][0]

    xtr_t = torch.tensor(xtr_s, device=DEV)
    ytr_t = torch.tensor(ytr.astype(np.float32), device=DEV)
    ev_t = torch.tensor(ev_s, device=DEV)
    z0_t = torch.tensor(zero_raw_s, device=DEV).unsqueeze(0)
    cm_t, gm_t = build_col_masks(period, x.shape[1])

    res = {'y_cal': y[g == 1], 'y_test': y[g == 2], 'n_cal': np.int32(len(xca))}

    # 1. Full-field standard MLP: F0_MLP (zero fill in raw space) & F1_MLP (train mean fill = 0 in z-score space)
    net_full = train_mlp(xtr_t, ytr_t, x.shape[1], 0, seed=100 + seed, epochs=25)
    res['F0_MLP'] = score_all_templates(net_full, ev_t, cm_t, gm_t, use_mask=False, fill_val=z0_t)
    res['F1_MLP'] = score_all_templates(net_full, ev_t, cm_t, gm_t, use_mask=False, fill_val=0.0)

    # 2. Core-only MLP
    m_cols = hik_mask_cols if period.startswith('HIK') else mask_cols
    c0 = m_cols(0)
    net_core = train_mlp(xtr_t[:, c0], ytr_t, len(c0), 0, seed=200 + seed, epochs=25)
    with torch.no_grad():
        p0 = torch.sigmoid(net_core(ev_t[:, c0], None)).cpu().numpy().astype(np.float32)
    res['CORE_MLP'] = p0

    # 3. Feature-Gated Group-Dropout ResMLP across all 5 partitions
    for ps in PSEEDS:
        E, _, _ = partition(ps)
        net_gd = train_mlp(xtr_t, ytr_t, x.shape[1], NG, seed=1000 * seed + ps, E_list=E, cm_t=cm_t, gm_t=gm_t, epochs=25)
        res[f'GD_MLP_p{ps}'] = score_all_templates(net_gd, ev_t, cm_t, gm_t, use_mask=True, fill_val=0.0)

    np.savez(path, **res)
    print(f'v3_mlp {period} s{seed} {time.time() - t0:.1f}s (device={DEV})', flush=True)
    return str(path)


if __name__ == '__main__':
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f'pool_v3_mlp_gpu device={DEV} units={len(ALL_PERIODS)*len(seeds)}', flush=True)
    for p in ALL_PERIODS:
        for s in seeds:
            unit(p, s)
