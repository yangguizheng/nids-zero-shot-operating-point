"""Unified deployment latency & memory benchmark across ALL 4 backbones (ET, HGB, LGBM, GPU ResMLP)
plus real fitted MTC-GBR / MTC-Conf-15 predictors and online virtual masking (VM-200/1000/full).
"""
import os
import pickle
import time
import warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, GradientBoostingRegressor
from common import *
from evaluate_v3_deep import load_unit, thr_quantile, greedy_select, aps, POPCOUNT
from pool_v3_mlp_gpu import FeatureGatedResMLP


def timeit_ms(fn, reps=7, gpu=False):
    fn()
    if gpu and torch.cuda.is_available():
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        if gpu and torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts))


def main():
    d = np.load(ROOT / 'data' / 'periods' / 'UNSW4_raw.npz')
    x, y, g = d['x'].astype(np.float32), d['y'], d['g']
    xtr, ytr, xca, yca, xte = x[g == 0], y[g == 0], x[g == 1], y[g == 1], x[g == 2]
    xca_neg = xca[yca == 0]

    m_et = ExtraTreesClassifier(64, min_samples_leaf=3, n_jobs=1, random_state=0).fit(xtr, ytr)
    m_hgb = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=31, random_state=0).fit(xtr, ytr)
    m_lgb = lgb.LGBMClassifier(n_estimators=100, num_leaves=31, learning_rate=0.1, n_jobs=1, verbose=-1, random_state=0).fit(xtr, ytr)

    # Real MTC-GBR trained on actual UNSW4 calibration logit quantiles over exposed templates E
    unit = load_unit('UNSW4', 0)
    yc, nca = unit['y_cal'], unit['n_cal']
    neg_cal, pos_cal = (yc == 0), (yc == 1)
    E, V, T = partition(0)
    Ea, Va = np.array(E), np.array(V)
    cand = np.array(sorted(set(E) | set(V)))
    Sc_gd = unit['GD_ET_p0'][:, :nca]
    q_gd = thr_quantile(Sc_gd[:, neg_cal], 0.01)
    q_clip = np.clip(q_gd, 1e-6, 1.0 - 1e-6)
    z_real = np.log(q_clip / (1.0 - q_clip))
    X_bits = np.hstack([np.array([mask_bits(m) for m in range(NT)], float), POPCOUNT[:, None]])
    reg = GradientBoostingRegressor(max_depth=2, n_estimators=60, learning_rate=0.08, random_state=0).fit(
        X_bits[Ea], z_real[Ea]
    )

    # Real BSEL+(16) library selected on UNSW4 calibration/validation splits
    Sc_pool = unit['pool_ET'][:, :nca]
    q_pool = thr_quantile(Sc_pool[:, neg_cal], 0.001)
    rec_c = (Sc_pool[:, pos_cal] > q_pool[:, None]).mean(1)
    mar_c = np.clip(Sc_pool[:, pos_cal] - q_pool[:, None], -1, 1).mean(1)
    u_real = rec_c + 0.05 * mar_c + 0.02 * POPCOUNT + 0.01 * aps(Sc_pool, yc)
    sel16 = np.array(greedy_select(cand, Va, u_real, 16)[:16], dtype=int)
    util16 = u_real[sel16]
    order16 = np.argsort(-util16)
    sel16, util16 = sel16[order16], util16[order16]
    test_mask = int(T[0])

    rows = []
    for name, mod in (('ET', m_et), ('HGB', m_hgb), ('LGBM', m_lgb)):
        sz = len(pickle.dumps(mod)) / 1024.0
        t10k = timeit_ms(lambda mod=mod: mod.predict_proba(xte))
        t200 = timeit_ms(lambda mod=mod: np.quantile(mod.predict_proba(xca_neg[:200])[:, 1], 0.99))
        t1000 = timeit_ms(lambda mod=mod: np.quantile(mod.predict_proba(xca_neg[:1000])[:, 1], 0.99))
        tfull = timeit_ms(lambda mod=mod: np.quantile(mod.predict_proba(xca_neg)[:, 1], 0.99))
        rows.append(dict(backbone=name, device='CPU-1core', size_kb=sz, bsel16_kb=16 * sz,
                         infer_10k_ms=t10k, vm200_ms=t200, vm1000_ms=t1000, vmfull_ms=tfull))

    # GPU ResMLP timed on real UNSW4 standardized test & benign calibration tensors
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = FeatureGatedResMLP(47, 8, hidden=256).to(dev).eval()
    sz_mlp = sum(p.numel() for p in net.parameters()) * 4 / 1024.0
    mu = xtr.mean(0, keepdims=True); sd = xtr.std(0, keepdims=True) + 1e-6
    xt_t = torch.from_numpy((xte - mu) / sd).to(dev); mt_t = torch.ones(len(xte), 8, device=dev)
    xc_t = torch.from_numpy((xca_neg - mu) / sd).to(dev); mc_t = torch.ones(len(xca_neg), 8, device=dev)
    with torch.no_grad():
        t10k_m = timeit_ms(lambda: net(xt_t, mt_t), gpu=(dev.type == 'cuda'))
        t200_m = timeit_ms(lambda: net(xc_t[:200], mc_t[:200]), gpu=(dev.type == 'cuda'))
        t1000_m = timeit_ms(lambda: net(xc_t[:1000], mc_t[:1000]), gpu=(dev.type == 'cuda'))
        tfull_m = timeit_ms(lambda: net(xc_t, mc_t), gpu=(dev.type == 'cuda'))
    rows.append(dict(backbone='ResMLP', device=f'{dev.type.upper()}', size_kb=sz_mlp, bsel16_kb=np.nan,
                     infer_10k_ms=t10k_m, vm200_ms=t200_m, vm1000_ms=t1000_m, vmfull_ms=tfull_m))

    sz_mtc = len(pickle.dumps(reg)) / 1024.0
    t_mtc = timeit_ms(lambda: reg.predict(X_bits[test_mask:test_mask + 1]), reps=50)
    # Real BSEL+(16) O(K) bitmask routing on selected masks
    t_bsel = timeit_ms(lambda: sel16[np.where((sel16 & test_mask) == sel16, util16, -1.0).argmax()], reps=50)

    df = pd.DataFrame(rows)
    out = ROOT / 'results' / 'v3'
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'benchmark_4bb.csv', index=False)
    meta = dict(mtc_size_kb=round(sz_mtc, 2), mtc_switch_ms=round(t_mtc, 4),
                bsel16_switch_ms=round(t_bsel, 4), cal_cache_kb=round(xca_neg.nbytes / 1024.0, 1),
                n_cal_neg=len(xca_neg))
    pd.DataFrame([meta]).to_csv(out / 'benchmark_overhead.csv', index=False)
    print(df.round(3).to_string(index=False))
    print('Overhead:', meta)


if __name__ == '__main__':
    main()
