"""Protocol v3 tree-backbone trainer:
- Trains LightGBM (256-template expert pool + F3_LGBM + 5-partition GD_LGBM) on all 16 periods (UNSW/ToN/CIC/HIK)
- Trains ET + HGB 256-template expert pools + fills + 5-partition GD on HIK0..HIK3
- Extends existing UNSW/ToN/CIC ET & HGB GD models to template partitions p3 and p4 (reusing pool_v2 for p0..p2)
Usage: python pool_v3_trees.py [seeds...]   (env NJOBS optional)
"""
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from common import *
from prepare_hikari import hik_mask_cols, hik_missing_cols

OUT = ROOT / 'results' / 'pool_v3'
P2_DIR = ROOT / 'results' / 'pool_v2' / 'main'
ALL_PERIODS = ['UNSW4', 'UNSW5', 'UNSW6', 'UNSW7', 'ToN2', 'ToN3', 'ToN4', 'ToN5',
               'CIC0', 'CIC1', 'CIC6', 'CIC7', 'HIK0', 'HIK1', 'HIK2', 'HIK3']
PSEEEDS = (0, 1, 2, 3, 4)


def make_et(seed=0):
    return ExtraTreesClassifier(n_estimators=64, min_samples_leaf=3, n_jobs=1, random_state=seed)


def make_hgb(seed=0):
    return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=31, random_state=seed)


def make_lgb(seed=0):
    return lgb.LGBMClassifier(
        n_estimators=100, num_leaves=31, learning_rate=0.1,
        n_jobs=1, verbose=-1, random_state=seed
    )


def proba(m, x):
    return m.predict_proba(x)[:, 1].astype(np.float32)


def get_schema(period):
    if period.startswith('HIK'):
        return hik_mask_cols, hik_missing_cols
    return mask_cols, missing_cols


def train_gd_for_ps(xtr, ytr, ev, ps, seed, m_miss, model_fn, use_nan=True):
    E, _, _ = partition(ps)
    rng = np.random.default_rng(10 * seed + ps)
    xs, bs = [], []
    for _ in range(4):
        mk = rng.choice(E, len(xtr))
        z = xtr.copy()
        for m in np.unique(mk):
            rows = np.where(mk == m)[0]
            mc = m_miss(m)
            if len(mc):
                z[np.ix_(rows, mc)] = np.nan if use_nan else 0.0
        xs.append(z)
        if not use_nan:
            bs.append(np.array([mask_bits(m) for m in mk]))
    yz = np.concatenate([ytr] * 4)
    xz = np.vstack(xs) if use_nan else np.hstack([np.vstack(xs), np.vstack(bs)])
    mod = model_fn(seed).fit(xz, yz)
    out = np.zeros((NT, len(ev)), np.float32)
    for m in range(NT):
        mc = m_miss(m)
        z = ev.copy()
        if len(mc):
            z[:, mc] = np.nan if use_nan else 0.0
        zi = z if use_nan else np.hstack([z, np.tile(mask_bits(m), (len(ev), 1))])
        out[m] = proba(mod, zi)
    return out


def unit(period, seed):
    path = OUT / f'{period}_trees_s{seed}.npz'
    if path.exists():
        return str(path)
    t0 = time.time()
    d = np.load(ROOT / 'data' / 'periods' / f'{period}_raw.npz')
    x = d['x'].astype(np.float32)
    y = d['y']
    g = d['g']
    xtr, ytr, xca, xte = x[g == 0], y[g == 0], x[g == 1], x[g == 2]
    ev = np.vstack([xca, xte])
    nca = len(xca)
    m_cols, m_miss = get_schema(period)
    res = {'y_cal': y[g == 1], 'y_test': y[g == 2], 'n_cal': np.int32(nca)}

    # 1. LightGBM 256-template expert pool + full-field F3_LGBM + 5-partition GD_LGBM
    pool_lgb = np.zeros((NT, len(ev)), np.float32)
    for m in range(NT):
        c = m_cols(m)
        pool_lgb[m] = proba(make_lgb(seed).fit(xtr[:, c], ytr), ev[:, c])
    res['pool_LGBM'] = pool_lgb

    full_lgb = make_lgb(seed).fit(xtr, ytr)
    f3_lgb = np.zeros((NT, len(ev)), np.float32)
    for m in range(NT):
        mc = m_miss(m)
        z = ev.copy()
        if len(mc):
            z[:, mc] = np.nan
        f3_lgb[m] = proba(full_lgb, z)
    res['F3_LGBM'] = f3_lgb

    for ps in PSEEEDS:
        res[f'GD_LGBM_p{ps}'] = train_gd_for_ps(xtr, ytr, ev, ps, seed, m_miss, make_lgb, use_nan=True)

    # 2. For HIKARI (new corpus): also train full ET & HGB pools + fills + all 5 GD partitions
    if period.startswith('HIK'):
        pool_et = np.zeros((NT, len(ev)), np.float32)
        pool_hgb = np.zeros((NT, len(ev)), np.float32)
        for m in range(NT):
            c = m_cols(m)
            pool_et[m] = proba(make_et(seed).fit(xtr[:, c], ytr), ev[:, c])
            pool_hgb[m] = proba(make_hgb(seed).fit(xtr[:, c], ytr), ev[:, c])
        res['pool_ET'] = pool_et
        res['pool_HGB'] = pool_hgb

        full_et = make_et(seed).fit(xtr, ytr)
        full_hgb = make_hgb(seed).fit(xtr, ytr)
        mean, med = xtr.mean(0), np.median(xtr, 0)
        for k in ('F0', 'F1', 'F2', 'F3'):
            res[k] = np.zeros((NT, len(ev)), np.float32)
        for m in range(NT):
            mc = m_miss(m)
            for k, val in (('F0', 0.0), ('F1', mean), ('F2', med)):
                z = ev.copy()
                if len(mc):
                    z[:, mc] = val if np.isscalar(val) else val[mc]
                res[k][m] = proba(full_et, z)
            z = ev.copy()
            if len(mc):
                z[:, mc] = np.nan
            res['F3'][m] = proba(full_hgb, z)
        for ps in PSEEEDS:
            res[f'GD_ET_p{ps}'] = train_gd_for_ps(xtr, ytr, ev, ps, seed, m_miss, make_et, use_nan=False)
            res[f'GD_HGB_p{ps}'] = train_gd_for_ps(xtr, ytr, ev, ps, seed, m_miss, make_hgb, use_nan=True)
    else:
        # UNSW/ToN/CIC: reuse pool_ET, pool_HGB, F0..F3, p0..p2 from pool_v2; only compute p3, p4 here
        for ps in (3, 4):
            res[f'GD_ET_p{ps}'] = train_gd_for_ps(xtr, ytr, ev, ps, seed, m_miss, make_et, use_nan=False)
            res[f'GD_HGB_p{ps}'] = train_gd_for_ps(xtr, ytr, ev, ps, seed, m_miss, make_hgb, use_nan=True)

    np.savez(path, **res)
    print(f'v3_trees {period} s{seed} {time.time() - t0:.1f}s', flush=True)
    return str(path)


if __name__ == '__main__':
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1]
    OUT.mkdir(parents=True, exist_ok=True)
    units = [(p, s) for p in ALL_PERIODS for s in seeds]
    print(f'pool_v3_trees units={len(units)}', flush=True)
    Parallel(n_jobs=int(os.environ.get('NJOBS', 16)))(delayed(unit)(*u) for u in units)
