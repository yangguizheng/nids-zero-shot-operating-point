"""Dual-backbone (ET + HGB) expert pool, fill baselines and group-dropout models for Protocol v2.
Usage: python pool_v2.py <phase> [seeds...]   (env CORPSEL, GDROP, NJOBS optional)
"""
import os
import sys
import time
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from common import *

OUT = ROOT / 'results' / 'pool_v2' / TAG
ACTIVE = mask_cols(FULL)
POS = {c: i for i, c in enumerate(ACTIVE)}


def cols_r(m):
    return np.array([POS[c] for c in mask_cols(m)])


def miss_r(m):
    return np.array([POS[c] for c in missing_cols(m) if c in POS], dtype=int)


def make_et(n=64, seed=0):
    return ExtraTreesClassifier(n_estimators=n, min_samples_leaf=3, n_jobs=1, random_state=seed)


def make_hgb(seed=0):
    return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=31, random_state=seed)


def proba(model, x):
    return model.predict_proba(x)[:, 1].astype(np.float32)


def unit(period, phase, seed):
    path = OUT / f'{period}_{phase}_s{seed}.npz'
    if path.exists():
        return str(path)
    d = np.load(ROOT / 'data' / 'periods' / f'{period}_{phase}.npz')
    x = d['x'][:, ACTIVE].astype(np.float32)
    y = d['y']
    g = d['g']
    xtr, ytr, xca, xte = x[g == 0], y[g == 0], x[g == 1], x[g == 2]
    ev = np.vstack([xca, xte])
    nca = len(xca)
    t0 = time.time()
    res = {'y_cal': y[g == 1], 'y_test': y[g == 2], 'n_cal': np.int32(nca)}

    # 1. Dual-backbone 256-template expert pools (ET and HGB)
    pool_et = np.zeros((NT, len(ev)), np.float32)
    pool_hgb = np.zeros((NT, len(ev)), np.float32)
    for m in range(NT):
        c = cols_r(m)
        pool_et[m] = proba(make_et(64, seed).fit(xtr[:, c], ytr), ev[:, c])
        pool_hgb[m] = proba(make_hgb(seed).fit(xtr[:, c], ytr), ev[:, c])
    res['pool_ET'] = pool_et
    res['pool_HGB'] = pool_hgb

    # 2. Full-field models with fills / native NaN
    full_et = make_et(64, seed).fit(xtr, ytr)
    full_hgb = make_hgb(seed).fit(xtr, ytr)
    mean = xtr.mean(0)
    med = np.median(xtr, 0)
    f = {k: np.zeros((NT, len(ev)), np.float32) for k in ('F0', 'F1', 'F2', 'F3')}
    for m in range(NT):
        mc = miss_r(m)
        for k, val in (('F0', 0.0), ('F1', mean), ('F2', med)):
            z = ev.copy()
            if len(mc):
                z[:, mc] = val if np.isscalar(val) else val[mc]
            f[k][m] = proba(full_et, z)
        z = ev.copy()
        if len(mc):
            z[:, mc] = np.nan
        f['F3'][m] = proba(full_hgb, z)
    res.update(f)

    # 3. Group-dropout models (ET with mask indicators, HGB with native NaN), one per template partition
    for ps in (0, 1, 2):
        E, _, _ = partition(ps)
        rng = np.random.default_rng(10 * seed + ps)
        xz_l, xn_l, bs = [], [], []
        for _ in range(4):
            mk = rng.choice(E, len(xtr))
            z = xtr.copy()
            zn = xtr.copy()
            for m in np.unique(mk):
                rows = np.where(mk == m)[0]
                mc = miss_r(m)
                if len(mc):
                    z[np.ix_(rows, mc)] = 0.0
                    zn[np.ix_(rows, mc)] = np.nan
            xz_l.append(z)
            xn_l.append(zn)
            bs.append(np.array([mask_bits(m) for m in mk]))
        yz = np.concatenate([ytr] * 4)
        xz = np.hstack([np.vstack(xz_l), np.vstack(bs)])
        xn = np.vstack(xn_l)
        gd_et = make_et(64, seed).fit(xz, yz)
        gd_hgb = make_hgb(seed).fit(xn, yz)
        a = np.zeros((NT, len(ev)), np.float32)
        b = np.zeros((NT, len(ev)), np.float32)
        for m in range(NT):
            mc = miss_r(m)
            z = ev.copy()
            zn = ev.copy()
            if len(mc):
                z[:, mc] = 0.0
                zn[:, mc] = np.nan
            zi = np.hstack([z, np.tile(mask_bits(m), (len(ev), 1))])
            a[m] = proba(gd_et, zi)
            b[m] = proba(gd_hgb, zn)
        res[f'GD_ET_p{ps}'] = a
        res[f'GD_HGB_p{ps}'] = b

    np.savez(path, **res)
    print(f'{period} {phase} s{seed} {time.time() - t0:.1f}s', flush=True)
    return str(path)


if __name__ == '__main__':
    phase = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]] or [0, 1]
    OUT.mkdir(parents=True, exist_ok=True)
    corps = [c for c in os.environ.get('CORPSEL', ','.join(ALLCORP)).split(',') if c]
    units = []
    for corpus in corps:
        pf = ROOT / 'results' / f'{corpus}_profile.csv'
        if not pf.exists():
            continue
        tab = pd.read_csv(pf)
        for p in tab[(tab.phase == phase) & tab.usable].period:
            units += [(p, phase, s) for s in seeds]
    print(f'pool_v2 [{TAG}] phase={phase} units={len(units)}', flush=True)
    Parallel(n_jobs=int(os.environ.get('NJOBS', 12)))(delayed(unit)(*u) for u in units)
