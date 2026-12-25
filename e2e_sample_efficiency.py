"""True End-to-End Exposed-Template Sample Efficiency (|E| in {12, 24, 48, 96}):
Retrains GD_ET and GD_LGBM from scratch using ONLY |E| exposed training templates (fixed |V|=32, |T|=128)
across all 16 periods, and evaluates GD+T0, GD+MTC-GBR, GD+MTC-Conf-15, and GD+T1-VM.
"""
import os
import time
import warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier
from common import *
from prepare_hikari import hik_missing_cols
from evaluate_v2 import thr_quantile, eval_metrics
from evaluate_v2_1 import fit_mtc_atom_safe

ALL_PERIODS = ['UNSW4', 'UNSW5', 'UNSW6', 'UNSW7', 'ToN2', 'ToN3', 'ToN4', 'ToN5',
               'CIC0', 'CIC1', 'CIC6', 'CIC7', 'HIK0', 'HIK1', 'HIK2', 'HIK3']
NES = (12, 24, 48, 96)


def unit(period):
    t0 = time.time()
    corpus = 'HIK' if period.startswith('HIK') else ('UNSW' if period.startswith('UNSW') else ('ToN' if period.startswith('ToN') else 'CIC'))
    m_miss = hik_missing_cols if period.startswith('HIK') else missing_cols
    d = np.load(ROOT / 'data' / 'periods' / f'{period}_raw.npz')
    x, y, g = d['x'].astype(np.float32), d['y'], d['g']
    xtr, ytr, xca, yca, xte, yte = x[g == 0], y[g == 0], x[g == 1], y[g == 1], x[g == 2], y[g == 2]
    ev = np.vstack([xca, xte])
    nca = len(xca)
    neg_cal = (yca == 0)

    # Fixed V (32) and T (128), nested E subsets of sizes 12, 24, 48, 96
    rng_p = np.random.default_rng(5000)
    rest = [m for m in range(NT) if m not in (0, FULL)]
    rng_p.shuffle(rest)
    Va = np.array(sorted(rest[:32]))
    Ta = np.array(sorted(rest[32:160]))
    pool_E = rest[160:]  # 94 remaining templates

    rows = []
    for nE in NES:
        Ea = np.array(sorted([0, FULL] + pool_E[:nE - 2]))
        eval_masks = np.array(sorted(set(Ea) | set(Va) | set(Ta)))
        for bb, use_nan in (('ET', False), ('LGBM', True)):
            rng = np.random.default_rng(7700 + nE)
            xs, bs = [], []
            for _ in range(4):
                mk = rng.choice(Ea, len(xtr))
                z = xtr.copy()
                for m in np.unique(mk):
                    rws = np.where(mk == m)[0]; mc = m_miss(m)
                    if len(mc): z[np.ix_(rws, mc)] = np.nan if use_nan else 0.0
                xs.append(z)
                if not use_nan: bs.append(np.array([mask_bits(m) for m in mk]))
            yz = np.concatenate([ytr] * 4)
            xz = np.vstack(xs) if use_nan else np.hstack([np.vstack(xs), np.vstack(bs)])
            if bb == 'ET':
                mod = ExtraTreesClassifier(64, min_samples_leaf=3, n_jobs=1, random_state=0).fit(xz, yz)
            else:
                mod = lgb.LGBMClassifier(n_estimators=100, num_leaves=31, learning_rate=0.1, n_jobs=1, verbose=-1, random_state=0).fit(xz, yz)
            S = np.zeros((NT, len(ev)), np.float32)
            for m in eval_masks:
                mc = m_miss(m); z = ev.copy()
                if len(mc): z[:, mc] = np.nan if use_nan else 0.0
                zi = z if use_nan else np.hstack([z, np.tile(mask_bits(m), (len(ev), 1))])
                S[m] = mod.predict_proba(zi)[:, 1]
            Sc, St = S[:, :nca], S[:, nca:]
            for a in (0.01, 0.001):
                q_all = thr_quantile(Sc[:, neg_cal], a)
                thrs = fit_mtc_atom_safe(q_all, Ea, Va, Ta, seed=nE)
                for tn in ('T0', 'MTC-GBR', 'MTC-Conf-15', 'T1-VM'):
                    met = eval_metrics(St[Ta], yte, thrs[tn], a)
                    rows.append(dict(
                        corpus=corpus, period=period, backbone=bb, nE=nE, alpha=a, thr=tn,
                        recall=float(met['recall'].mean()), fpr=float(met['fpr'].mean()),
                        max_fpr=float(met['fpr'].max()), over3x=float(met['over3x'].mean()),
                        ferr=float(met['ferr'].mean()), thr_cov=float((thrs[tn] >= q_all[Ta]).mean())
                    ))
    print(f'e2e_eff {period} {time.time() - t0:.1f}s', flush=True)
    return pd.DataFrame(rows)


def main():
    res = Parallel(n_jobs=int(os.environ.get('NJOBS', 16)))(delayed(unit)(p) for p in ALL_PERIODS)
    df = pd.concat(res, ignore_index=True)
    out = ROOT / 'results' / 'v3' / 'e3_e2e_sample_efficiency.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print('Wrote e3_e2e_sample_efficiency.csv:', len(df))


if __name__ == '__main__':
    main()
