"""Protocol v3 Module E6(b): Cross-Period Forward Temporal Transfer
Train & calibrate strictly on an earlier period t, evaluate zero-shot on future periods t+k
without retraining or recalibrating, separating schema-shift error from temporal concept drift.
Pairs: UNSW4 -> UNSW5, UNSW6, UNSW7 | ToN3 -> ToN4, ToN5 | CIC6 -> CIC7.
"""
import os
import time
import warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, GradientBoostingRegressor
from common import *
from evaluate_v2 import X_LIN, logit_clip, sigmoid, thr_quantile, eval_metrics, aps, conformal_q, route_members, greedy_select
from evaluate_v2_1 import fit_mtc_atom_safe, POPCOUNT

PAIRS = [
    ('UNSW4', ['UNSW5', 'UNSW6', 'UNSW7']),
    ('ToN3',  ['ToN4', 'ToN5']),
    ('CIC6',  ['CIC7']),
]


def run():
    t0 = time.time()
    rows = []
    for src, tgts in PAIRS:
        ds = np.load(ROOT / 'data' / 'periods' / f'{src}_raw.npz')
        xs, ys, gs = ds['x'].astype(np.float32), ds['y'], ds['g']
        xtr, ytr, xca, yca = xs[gs == 0], ys[gs == 0], xs[gs == 1], ys[gs == 2]
        # Wait: gs==1 is calibration!
        xca, yca = xs[gs == 1], ys[gs == 1]
        neg_cal, pos_cal = (yca == 0), (yca == 1)

        # Load targets (test splits of future periods)
        t_data = {}
        for tg in tgts:
            dt = np.load(ROOT / 'data' / 'periods' / f'{tg}_raw.npz')
            t_data[tg] = (dt['x'][dt['g'] == 2].astype(np.float32), dt['y'][dt['g'] == 2])

        for seed in (0, 1):
            for bb in ('ET', 'HGB', 'LGBM'):
                def mk(s):
                    if bb == 'ET': return ExtraTreesClassifier(64, min_samples_leaf=3, n_jobs=4, random_state=s)
                    if bb == 'HGB': return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=31, random_state=s)
                    return lgb.LGBMClassifier(n_estimators=100, num_leaves=31, learning_rate=0.1, n_jobs=4, verbose=-1, random_state=s)

                # Evaluate partition 0 (E=48, V=48, T=160)
                E, V, T = partition(0)
                Ea, Va, Ta = np.array(E), np.array(V), np.array(T)
                cand = np.array(sorted(set(E) | set(V)))

                # 1. Group-dropout model trained on src
                use_nan = (bb != 'ET')
                rng = np.random.default_rng(10 * seed)
                xsl, bsl = [], []
                for _ in range(4):
                    mkk = rng.choice(E, len(xtr))
                    z = xtr.copy()
                    for m in np.unique(mkk):
                        rws = np.where(mkk == m)[0]; mc = missing_cols(m)
                        if len(mc): z[np.ix_(rws, mc)] = np.nan if use_nan else 0.0
                    xsl.append(z)
                    if not use_nan: bsl.append(np.array([mask_bits(m) for m in mkk]))
                xz = np.vstack(xsl) if use_nan else np.hstack([np.vstack(xsl), np.vstack(bsl)])
                gd = mk(seed).fit(xz, np.concatenate([ytr] * 4))

                def score_gd(X):
                    S = np.zeros((NT, len(X)), np.float32)
                    for m in range(NT):
                        mc = missing_cols(m); z = X.copy()
                        if len(mc): z[:, mc] = np.nan if use_nan else 0.0
                        zi = z if use_nan else np.hstack([z, np.tile(mask_bits(m), (len(X), 1))])
                        S[m] = gd.predict_proba(zi)[:, 1]
                    return S

                Sc_gd = score_gd(xca)
                # 2. Candidate expert models for BSEL+ (train only on cand = 96 masks!)
                exp_mods = {}
                Sc_pool = np.zeros((NT, len(xca)), np.float32)
                for m in cand:
                    c = mask_cols(m)
                    mod = mk(seed).fit(xtr[:, c], ytr)
                    exp_mods[m] = mod
                    Sc_pool[m] = mod.predict_proba(xca[:, c])[:, 1]

                for tg in tgts:
                    xt, yt = t_data[tg]
                    St_gd = score_gd(xt)
                    for a in (0.01, 0.001):
                        q_gd = thr_quantile(Sc_gd[:, neg_cal], a)
                        thrs = fit_mtc_atom_safe(q_gd, Ea, Va, Ta, seed=seed)
                        for tn in ('T0', 'T_Emed', 'MTC-GBR', 'MTC-Conf-15', 'T1-VM'):
                            met = eval_metrics(St_gd[Ta], yt, thrs[tn], a)
                            rows.append(dict(src=src, tgt=tg, lag=int(tg[-1]) - int(src[-1]), backbone=bb,
                                             seed=seed, alpha=a, method=f'GD+{tn}',
                                             recall=float(met['recall'].mean()), fpr=float(met['fpr'].mean()),
                                             max_fpr=float(met['fpr'].max()), over3x=float(met['over3x'].mean()),
                                             ferr=float(met['ferr'].mean())))
                        # BSEL+ K=16 and CORE
                        q_p = np.zeros(NT); rec_c = np.zeros(NT); mar_c = np.zeros(NT); ap_c = np.zeros(NT)
                        for m in cand:
                            q_p[m] = np.quantile(Sc_pool[m, neg_cal], 1 - a, method='higher')
                            rec_c[m] = (Sc_pool[m, pos_cal] > q_p[m]).mean()
                            mar_c[m] = np.clip(Sc_pool[m, pos_cal] - q_p[m], -1, 1).mean()
                            ap_c[m] = aps(Sc_pool[m:m+1], yca)[0]
                        util = rec_c + 0.05 * mar_c + 0.02 * POPCOUNT + 0.01 * ap_c
                        sel = greedy_select(cand, Va, util, 16)
                        for nm, mem in (('CORE', [0]), ('BSEL+(K=8)', sel[:8]), ('BSEL+(K=16)', sel[:16])):
                            chosen = route_members(mem, util, Ta)
                            uniq_m = np.unique(chosen)
                            sc_map = {m: exp_mods[m].predict_proba(xt[:, mask_cols(m)])[:, 1] for m in uniq_m}
                            St_l = np.stack([sc_map[m] for m in chosen])
                            met = eval_metrics(St_l, yt, q_p[chosen], a)
                            rows.append(dict(src=src, tgt=tg, lag=int(tg[-1]) - int(src[-1]), backbone=bb,
                                             seed=seed, alpha=a, method=nm,
                                             recall=float(met['recall'].mean()), fpr=float(met['fpr'].mean()),
                                             max_fpr=float(met['fpr'].max()), over3x=float(met['over3x'].mean()),
                                             ferr=float(met['ferr'].mean())))
        print(f'cross_period {src} done ({time.time() - t0:.1f}s)', flush=True)
    out = ROOT / 'results' / 'v3'
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'cross_period_transfer.csv', index=False)
    print('Wrote cross_period_transfer.csv', len(df))


if __name__ == '__main__':
    run()
