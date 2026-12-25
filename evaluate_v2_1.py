"""Protocol v2.1 diagnostic refinement (post-CIC diagnosis; preserved alongside pre-registered v2):
1. Atom-safe MTC / MTC-Conf: bypass logit roundtrip when exposed quantiles are constant (degenerate atom),
   and apply float32->float64 exact-atom guard (nextafter) on conformal thresholds to prevent 1-ULP undershoot.
2. Specificity- & Margin-Aware BSEL-alpha+ (BSEL+): breaks calibration saturation (cal_rec=1.0) using
   normalized positive-vs-threshold separation margin and subset specificity (|S|/G) in both greedy selection
   and routing, preserving exact zero-shot operating-point invariance (S* subset m).
Runs directly on existing pool_v2 score caches (zero model retraining).
"""
import os
import sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from common import *
from evaluate_v2 import (
    ALPHAS, KS, NRAND, DELTAS, VM_BUDGETS, X_LIN, X_POLY,
    logit_clip, sigmoid, thr_quantile, eval_metrics, rank_auc, aps,
    summarize_vec, conformal_q, route_members, greedy_select
)

POOL = ROOT / 'results' / 'pool_v2' / TAG
OUT = ROOT / 'results' / 'v2_1' / TAG
POPCOUNT = np.array([bin(m).count('1') for m in range(NT)], dtype=float) / max(1, NG)


def fit_mtc_atom_safe(q_all, Ea, Va, target_idx, seed):
    out = {}
    out['T0'] = np.full(len(target_idx), q_all[FULL], dtype=np.float64)
    out['T_Emed'] = np.full(len(target_idx), np.median(q_all[Ea]), dtype=np.float64)
    out['T_E90'] = np.full(len(target_idx), np.quantile(q_all[Ea], 0.90), dtype=np.float64)
    out['T1-VM'] = q_all[target_idx].astype(np.float64)

    # Atom-safe degeneracy guard: if all exposed quantiles in E (or E union V) are identical,
    # skip logit->regression->sigmoid roundtrip to prevent 1-ULP undershoot across discrete tree atoms.
    EV = np.concatenate([Ea, Va])
    if np.ptp(q_all[EV]) == 0.0:
        c = float(q_all[EV][0])
        for k in ('MTC-Lin', 'MTC-Poly', 'MTC-GBR'):
            out[k] = np.full(len(target_idx), c, dtype=np.float64)
    else:
        ql = logit_clip(q_all.astype(np.float64))
        lin = Ridge(alpha=1.0).fit(X_LIN[EV], ql[EV])
        out['MTC-Lin'] = sigmoid(lin.predict(X_LIN[target_idx]))
        poly = Ridge(alpha=2.0).fit(X_POLY[EV], ql[EV])
        out['MTC-Poly'] = sigmoid(poly.predict(X_POLY[target_idx]))
        gbr_ev = GradientBoostingRegressor(
            max_depth=2, n_estimators=60, learning_rate=0.08, random_state=seed
        ).fit(X_LIN[EV], ql[EV])
        out['MTC-GBR'] = sigmoid(gbr_ev.predict(X_LIN[target_idx]))

    # Conformal split (fit strictly on E, calibrate residuals strictly on V)
    if np.ptp(q_all[Ea]) == 0.0 and np.ptp(q_all[Va]) == 0.0 and q_all[Ea][0] == q_all[Va][0]:
        c = float(q_all[Ea][0])
        for d in DELTAS:
            out[f'MTC-Conf-{int(d * 100)}'] = np.full(len(target_idx), c, dtype=np.float64)
    else:
        ql = logit_clip(q_all.astype(np.float64))
        gbr_e = GradientBoostingRegressor(
            max_depth=2, n_estimators=60, learning_rate=0.08, random_state=seed
        ).fit(X_LIN[Ea], ql[Ea])
        pred_V = gbr_e.predict(X_LIN[Va])
        resid_V = ql[Va] - pred_V
        pred_T = gbr_e.predict(X_LIN[target_idx])
        for d in DELTAS:
            q_hat = conformal_q(resid_V, d)
            # 1-ULP upward guard in float32 score space ensures exact atom coverage when resid==0
            raw_t = sigmoid(pred_T + q_hat)
            out[f'MTC-Conf-{int(d * 100)}'] = np.nextafter(raw_t.astype(np.float32), np.float32(np.inf)).astype(np.float64)
    return out


def unit(period, phase, seed):
    z = np.load(POOL / f'{period}_{phase}_s{seed}.npz')
    yc, yt, nca = z['y_cal'], z['y_test'], int(z['n_cal'])
    neg_cal = (yc == 0)
    pos_cal = (yc == 1)
    profiles = exporter_profiles()
    prof_names = list(profiles.keys())
    prof_masks = np.array([profiles[k] for k in prof_names], dtype=int)

    summary_rows, profile_rows = [], []

    def split(M):
        return M[:, :nca], M[:, nca:]

    # ---- A. Atom-safe MTC / MTC-Conf on GD_ET & GD_HGB
    for bb in ('ET', 'HGB'):
        for ps in (0, 1, 2):
            E, V, T = partition(ps)
            Ea, Va, Ta = np.array(E), np.array(V), np.array(T)
            Sc, St = split(z[f'GD_{bb}_p{ps}'])
            auc_all = rank_auc(St, yt)
            ap_all = aps(St, yt)
            for a in ALPHAS:
                q_all = thr_quantile(Sc[:, neg_cal], a)
                thrs_T = fit_mtc_atom_safe(q_all, Ea, Va, Ta, seed=100 * seed + ps)
                neg_idx = np.where(neg_cal)[0]
                for B in VM_BUDGETS:
                    rng = np.random.default_rng(700 + 10 * seed + ps + B)
                    sub_neg = rng.choice(neg_idx, min(B, len(neg_idx)), replace=False)
                    thrs_T[f'VM-{B}'] = thr_quantile(Sc[Ta][:, sub_neg], a)

                for tname, thr in thrs_T.items():
                    met = eval_metrics(St[Ta], yt, thr, a)
                    cov = (thr >= q_all[Ta]).astype(float)
                    rec = summarize_vec(met, cov=cov)
                    rec.update(period=period, seed=seed, ps=ps, backbone=bb,
                               family='GD', method=f'GD_{bb}', thr=tname, K=1, alpha=a,
                               ap=float(ap_all[Ta].mean()), auc=float(auc_all[Ta].mean()))
                    summary_rows.append(rec)

                thrs_P = fit_mtc_atom_safe(q_all, Ea, Va, prof_masks, seed=100 * seed + ps)
                for tname in ('T0', 'T_Emed', 'MTC-GBR', 'MTC-Conf-15', 'T1-VM'):
                    thr = thrs_P[tname]
                    met = eval_metrics(St[prof_masks], yt, thr, a)
                    for i, pname in enumerate(prof_names):
                        profile_rows.append(dict(
                            period=period, seed=seed, ps=ps, backbone=bb, method=f'GD_{bb}+{tname}',
                            profile=pname, mask=int(prof_masks[i]), alpha=a,
                            recall=float(met['recall'][i]), fpr=float(met['fpr'][i]),
                            ferr=float(met['ferr'][i]), over3x=float(met['over3x'][i]),
                            thr_cov=float(thr[i] >= q_all[prof_masks[i]])
                        ))

    # ---- B. Specificity- & Margin-Aware BSEL-alpha+ (BSEL+) on BOTH ET and HGB
    for bb in ('ET', 'HGB'):
        Sc, St = split(z[f'pool_{bb}'])
        ap_cal = aps(Sc, yc)
        ap_test = aps(St, yt)
        auc_test = rank_auc(St, yt)
        for a in ALPHAS:
            q_all = thr_quantile(Sc[:, neg_cal], a)
            rec_cal = (Sc[:, pos_cal] > q_all[:, None]).mean(1) if pos_cal.any() else np.zeros(NT)
            # Calibration positive-vs-threshold separation margin (never saturates even when cal_rec == 1.0!)
            if pos_cal.any():
                margin_cal = np.clip(Sc[:, pos_cal] - q_all[:, None], -1.0, 1.0).mean(1)
            else:
                margin_cal = np.zeros(NT)
            util_alpha = rec_cal + 0.01 * ap_cal
            # Specificity- & Margin-Aware utility: prioritizes cal recall, breaks ties via margin + specificity
            util_plus = rec_cal + 0.05 * margin_cal + 0.02 * POPCOUNT + 0.01 * ap_cal

            for ps in (0, 1, 2):
                E, V, T = partition(ps)
                Ea, Va, Ta = np.array(E), np.array(V), np.array(T)
                cand = np.array(sorted(set(E) | set(V)))

                for nm, chosen in (('ORACLE', Ta), ('CORE', np.zeros(len(Ta), dtype=int))):
                    met = eval_metrics(St[chosen], yt, q_all[chosen], a)
                    rec = summarize_vec(met, cov=np.ones(len(Ta)))
                    rec.update(period=period, seed=seed, ps=ps, backbone=bb,
                               family='Bound', method=f'{nm}_{bb}', thr='Exact', K=NT if nm == 'ORACLE' else 1,
                               alpha=a, ap=float(ap_test[chosen].mean()), auc=float(auc_test[chosen].mean()))
                    summary_rows.append(rec)

                sel_alpha = greedy_select(cand, Va, util_alpha, max(KS))
                sel_plus = greedy_select(cand, Va, util_plus, max(KS))
                sel_ap = greedy_select(cand, Va, ap_cal, max(KS))

                for K in KS:
                    for lname, mem, util in (
                        ('BSEL-plus', sel_plus[:K], util_plus),
                        ('BSEL-alpha', sel_alpha[:K], util_alpha),
                        ('BSEL-AP', sel_ap[:K], ap_cal),
                    ):
                        chosen = route_members(mem, util, Ta)
                        met = eval_metrics(St[chosen], yt, q_all[chosen], a)
                        rec = summarize_vec(met, cov=np.ones(len(Ta)))
                        rec.update(period=period, seed=seed, ps=ps, backbone=bb,
                                   family='Library', method=f'{lname}_{bb}', thr='Exact', K=K, alpha=a,
                                   ap=float(ap_test[chosen].mean()), auc=float(auc_test[chosen].mean()))
                        summary_rows.append(rec)

                    rng = np.random.default_rng(100 * seed + ps + 7 * K)
                    others = np.array([c for c in cand if c != 0])
                    rand_recs = []
                    for _ in range(NRAND):
                        mem = [0] + [int(c) for c in rng.choice(others, min(K - 1, len(others)), replace=False)]
                        chosen = route_members(mem, util_plus, Ta)
                        met = eval_metrics(St[chosen], yt, q_all[chosen], a)
                        r_d = summarize_vec(met, cov=np.ones(len(Ta)))
                        r_d['ap'] = float(ap_test[chosen].mean())
                        r_d['auc'] = float(auc_test[chosen].mean())
                        rand_recs.append(r_d)
                    r_mean = {k: float(np.mean([x[k] for x in rand_recs])) for k in rand_recs[0]}
                    r_mean.update(period=period, seed=seed, ps=ps, backbone=bb,
                                  family='Library', method=f'LIB-rand_{bb}', thr='Exact', K=K, alpha=a)
                    summary_rows.append(r_mean)

                for pname_m, mem, util in (
                    ('CORE', [0], util_plus),
                    ('BSEL-plus-8', sel_plus[:8], util_plus),
                    ('BSEL-plus-16', sel_plus[:16], util_plus),
                    ('ORACLE', list(range(NT)), util_plus),
                ):
                    chosen = prof_masks if pname_m == 'ORACLE' else route_members(mem, util, prof_masks)
                    met = eval_metrics(St[chosen], yt, q_all[chosen], a)
                    for i, pname in enumerate(prof_names):
                        profile_rows.append(dict(
                            period=period, seed=seed, ps=ps, backbone=bb, method=f'{pname_m}_{bb}',
                            profile=pname, mask=int(prof_masks[i]), alpha=a,
                            recall=float(met['recall'][i]), fpr=float(met['fpr'][i]),
                            ferr=float(met['ferr'][i]), over3x=float(met['over3x'][i]),
                            thr_cov=1.0
                        ))

    return pd.DataFrame(summary_rows), pd.DataFrame(profile_rows)


if __name__ == '__main__':
    phase = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    units = []
    for p in sorted(POOL.glob(f'*_{phase}_s*.npz')):
        stem, s = p.stem.rsplit('_s', 1)
        period, ph = stem.rsplit('_', 1)
        units.append((period, ph, int(s)))
    print(f'evaluate_v2_1 [{TAG}] phase={phase} units={len(units)}', flush=True)
    res = Parallel(n_jobs=int(os.environ.get('NJOBS', 16)))(delayed(unit)(*u) for u in units)
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(OUT / f'summary_runs_{phase}.csv.gz', index=False)
    pd.concat([r[1] for r in res], ignore_index=True).to_csv(OUT / f'profiles_{phase}.csv.gz', index=False)
    print('done evaluate_v2_1', len(units))
