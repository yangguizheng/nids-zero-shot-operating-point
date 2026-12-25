"""Protocol v2 evaluator: Dual-backbone (ET & HGB) comparison of
- Naive fills (F0-F3) under T0/T1/T2
- Group-dropout (GD_ET, GD_HGB) under T0, T_Emed, T_E90, MTC-Lin, MTC-Poly, MTC-GBR, MTC-Conf(delta), VM(B)
- Budgeted Subset-Expert Libraries (BSEL-alpha, BSEL-AP, LIB-top, LIB-rand, CORE, ORACLE) on BOTH ET and HGB
- Non-exchangeable simulated exporter profiles (H5)
Usage: python evaluate_v2.py <phase>   (env GDROP, NJOBS optional)
"""
import os
import sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from common import *

POOL = ROOT / 'results' / 'pool_v2' / TAG
OUT = ROOT / 'results' / 'v2' / TAG
ALPHAS = (0.01, 0.001)
KS = (1, 2, 4, 8, 16, 32)
NRAND = 10
DELTAS = (0.10, 0.15, 0.20)
VM_BUDGETS = (200, 1000)

# Mask feature matrices for MTC
_BITS = np.array([mask_bits(m) for m in range(NT)], dtype=np.float64)
_FRAC = _BITS.mean(axis=1, keepdims=True)
X_LIN = np.hstack([_BITS, _FRAC])
_PAIRS = [(_BITS[:, i] * _BITS[:, j])[:, None] for i in range(NG) for j in range(i + 1, NG)]
X_POLY = np.hstack([X_LIN] + _PAIRS) if _PAIRS else X_LIN


def logit_clip(p, eps=1e-6):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def thr_quantile(Sc_neg, a):
    return np.quantile(Sc_neg, 1.0 - a, axis=1, method='higher')


def eval_metrics(St, yt, thr, a):
    al = St > thr[:, None]
    nneg = int((yt == 0).sum())
    npos = int((yt == 1).sum())
    rec = al[:, yt == 1].mean(1)
    fpr = al[:, yt == 0].mean(1)
    ferr = np.abs(np.log2((fpr + 0.5 / nneg) / a))
    oob = ((fpr < a / 3.0) | (fpr > a * 3.0)).astype(float)
    over3x = (fpr > a * 3.0).astype(float)
    net1000 = (fpr * nneg + (1.0 - rec) * npos) / len(yt) * 1000.0
    return dict(recall=rec, fpr=fpr, ferr=ferr, oob=oob, over3x=over3x,
                net1000=net1000, alerts1000=al.mean(1) * 1000.0)


def rank_auc(St, yt):
    r = rankdata(St, axis=1)
    n1 = (yt == 1).sum()
    n0 = len(yt) - n1
    return (r[:, yt == 1].sum(1) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def aps(S, y):
    return np.array([average_precision_score(y, s) for s in S])


def summarize_vec(met, cov=None):
    d = {k: float(v.mean()) for k, v in met.items()}
    d['max_fpr'] = float(met['fpr'].max())
    d['p95_fpr'] = float(np.quantile(met['fpr'], 0.95))
    d['min_recall'] = float(met['recall'].min())
    d['thr_cov'] = float(cov.mean()) if cov is not None else np.nan
    return d


def conformal_q(resid, delta):
    n = len(resid)
    idx = min(n, int(np.ceil((1.0 - delta) * (n + 1)))) - 1
    return float(np.sort(resid)[max(0, idx)])


def fit_mtc_thresholds(q_all, Ea, Va, target_idx, seed):
    ql = logit_clip(q_all)
    EV = np.concatenate([Ea, Va])
    out = {}
    out['T0'] = np.full(len(target_idx), q_all[FULL])
    out['T_Emed'] = np.full(len(target_idx), np.median(q_all[Ea]))
    out['T_E90'] = np.full(len(target_idx), np.quantile(q_all[Ea], 0.90))
    out['T1-VM'] = q_all[target_idx]

    # Point predictors trained on E union V
    lin = Ridge(alpha=1.0).fit(X_LIN[EV], ql[EV])
    out['MTC-Lin'] = sigmoid(lin.predict(X_LIN[target_idx]))

    poly = Ridge(alpha=2.0).fit(X_POLY[EV], ql[EV])
    out['MTC-Poly'] = sigmoid(poly.predict(X_POLY[target_idx]))

    gbr_ev = GradientBoostingRegressor(
        max_depth=2, n_estimators=60, learning_rate=0.08, random_state=seed
    ).fit(X_LIN[EV], ql[EV])
    out['MTC-GBR'] = sigmoid(gbr_ev.predict(X_LIN[target_idx]))

    # Split-conformal predictors: fit strictly on E, calibrate residuals strictly on V
    gbr_e = GradientBoostingRegressor(
        max_depth=2, n_estimators=60, learning_rate=0.08, random_state=seed
    ).fit(X_LIN[Ea], ql[Ea])
    pred_V = gbr_e.predict(X_LIN[Va])
    resid_V = ql[Va] - pred_V
    pred_T = gbr_e.predict(X_LIN[target_idx])
    for d in DELTAS:
        q_hat = conformal_q(resid_V, d)
        out[f'MTC-Conf-{int(d * 100)}'] = sigmoid(pred_T + q_hat)
    return out


def route_members(members, util, targets):
    members = np.asarray(members, dtype=int)
    mu = util[members]
    sub = (members[None, :] & targets[:, None]) == members[None, :]
    assert (sub.sum(1) >= 1).all(), 'Unroutable template!'
    sc = np.where(sub, mu[None, :], -1e9)
    return members[sc.argmax(1)]


def greedy_select(cand, Va, util, Kmax):
    sel = [0]
    cur = np.full(len(Va), util[0], dtype=float)
    cand_set = [int(c) for c in cand if c != 0]
    while len(sel) < Kmax:
        best_c, best_gain = None, -1.0
        for c in cand_set:
            if c in sel:
                continue
            cov = (c & Va) == c
            if not cov.any():
                continue
            nxt = np.where(cov, np.maximum(cur, util[c]), cur)
            gain = float(nxt.mean() - cur.mean())
            if gain > best_gain:
                best_gain = gain
                best_c = c
        if best_c is None:
            # Fill remaining with highest-utility unselected candidates if all saturated
            rem = [c for c in cand_set if c not in sel]
            best_c = rem[int(np.argmax([util[c] for c in rem]))]
        sel.append(best_c)
        cov = (best_c & Va) == best_c
        cur = np.where(cov, np.maximum(cur, util[best_c]), cur)
    return sel


def unit(period, phase, seed):
    z = np.load(POOL / f'{period}_{phase}_s{seed}.npz')
    yc, yt, nca = z['y_cal'], z['y_test'], int(z['n_cal'])
    neg_cal = (yc == 0)
    pos_cal = (yc == 1)
    profiles = exporter_profiles()
    prof_names = list(profiles.keys())
    prof_masks = np.array([profiles[k] for k in prof_names], dtype=int)

    summary_rows = []
    h1_rows = []
    profile_rows = []
    audit_rows = []

    def split(M):
        return M[:, :nca], M[:, nca:]

    # ---- A. Naive full-field baselines (F0-F3): H1 & H3
    for meth in ('F0', 'F1', 'F2', 'F3'):
        Sc, St = split(z[meth])
        auc_all = rank_auc(St, yt)
        ap_all = aps(St, yt)
        for a in ALPHAS:
            q_all = thr_quantile(Sc[:, neg_cal], a)
            t0_val = q_all[FULL]
            cal_alert_rate = float((Sc[FULL] > t0_val).mean())
            t2_all = np.quantile(St, 1.0 - cal_alert_rate, axis=1, method='higher')
            for ps in (0, 1, 2):
                _, _, T = partition(ps)
                Ta = np.array(T)
                for tname, thr in (('T0', np.full(len(Ta), t0_val)), ('T1-VM', q_all[Ta]), ('T2', t2_all[Ta])):
                    met = eval_metrics(St[Ta], yt, thr, a)
                    rec = summarize_vec(met, cov=(thr >= q_all[Ta]).astype(float))
                    rec.update(period=period, seed=seed, ps=ps, backbone='ET' if meth != 'F3' else 'HGB',
                               family='Fill', method=meth, thr=tname, K=1, alpha=a,
                               ap=float(ap_all[Ta].mean()), auc=float(auc_all[Ta].mean()))
                    summary_rows.append(rec)
                # H1 exact check: templates with |dAUC| <= 0.02
                dauc = auc_all[Ta] - auc_all[FULL]
                keep = np.abs(dauc) <= 0.02
                m_t0 = eval_metrics(St[Ta], yt, np.full(len(Ta), t0_val), a)
                h1_rows.append(dict(period=period, seed=seed, ps=ps, method=meth, alpha=a,
                                    n_close_auc=int(keep.sum()),
                                    oob_given_close=float(m_t0['oob'][keep].mean()) if keep.any() else np.nan,
                                    over3x_given_close=float(m_t0['over3x'][keep].mean()) if keep.any() else np.nan,
                                    mean_dauc=float(dauc.mean()), mean_fpr_t0=float(m_t0['fpr'].mean()),
                                    max_fpr_t0=float(m_t0['fpr'].max())))

    # ---- B. Group-Dropout models (GD_ET, GD_HGB) + MTC / MTC-Conf / VM(B)
    for bb in ('ET', 'HGB'):
        for ps in (0, 1, 2):
            E, V, T = partition(ps)
            Ea, Va, Ta = np.array(E), np.array(V), np.array(T)
            Sc, St = split(z[f'GD_{bb}_p{ps}'])
            auc_all = rank_auc(St, yt)
            ap_all = aps(St, yt)
            for a in ALPHAS:
                q_all = thr_quantile(Sc[:, neg_cal], a)
                thrs_T = fit_mtc_thresholds(q_all, Ea, Va, Ta, seed=100 * seed + ps)
                # Online virtual masking with finite subsample B of benign calibration flows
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

                # H1 check on GD models too!
                dauc = auc_all[Ta] - auc_all[FULL]
                keep = np.abs(dauc) <= 0.02
                m_t0 = eval_metrics(St[Ta], yt, thrs_T['T0'], a)
                h1_rows.append(dict(period=period, seed=seed, ps=ps, method=f'GD_{bb}', alpha=a,
                                    n_close_auc=int(keep.sum()),
                                    oob_given_close=float(m_t0['oob'][keep].mean()) if keep.any() else np.nan,
                                    over3x_given_close=float(m_t0['over3x'][keep].mean()) if keep.any() else np.nan,
                                    mean_dauc=float(dauc.mean()), mean_fpr_t0=float(m_t0['fpr'].mean()),
                                    max_fpr_t0=float(m_t0['fpr'].max())))

                # H5: Non-exchangeable simulated exporter profiles
                thrs_P = fit_mtc_thresholds(q_all, Ea, Va, prof_masks, seed=100 * seed + ps)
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

    # ---- C. Budgeted Subset-Expert Libraries (BOTH ET and HGB backbones!)
    for bb in ('ET', 'HGB'):
        Sc, St = split(z[f'pool_{bb}'])
        ap_cal = aps(Sc, yc)
        ap_test = aps(St, yt)
        auc_test = rank_auc(St, yt)
        for a in ALPHAS:
            q_all = thr_quantile(Sc[:, neg_cal], a)
            # Calibration recall at target alpha for each template
            rec_cal = (Sc[:, pos_cal] > q_all[:, None]).mean(1) if pos_cal.any() else np.zeros(NT)
            util_alpha = rec_cal + 0.01 * ap_cal
            util_ap = ap_cal

            # Single-group shortcut audit (on ORACLE expert pool)
            if seed == 0:
                audit_masks = [('core', 0), ('full', FULL)] + \
                              [(f'+{g}', 1 << i) for i, g in enumerate(GNAMES)] + \
                              [(f'-{g}', FULL ^ (1 << i)) for i, g in enumerate(GNAMES)]
                am = np.array([m for _, m in audit_masks])
                m_aud = eval_metrics(St[am], yt, q_all[am], a)
                for i, (nm, mk) in enumerate(audit_masks):
                    audit_rows.append(dict(period=period, backbone=bb, alpha=a, name=nm, mask=int(mk),
                                           recall=float(m_aud['recall'][i]), fpr=float(m_aud['fpr'][i]),
                                           ap=float(ap_test[mk]), auc=float(auc_test[mk])))

            for ps in (0, 1, 2):
                E, V, T = partition(ps)
                Ea, Va, Ta = np.array(E), np.array(V), np.array(T)
                cand = np.array(sorted(set(E) | set(V)))

                # ORACLE & CORE (exact scalar threshold per member)
                for nm, chosen in (('ORACLE', Ta), ('CORE', np.zeros(len(Ta), dtype=int))):
                    met = eval_metrics(St[chosen], yt, q_all[chosen], a)
                    rec = summarize_vec(met, cov=np.ones(len(Ta)))
                    rec.update(period=period, seed=seed, ps=ps, backbone=bb,
                               family='Bound', method=f'{nm}_{bb}', thr='Exact', K=NT if nm == 'ORACLE' else 1,
                               alpha=a, ap=float(ap_test[chosen].mean()), auc=float(auc_test[chosen].mean()))
                    summary_rows.append(rec)

                # Greedy selection: BSEL-alpha vs BSEL-AP vs LIB-top vs LIB-rand
                sel_alpha = greedy_select(cand, Va, util_alpha, max(KS))
                sel_ap = greedy_select(cand, Va, util_ap, max(KS))
                top_alpha = [0] + [int(c) for c in cand[np.argsort(-util_alpha[cand], kind='stable')] if c != 0]

                for K in KS:
                    for lname, mem, util in (
                        ('BSEL-alpha', sel_alpha[:K], util_alpha),
                        ('BSEL-AP', sel_ap[:K], util_ap),
                        ('LIB-top', top_alpha[:K], util_alpha),
                    ):
                        chosen = route_members(mem, util, Ta)
                        met = eval_metrics(St[chosen], yt, q_all[chosen], a)
                        rec = summarize_vec(met, cov=np.ones(len(Ta)))
                        rec.update(period=period, seed=seed, ps=ps, backbone=bb,
                                   family='Library', method=f'{lname}_{bb}', thr='Exact', K=K, alpha=a,
                                   ap=float(ap_test[chosen].mean()), auc=float(auc_test[chosen].mean()))
                        summary_rows.append(rec)

                    # LIB-rand averaged across NRAND draws
                    rng = np.random.default_rng(100 * seed + ps + 7 * K)
                    others = np.array([c for c in cand if c != 0])
                    rand_recs = []
                    for _ in range(NRAND):
                        mem = [0] + [int(c) for c in rng.choice(others, min(K - 1, len(others)), replace=False)]
                        chosen = route_members(mem, util_alpha, Ta)
                        met = eval_metrics(St[chosen], yt, q_all[chosen], a)
                        r_d = summarize_vec(met, cov=np.ones(len(Ta)))
                        r_d['ap'] = float(ap_test[chosen].mean())
                        r_d['auc'] = float(auc_test[chosen].mean())
                        rand_recs.append(r_d)
                    r_mean = {k: float(np.mean([x[k] for x in rand_recs])) for k in rand_recs[0]}
                    r_mean.update(period=period, seed=seed, ps=ps, backbone=bb,
                                  family='Library', method=f'LIB-rand_{bb}', thr='Exact', K=K, alpha=a)
                    summary_rows.append(r_mean)

                # H5 profiles for BSEL-alpha (K=8, 16) and CORE / ORACLE
                for pname_m, mem in (('CORE', [0]), ('BSEL-alpha-8', sel_alpha[:8]),
                                     ('BSEL-alpha-16', sel_alpha[:16]), ('ORACLE', list(range(NT)))):
                    chosen = prof_masks if pname_m == 'ORACLE' else route_members(mem, util_alpha, prof_masks)
                    met = eval_metrics(St[chosen], yt, q_all[chosen], a)
                    for i, pname in enumerate(prof_names):
                        profile_rows.append(dict(
                            period=period, seed=seed, ps=ps, backbone=bb, method=f'{pname_m}_{bb}',
                            profile=pname, mask=int(prof_masks[i]), alpha=a,
                            recall=float(met['recall'][i]), fpr=float(met['fpr'][i]),
                            ferr=float(met['ferr'][i]), over3x=float(met['over3x'][i]),
                            thr_cov=1.0
                        ))

    return pd.DataFrame(summary_rows), pd.DataFrame(h1_rows), pd.DataFrame(profile_rows), pd.DataFrame(audit_rows)


if __name__ == '__main__':
    phase = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    units = []
    for p in sorted(POOL.glob(f'*_{phase}_s*.npz')):
        stem, s = p.stem.rsplit('_s', 1)
        period, ph = stem.rsplit('_', 1)
        units.append((period, ph, int(s)))
    print(f'evaluate_v2 [{TAG}] phase={phase} units={len(units)}', flush=True)
    res = Parallel(n_jobs=int(os.environ.get('NJOBS', 12)))(delayed(unit)(*u) for u in units)
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(OUT / f'summary_runs_{phase}.csv.gz', index=False)
    pd.concat([r[1] for r in res], ignore_index=True).to_csv(OUT / f'h1_runs_{phase}.csv.gz', index=False)
    pd.concat([r[2] for r in res], ignore_index=True).to_csv(OUT / f'profiles_{phase}.csv.gz', index=False)
    aud = [r[3] for r in res if len(r[3])]
    if aud:
        pd.concat(aud, ignore_index=True).to_csv(OUT / f'audit_{phase}.csv', index=False)
    print('done evaluate_v2', len(units))
