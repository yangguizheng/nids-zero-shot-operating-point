"""Protocol v3 Deep Evaluation Suite (Modules E1-E6):
4 Corpora (UNSW, ToN, CIC, HIKARI) x 4 Backbones (ET, HGB, LGBM, ResMLP) x 5 Partitions x 2 Seeds.
Writes tidy CSVs to results/v3/ plus statistical summary results/v3/summary_v3.md.
"""
import os
import time
import warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from common import *
from evaluate_v2 import (
    X_LIN, X_POLY, logit_clip, sigmoid, thr_quantile, eval_metrics, rank_auc, aps,
    conformal_q, route_members, greedy_select
)
from evaluate_v2_1 import fit_mtc_atom_safe, POPCOUNT

P2_DIR = ROOT / 'results' / 'pool_v2' / 'main'
P3_DIR = ROOT / 'results' / 'pool_v3'
OUT = ROOT / 'results' / 'v3'
ALL_PERIODS = ['UNSW4', 'UNSW5', 'UNSW6', 'UNSW7', 'ToN2', 'ToN3', 'ToN4', 'ToN5',
               'CIC0', 'CIC1', 'CIC6', 'CIC7', 'HIK0', 'HIK1', 'HIK2', 'HIK3']
PSEEDS = (0, 1, 2, 3, 4)
ALPHAS = (0.01, 0.001)
DELTAS_6 = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
MISS_CNT = np.array([NG - bin(m).count('1') for m in range(NT)], dtype=int)


def load_unit(period, seed):
    t = np.load(P3_DIR / f'{period}_trees_s{seed}.npz')
    m = np.load(P3_DIR / f'{period}_mlp_s{seed}.npz')
    d_raw = np.load(ROOT / 'data' / 'periods' / f'{period}_raw.npz')
    atk_te = d_raw['atk'][d_raw['g'] == 2]
    data = {
        'y_cal': t['y_cal'], 'y_test': t['y_test'], 'n_cal': int(t['n_cal']), 'atk_test': atk_te,
        'pool_LGBM': t['pool_LGBM'], 'F3_LGBM': t['F3_LGBM'],
        'F0_MLP': m['F0_MLP'], 'F1_MLP': m['F1_MLP'], 'CORE_MLP': m['CORE_MLP'],
    }
    for ps in PSEEDS:
        data[f'GD_LGBM_p{ps}'] = t[f'GD_LGBM_p{ps}']
        data[f'GD_MLP_p{ps}'] = m[f'GD_MLP_p{ps}']
    if period.startswith('HIK'):
        for k in ('pool_ET', 'pool_HGB', 'F0', 'F1', 'F2', 'F3'):
            data[k] = t[k]
        for ps in PSEEDS:
            data[f'GD_ET_p{ps}'] = t[f'GD_ET_p{ps}']
            data[f'GD_HGB_p{ps}'] = t[f'GD_HGB_p{ps}']
    else:
        v2 = np.load(P2_DIR / f'{period}_raw_s{seed}.npz')
        for k in ('pool_ET', 'pool_HGB', 'F0', 'F1', 'F2', 'F3'):
            data[k] = v2[k]
        for ps in (0, 1, 2):
            data[f'GD_ET_p{ps}'] = v2[f'GD_ET_p{ps}']
            data[f'GD_HGB_p{ps}'] = v2[f'GD_HGB_p{ps}']
        for ps in (3, 4):
            data[f'GD_ET_p{ps}'] = t[f'GD_ET_p{ps}']
            data[f'GD_HGB_p{ps}'] = t[f'GD_HGB_p{ps}']
    return data


def fit_6_regressors(q_all, Ea, Va, Ta, seed):
    """E2: 6 MTC regressors + direct Pinball Quantile-GBR (q=0.85) + 6-level Conformal curve."""
    EV = np.concatenate([Ea, Va])
    out = {}
    if np.ptp(q_all[EV]) == 0.0:
        c = float(q_all[EV][0])
        for k in ('MTC-Lin', 'MTC-Poly', 'MTC-RF', 'MTC-MLP', 'MTC-GBR', 'MTC-QGBR-85'):
            out[k] = np.full(len(Ta), c, dtype=np.float64)
        for d in DELTAS_6:
            out[f'MTC-Conf-{int(round(d * 100)):02d}'] = np.full(len(Ta), c, dtype=np.float64)
        return out

    ql = logit_clip(q_all.astype(np.float64))
    out['MTC-Lin'] = sigmoid(Ridge(alpha=1.0).fit(X_LIN[EV], ql[EV]).predict(X_LIN[Ta]))
    out['MTC-Poly'] = sigmoid(Ridge(alpha=2.0).fit(X_POLY[EV], ql[EV]).predict(X_POLY[Ta]))
    out['MTC-RF'] = sigmoid(RandomForestRegressor(n_estimators=60, max_depth=5, random_state=seed).fit(X_LIN[EV], ql[EV]).predict(X_LIN[Ta]))
    out['MTC-MLP'] = sigmoid(MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=300, random_state=seed).fit(X_LIN[EV], ql[EV]).predict(X_LIN[Ta]))
    out['MTC-GBR'] = sigmoid(GradientBoostingRegressor(max_depth=2, n_estimators=60, learning_rate=0.08, random_state=seed).fit(X_LIN[EV], ql[EV]).predict(X_LIN[Ta]))
    # Direct pinball quantile loss at q=0.85 (no split-conformal calibration!)
    out['MTC-QGBR-85'] = sigmoid(GradientBoostingRegressor(loss='quantile', alpha=0.85, max_depth=2, n_estimators=60, learning_rate=0.08, random_state=seed).fit(X_LIN[EV], ql[EV]).predict(X_LIN[Ta]))

    # Conformal 6-point delta curve
    if np.ptp(q_all[Ea]) == 0.0 and np.ptp(q_all[Va]) == 0.0 and q_all[Ea][0] == q_all[Va][0]:
        c = float(q_all[Ea][0])
        for d in DELTAS_6:
            out[f'MTC-Conf-{int(round(d * 100)):02d}'] = np.full(len(Ta), c, dtype=np.float64)
    else:
        gbr_e = GradientBoostingRegressor(max_depth=2, n_estimators=60, learning_rate=0.08, random_state=seed).fit(X_LIN[Ea], ql[Ea])
        resid_V = ql[Va] - gbr_e.predict(X_LIN[Va])
        pred_T = gbr_e.predict(X_LIN[Ta])
        for d in DELTAS_6:
            q_hat = conformal_q(resid_V, d)
            raw_t = sigmoid(pred_T + q_hat)
            out[f'MTC-Conf-{int(round(d * 100)):02d}'] = np.nextafter(raw_t.astype(np.float32), np.float32(np.inf)).astype(np.float64)
    return out


def eval_unit(period, seed):
    corpus = 'HIK' if period.startswith('HIK') else ('UNSW' if period.startswith('UNSW') else ('ToN' if period.startswith('ToN') else 'CIC'))
    data = load_unit(period, seed)
    yc, yt, nca, atk_te = data['y_cal'], data['y_test'], data['n_cal'], data['atk_test']
    neg_cal, pos_cal = (yc == 0), (yc == 1)

    e1_rows, e2_rows, e3_abl_rows, e3_sens_rows, e3_eff_rows = [], [], [], [], []
    e4_sev_rows, e4_atom_rows, e5_atk_rows, e6_mnar_rows = [], [], [], []

    def split(M):
        return M[:, :nca], M[:, nca:]

    # ---- E1 + E4 Atom Audit: Fills & 4-Backbone Group-Dropout
    # Fill baselines (F0-F3 + F3_LGBM + F0_MLP + F1_MLP) across 5 partitions
    fill_specs = [('F0', 'ET'), ('F1', 'ET'), ('F2', 'ET'), ('F3', 'HGB'),
                  ('F3_LGBM', 'LGBM'), ('F0_MLP', 'ResMLP'), ('F1_MLP', 'ResMLP')]
    for fm, bb in fill_specs:
        Sc, St = split(data[fm])
        auc_all = rank_auc(St, yt)
        for a in ALPHAS:
            q_all = thr_quantile(Sc[:, neg_cal], a)
            t0 = q_all[FULL]
            for ps in PSEEDS:
                _, _, T = partition(ps)
                Ta = np.array(T)
                dauc = auc_all[Ta] - auc_all[FULL]
                keep = np.abs(dauc) <= 0.02
                for tn, thr in (('T0', np.full(len(Ta), t0)), ('T1-VM', q_all[Ta])):
                    met = eval_metrics(St[Ta], yt, thr, a)
                    e1_rows.append(dict(
                        corpus=corpus, period=period, seed=seed, ps=ps, backbone=bb, family='Fill',
                        method=fm, thr=tn, K=1, alpha=a,
                        recall=float(met['recall'].mean()), fpr=float(met['fpr'].mean()),
                        max_fpr=float(met['fpr'].max()), over3x=float(met['over3x'].mean()),
                        oob=float(met['oob'].mean()), ferr=float(met['ferr'].mean()),
                        net1000=float(met['net1000'].mean()), thr_cov=float((thr >= q_all[Ta]).mean()),
                        oob_close=float(met['oob'][keep].mean()) if keep.any() else np.nan,
                        mean_dauc=float(dauc.mean())
                    ))

    # 4-Backbone Group-Dropout (ET, HGB, LGBM, ResMLP)
    for bb, key_pre in (('ET', 'GD_ET'), ('HGB', 'GD_HGB'), ('LGBM', 'GD_LGBM'), ('ResMLP', 'GD_MLP')):
        for ps in PSEEDS:
            E, V, T = partition(ps)
            Ea, Va, Ta = np.array(E), np.array(V), np.array(T)
            Sc, St = split(data[f'{key_pre}_p{ps}'])
            auc_all = rank_auc(St, yt)
            for a in ALPHAS:
                q_all = thr_quantile(Sc[:, neg_cal], a)

                # E4 Discrete-Atom Mass Audit (ps == 0, seed == 0)
                if ps == 0 and seed == 0:
                    atom_mass = (Sc[:, neg_cal] == q_all[:, None]).mean(1)
                    # Check 1-ULP downward flip rate on test benign flows!
                    t_minus = np.nextafter(q_all.astype(np.float32), np.float32(-np.inf))
                    fpr_exact = (St[:, yt == 0] > q_all[:, None]).mean(1)
                    fpr_minus = (St[:, yt == 0] > t_minus[:, None]).mean(1)
                    e4_atom_rows.append(dict(
                        corpus=corpus, period=period, backbone=bb, alpha=a,
                        n_unique_q=int(len(np.unique(q_all))),
                        degenerate_E=bool(np.ptp(q_all[Ea]) == 0.0),
                        mean_atom_mass=float(atom_mass.mean()),
                        max_atom_mass=float(atom_mass.max()),
                        mean_ulp_flip=float((fpr_minus - fpr_exact).mean()),
                        max_ulp_flip=float((fpr_minus - fpr_exact).max()),
                    ))

                thrs = fit_mtc_atom_safe(q_all, Ea, Va, Ta, seed=100 * seed + ps)
                # Finite-cache VM-1000
                neg_idx = np.where(neg_cal)[0]
                rng_vm = np.random.default_rng(700 + 10 * seed + ps)
                sub_neg = rng_vm.choice(neg_idx, min(1000, len(neg_idx)), replace=False)
                thrs['VM-1000'] = thr_quantile(Sc[Ta][:, sub_neg], a)

                dauc = auc_all[Ta] - auc_all[FULL]
                keep = np.abs(dauc) <= 0.02
                for tn in ('T0', 'T_Emed', 'T_E90', 'MTC-GBR', 'MTC-Conf-15', 'VM-1000', 'T1-VM'):
                    thr = thrs[tn]
                    met = eval_metrics(St[Ta], yt, thr, a)
                    e1_rows.append(dict(
                        corpus=corpus, period=period, seed=seed, ps=ps, backbone=bb, family='GD',
                        method=f'GD_{bb}', thr=tn, K=1, alpha=a,
                        recall=float(met['recall'].mean()), fpr=float(met['fpr'].mean()),
                        max_fpr=float(met['fpr'].max()), over3x=float(met['over3x'].mean()),
                        oob=float(met['oob'].mean()), ferr=float(met['ferr'].mean()),
                        net1000=float(met['net1000'].mean()), thr_cov=float((thr >= q_all[Ta]).mean()),
                        oob_close=float(met['oob'][keep].mean()) if keep.any() else np.nan,
                        mean_dauc=float(dauc.mean())
                    ))

                # E2: 6 Regressors + 6-point Conformal Curve (on ps in 0,1,2 to stay fast & crisp)
                if ps in (0, 1, 2):
                    r6 = fit_6_regressors(q_all, Ea, Va, Ta, seed=100 * seed + ps)
                    for tn, thr in r6.items():
                        met = eval_metrics(St[Ta], yt, thr, a)
                        e2_rows.append(dict(
                            corpus=corpus, period=period, seed=seed, ps=ps, backbone=bb, alpha=a,
                            thr=tn, recall=float(met['recall'].mean()), fpr=float(met['fpr'].mean()),
                            max_fpr=float(met['fpr'].max()), over3x=float(met['over3x'].mean()),
                            ferr=float(met['ferr'].mean()), thr_cov=float((thr >= q_all[Ta]).mean())
                        ))

                # E4: Missingness Severity Stratification k = 1..7 (on ps in 0,1,2)
                if ps in (0, 1, 2):
                    mk_T = MISS_CNT[Ta]
                    for tn in ('T0', 'T_Emed', 'MTC-GBR', 'MTC-Conf-15', 'T1-VM'):
                        met = eval_metrics(St[Ta], yt, thrs[tn], a)
                        for k_miss in range(1, NG):
                            idx_k = (mk_T == k_miss)
                            if not idx_k.any(): continue
                            e4_sev_rows.append(dict(
                                corpus=corpus, period=period, seed=seed, ps=ps, backbone=bb,
                                method=f'GD+{tn}', alpha=a, k_miss=k_miss,
                                recall=float(met['recall'][idx_k].mean()),
                                fpr=float(met['fpr'][idx_k].mean()),
                                over3x=float(met['over3x'][idx_k].mean()),
                                ferr=float(met['ferr'][idx_k].mean())
                            ))

                # E3(c): Exposed-template sample efficiency |E| in {12, 24, 48, 96} (ps==0, V=32, T=128)
                if ps == 0:
                    rng_e = np.random.default_rng(5000 + seed)
                    rest = [m for m in range(NT) if m not in (0, FULL)]
                    rng_e.shuffle(rest)
                    V_fix = np.array(rest[:32])
                    T_fix = np.array(rest[32:160])
                    pool_E = rest[160:]  # 94 remaining templates
                    for nE in (12, 24, 48, 96):
                        E_sub = np.array(sorted([0, FULL] + pool_E[:nE - 2]))
                        th_e = fit_mtc_atom_safe(q_all, E_sub, V_fix, T_fix, seed=seed + nE)
                        for tn in ('MTC-GBR', 'MTC-Conf-15'):
                            met = eval_metrics(St[T_fix], yt, th_e[tn], a)
                            e3_eff_rows.append(dict(
                                corpus=corpus, period=period, seed=seed, backbone=bb, alpha=a,
                                method=f'GD+{tn}', nE=nE, recall=float(met['recall'].mean()),
                                fpr=float(met['fpr'].mean()), over3x=float(met['over3x'].mean()),
                                ferr=float(met['ferr'].mean()), thr_cov=float((th_e[tn] >= q_all[T_fix]).mean())
                            ))

                # E5: Per-Attack-Family Recall (ps==0)
                if ps == 0:
                    for tn in ('T0', 'MTC-Conf-15', 'T1-VM'):
                        al = St[Ta] > thrs[tn][:, None]
                        for fam in np.unique(atk_te[yt == 1]):
                            fmask = (atk_te == fam)
                            n_f = int(fmask.sum())
                            if n_f < 10: continue
                            e5_atk_rows.append(dict(
                                corpus=corpus, period=period, seed=seed, backbone=bb, alpha=a,
                                method=f'GD+{tn}', attack=str(fam), n_flows=n_f,
                                recall=float(al[:, fmask].mean())
                            ))

                # E6(a): MNAR Stress Test (ps==0)
                # Normal flows drop {iat_fwd, iat_bwd, hist} (or HIK {iat, bulk}) with p=0.10;
                # Attack flows drop with p_atk in {0.30, 0.60, 0.90}; remaining flows observe FULL.
                if ps == 0:
                    drop_mask = FULL ^ ((1 << 4) | (1 << 6)) if period.startswith('HIK') else FULL ^ ((1 << 4) | (1 << 5) | (1 << 6))
                    th_mnar = fit_mtc_atom_safe(q_all, Ea, Va, np.array([FULL, drop_mask]), seed=seed)
                    rng_m = np.random.default_rng(9000 + seed)
                    u_rand = rng_m.random(len(yt))
                    for p_atk in (0.30, 0.60, 0.90):
                        is_drop = np.where(yt == 1, u_rand < p_atk, u_rand < 0.10)
                        for tn in ('T0', 'MTC-GBR', 'MTC-Conf-15', 'T1-VM'):
                            s_mix = np.where(is_drop, St[drop_mask], St[FULL])
                            t_mix = np.where(is_drop, th_mnar[tn][1], th_mnar[tn][0])
                            al_m = s_mix > t_mix
                            e6_mnar_rows.append(dict(
                                corpus=corpus, period=period, seed=seed, backbone=bb, alpha=a,
                                p_atk=p_atk, method=f'GD+{tn}',
                                recall=float(al_m[yt == 1].mean()), fpr=float(al_m[yt == 0].mean())
                            ))

    # Also add CORE_MLP to E1
    Sc_cm, St_cm = data['CORE_MLP'][:nca], data['CORE_MLP'][nca:]
    for a in ALPHAS:
        q0 = float(np.quantile(Sc_cm[neg_cal], 1 - a, method='higher'))
        met = eval_metrics(St_cm[None, :], yt, np.array([q0]), a)
        for ps in PSEEDS:
            e1_rows.append(dict(
                corpus=corpus, period=period, seed=seed, ps=ps, backbone='ResMLP', family='Bound',
                method='CORE_ResMLP', thr='Exact', K=1, alpha=a,
                recall=float(met['recall'][0]), fpr=float(met['fpr'][0]), max_fpr=float(met['fpr'][0]),
                over3x=float(met['over3x'][0]), oob=float(met['oob'][0]), ferr=float(met['ferr'][0]),
                net1000=float(met['net1000'][0]), thr_cov=1.0, oob_close=np.nan, mean_dauc=0.0
            ))

    # ---- E1 + E3 + E4 + E5 + E6: Budgeted Subset-Expert Libraries across 3 Tree Backbones (ET, HGB, LGBM)
    for bb in ('ET', 'HGB', 'LGBM'):
        Sc, St = split(data[f'pool_{bb}'])
        ap_cal = aps(Sc, yc)
        for a in ALPHAS:
            q_all = thr_quantile(Sc[:, neg_cal], a)
            rec_cal = (Sc[:, pos_cal] > q_all[:, None]).mean(1) if pos_cal.any() else np.zeros(NT)
            mar_cal = np.clip(Sc[:, pos_cal] - q_all[:, None], -1.0, 1.0).mean(1) if pos_cal.any() else np.zeros(NT)
            u_plus = rec_cal + 0.05 * mar_cal + 0.02 * POPCOUNT + 0.01 * ap_cal
            u_alpha = rec_cal + 0.01 * ap_cal

            for ps in PSEEDS:
                E, V, T = partition(ps)
                Ea, Va, Ta = np.array(E), np.array(V), np.array(T)
                cand = np.array(sorted(set(E) | set(V)))
                sel_plus = greedy_select(cand, Va, u_plus, 16)

                # Main E1 library rows (CORE, BSEL+ K=4,8,16, ORACLE, LIB-rand K=8,16)
                for nm, chosen, K_v in [
                    (f'CORE_{bb}', np.zeros(len(Ta), int), 1),
                    (f'BSEL-plus_{bb}', route_members(sel_plus[:4], u_plus, Ta), 4),
                    (f'BSEL-plus_{bb}', route_members(sel_plus[:8], u_plus, Ta), 8),
                    (f'BSEL-plus_{bb}', route_members(sel_plus[:16], u_plus, Ta), 16),
                    (f'ORACLE_{bb}', Ta, NT),
                ]:
                    met = eval_metrics(St[chosen], yt, q_all[chosen], a)
                    e1_rows.append(dict(
                        corpus=corpus, period=period, seed=seed, ps=ps, backbone=bb,
                        family='Bound' if nm.startswith(('CORE', 'ORACLE')) else 'Library',
                        method=nm, thr='Exact', K=K_v, alpha=a,
                        recall=float(met['recall'].mean()), fpr=float(met['fpr'].mean()),
                        max_fpr=float(met['fpr'].max()), over3x=float(met['over3x'].mean()),
                        oob=float(met['oob'].mean()), ferr=float(met['ferr'].mean()),
                        net1000=float(met['net1000'].mean()), thr_cov=1.0, oob_close=np.nan, mean_dauc=np.nan
                    ))

                # LIB-rand K=8, 16
                others = np.array([c for c in cand if c != 0])
                for K_v in (8, 16):
                    rng_r = np.random.default_rng(100 * seed + ps + 7 * K_v)
                    rr = []
                    for _ in range(10):
                        mem = [0] + [int(c) for c in rng_r.choice(others, min(K_v - 1, len(others)), replace=False)]
                        ch = route_members(mem, u_plus, Ta)
                        rr.append(eval_metrics(St[ch], yt, q_all[ch], a))
                    e1_rows.append(dict(
                        corpus=corpus, period=period, seed=seed, ps=ps, backbone=bb, family='Library',
                        method=f'LIB-rand_{bb}', thr='Exact', K=K_v, alpha=a,
                        recall=float(np.mean([x['recall'].mean() for x in rr])),
                        fpr=float(np.mean([x['fpr'].mean() for x in rr])),
                        max_fpr=float(np.mean([x['fpr'].max() for x in rr])),
                        over3x=float(np.mean([x['over3x'].mean() for x in rr])),
                        oob=float(np.mean([x['oob'].mean() for x in rr])),
                        ferr=float(np.mean([x['ferr'].mean() for x in rr])),
                        net1000=float(np.mean([x['net1000'].mean() for x in rr])),
                        thr_cov=1.0, oob_close=np.nan, mean_dauc=np.nan
                    ))

                # E3(a): 8-Variant BSEL+ Component Ablation (ps in 0,1,2)
                if ps in (0, 1, 2):
                    abl_utils = {
                        'BSEL-AP': ap_cal,
                        'BSEL-RecOnly': rec_cal,
                        'BSEL-Rec+AP': u_alpha,
                        'BSEL-Rec+Margin': rec_cal + 0.05 * mar_cal,
                        'BSEL-Rec+Spec': rec_cal + 0.02 * POPCOUNT,
                        'BSEL-SpecOnly': POPCOUNT + 1e-4 * ap_cal,
                        'BSEL-plus': u_plus,
                    }
                    for aname, ut in abl_utils.items():
                        sel_a = greedy_select(cand, Va, ut, 16)
                        for K_v in (8, 16):
                            ch = route_members(sel_a[:K_v], ut, Ta)
                            met = eval_metrics(St[ch], yt, q_all[ch], a)
                            e3_abl_rows.append(dict(
                                corpus=corpus, period=period, seed=seed, ps=ps, backbone=bb, alpha=a,
                                variant=aname, K=K_v, recall=float(met['recall'].mean()),
                                fpr=float(met['fpr'].mean()), over3x=float(met['over3x'].mean()),
                                ferr=float(met['ferr'].mean())
                            ))

                # E3(b): 5x5 Hyperparameter Sensitivity Grid (ps==0, alpha=0.001, K=16)
                if ps == 0 and a == 0.001:
                    for gm in (0.0, 0.02, 0.05, 0.10, 0.20):
                        for gs in (0.0, 0.01, 0.02, 0.05, 0.10):
                            ut = rec_cal + gm * mar_cal + gs * POPCOUNT + 0.01 * ap_cal
                            sel_g = greedy_select(cand, Va, ut, 16)
                            ch = route_members(sel_g[:16], ut, Ta)
                            met = eval_metrics(St[ch], yt, q_all[ch], a)
                            e3_sens_rows.append(dict(
                                corpus=corpus, period=period, seed=seed, backbone=bb,
                                g_margin=gm, g_spec=gs, recall=float(met['recall'].mean()),
                                fpr=float(met['fpr'].mean())
                            ))

                # E4: Missingness Severity Stratification for BSEL+(16), CORE, ORACLE (ps in 0,1,2)
                if ps in (0, 1, 2):
                    mk_T = MISS_CNT[Ta]
                    for nm, ch in (('CORE', np.zeros(len(Ta), int)),
                                   ('BSEL+(K=16)', route_members(sel_plus[:16], u_plus, Ta)),
                                   ('ORACLE', Ta)):
                        met = eval_metrics(St[ch], yt, q_all[ch], a)
                        for k_miss in range(1, NG):
                            idx_k = (mk_T == k_miss)
                            if not idx_k.any(): continue
                            e4_sev_rows.append(dict(
                                corpus=corpus, period=period, seed=seed, ps=ps, backbone=bb,
                                method=nm, alpha=a, k_miss=k_miss,
                                recall=float(met['recall'][idx_k].mean()),
                                fpr=float(met['fpr'][idx_k].mean()),
                                over3x=float(met['over3x'][idx_k].mean()),
                                ferr=float(met['ferr'][idx_k].mean())
                            ))

                # E3(c): BSEL+ sample efficiency |E| in {12, 24, 48, 96} (ps==0)
                if ps == 0:
                    rng_e = np.random.default_rng(5000 + seed)
                    rest = [m for m in range(NT) if m not in (0, FULL)]
                    rng_e.shuffle(rest)
                    V_fix = np.array(rest[:32])
                    T_fix = np.array(rest[32:160])
                    pool_E = rest[160:]
                    for nE in (12, 24, 48, 96):
                        E_sub = sorted([0, FULL] + pool_E[:nE - 2])
                        cand_e = np.array(sorted(set(E_sub) | set(V_fix)))
                        sel_e = greedy_select(cand_e, V_fix, u_plus, 16)
                        ch = route_members(sel_e[:16], u_plus, T_fix)
                        met = eval_metrics(St[ch], yt, q_all[ch], a)
                        e3_eff_rows.append(dict(
                            corpus=corpus, period=period, seed=seed, backbone=bb, alpha=a,
                            method='BSEL+(K=16)', nE=nE, recall=float(met['recall'].mean()),
                            fpr=float(met['fpr'].mean()), over3x=float(met['over3x'].mean()),
                            ferr=float(met['ferr'].mean()), thr_cov=1.0
                        ))

                # E5: Per-Attack-Family Recall for CORE, BSEL+(16), ORACLE (ps==0)
                if ps == 0:
                    for nm, ch in (('CORE', np.zeros(len(Ta), int)),
                                   ('BSEL+(K=16)', route_members(sel_plus[:16], u_plus, Ta)),
                                   ('ORACLE', Ta)):
                        al = St[ch] > q_all[ch][:, None]
                        for fam in np.unique(atk_te[yt == 1]):
                            fmask = (atk_te == fam)
                            n_f = int(fmask.sum())
                            if n_f < 10: continue
                            e5_atk_rows.append(dict(
                                corpus=corpus, period=period, seed=seed, backbone=bb, alpha=a,
                                method=nm, attack=str(fam), n_flows=n_f,
                                recall=float(al[:, fmask].mean())
                            ))

                # E6(a): MNAR Stress Test for BSEL+(16) & CORE (ps==0)
                if ps == 0:
                    drop_mask = FULL ^ ((1 << 4) | (1 << 6)) if period.startswith('HIK') else FULL ^ ((1 << 4) | (1 << 5) | (1 << 6))
                    ch_mn = route_members(sel_plus[:16], u_plus, np.array([FULL, drop_mask]))
                    rng_m = np.random.default_rng(9000 + seed)
                    u_rand = rng_m.random(len(yt))
                    for p_atk in (0.30, 0.60, 0.90):
                        is_drop = np.where(yt == 1, u_rand < p_atk, u_rand < 0.10)
                        for nm, m_pair in (('CORE', (0, 0)), ('BSEL+(K=16)', (ch_mn[0], ch_mn[1]))):
                            s_mix = np.where(is_drop, St[m_pair[1]], St[m_pair[0]])
                            t_mix = np.where(is_drop, q_all[m_pair[1]], q_all[m_pair[0]])
                            al_m = s_mix > t_mix
                            e6_mnar_rows.append(dict(
                                corpus=corpus, period=period, seed=seed, backbone=bb, alpha=a,
                                p_atk=p_atk, method=nm,
                                recall=float(al_m[yt == 1].mean()), fpr=float(al_m[yt == 0].mean())
                            ))

    return (pd.DataFrame(e1_rows), pd.DataFrame(e2_rows), pd.DataFrame(e3_abl_rows),
            pd.DataFrame(e3_sens_rows), pd.DataFrame(e3_eff_rows), pd.DataFrame(e4_sev_rows),
            pd.DataFrame(e4_atom_rows), pd.DataFrame(e5_atk_rows), pd.DataFrame(e6_mnar_rows))


def paired_bootstrap_wilcoxon(a_vec, b_vec, n_boot=10000, seed=42):
    """Period-level paired statistics on diff = a - b (N = len(a_vec) periods)."""
    d = np.asarray(a_vec, float) - np.asarray(b_vec, float)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    nz = d[np.abs(d) > 1e-12]
    pval = float(wilcoxon(nz).pvalue) if len(nz) >= 3 else np.nan
    return float(d.mean()), float(lo), float(hi), pval


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    units = [(p, s) for p in ALL_PERIODS for s in (0, 1)]
    print(f'evaluate_v3_deep units={len(units)}', flush=True)
    res = Parallel(n_jobs=int(os.environ.get('NJOBS', 16)))(delayed(eval_unit)(*u) for u in units)

    names = ['e1_main_4bb', 'e2_mtc_regressors', 'e3_bsel_ablation', 'e3_bsel_sensitivity',
             'e3_sample_efficiency', 'e4_severity_strat', 'e4_atom_audit', 'e5_per_attack', 'e6_mnar_stress']
    dfs = {}
    for i, nm in enumerate(names):
        parts = [r[i] for r in res if len(r[i])]
        dfs[nm] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        ext = '.csv' if nm in ('e4_atom_audit', 'e5_per_attack', 'e6_mnar_stress', 'e3_bsel_sensitivity') else '.csv.gz'
        dfs[nm].to_csv(OUT / f'{nm}{ext}', index=False)
        print(f'  saved {nm}{ext}: {len(dfs[nm])} rows', flush=True)

    # ---- Compute Period-Level Bootstrap 95% CI & Wilcoxon Tests (N=16 periods)
    e1 = dfs['e1_main_4bb']
    per = e1.groupby(['corpus', 'period', 'backbone', 'family', 'method', 'thr', 'K', 'alpha'], dropna=False)[
        ['recall', 'fpr', 'max_fpr', 'over3x', 'oob', 'ferr', 'net1000', 'thr_cov', 'oob_close', 'mean_dauc']
    ].mean().reset_index()
    per.to_csv(OUT / 'e1_period_table.csv', index=False)

    stat_rows = []
    for a in ALPHAS:
        for bb in ('ET', 'HGB', 'LGBM', 'ResMLP'):
            sub = per[(per.method == f'GD_{bb}') & (per.alpha == a)].pivot(index='period', columns='thr', values=['ferr', 'over3x', 'recall'])
            for metric, better_dir, m1, m2 in [
                ('ferr', 'lower', 'T0', 'MTC-GBR'),
                ('ferr', 'lower', 'T_Emed', 'MTC-GBR'),
                ('over3x', 'lower', 'T0', 'MTC-Conf-15'),
                ('over3x', 'lower', 'MTC-GBR', 'MTC-Conf-15'),
            ]:
                # diff > 0 means m2 is better (lower ferr / lower over3x)
                mean_d, lo, hi, pval = paired_bootstrap_wilcoxon(sub[metric][m1], sub[metric][m2])
                eps = 0.05 if metric == 'ferr' else 0.005
                diff = sub[metric][m1] - sub[metric][m2]
                stat_rows.append(dict(
                    alpha=a, backbone=bb, comparison=f'{m2} vs {m1} ({metric} reduction)',
                    n_periods=len(diff), mean_diff=mean_d, ci95_lo=lo, ci95_hi=hi,
                    wilcoxon_p=pval, wins=int((diff > eps).sum()), ties=int((diff.abs() <= eps).sum()),
                    losses=int((diff < -eps).sum())
                ))
        for bb in ('ET', 'HGB', 'LGBM'):
            def gv(m, t, K, col='recall'):
                return per[(per.method == m) & (per.thr == t) & (per.K == K) & (per.alpha == a)].set_index('period')[col]
            for cmp_name, s1, s2 in [
                ('BSEL+(16) vs CORE (recall)', gv(f'BSEL-plus_{bb}', 'Exact', 16), gv(f'CORE_{bb}', 'Exact', 1)),
                ('BSEL+(16) vs LIB-rand(16) (recall)', gv(f'BSEL-plus_{bb}', 'Exact', 16), gv(f'LIB-rand_{bb}', 'Exact', 16)),
                ('BSEL+(16) vs GD+T1-VM (recall)', gv(f'BSEL-plus_{bb}', 'Exact', 16), gv(f'GD_{bb}', 'T1-VM', 1)),
            ]:
                mean_d, lo, hi, pval = paired_bootstrap_wilcoxon(s1, s2)
                diff = s1 - s2
                stat_rows.append(dict(
                    alpha=a, backbone=bb, comparison=cmp_name,
                    n_periods=len(diff), mean_diff=mean_d, ci95_lo=lo, ci95_hi=hi,
                    wilcoxon_p=pval, wins=int((diff > 0.005).sum()), ties=int((diff.abs() <= 0.005).sum()),
                    losses=int((diff < -0.005).sum())
                ))
    st_df = pd.DataFrame(stat_rows)
    # Apply Holm-Bonferroni step-down multiple-testing correction within each (alpha) family
    def holm_adjust(pvals):
        p = np.asarray(pvals, dtype=float)
        m = len(p)
        order = np.argsort(p)
        adj = np.empty(m, dtype=float)
        prev = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, (m - rank) * p[idx])
            val = max(prev, val)
            adj[idx] = val
            prev = val
        return adj
    st_df['p_holm'] = np.nan
    for a in ALPHAS:
        mask = (st_df.alpha == a) & st_df.wilcoxon_p.notna()
        st_df.loc[mask, 'p_holm'] = holm_adjust(st_df.loc[mask, 'wilcoxon_p'].to_numpy())
    st_df.to_csv(OUT / 'e1_stats_ci.csv', index=False)

    # ---- Per-period conformal coverage distribution (mean, std, min, max) & calibration tail-order audit
    cov_rows = []
    for a in ALPHAS:
        for bb in ('ET', 'HGB', 'LGBM', 'ResMLP'):
            s = per[(per.method == f'GD_{bb}') & (per.alpha == a) & (per.thr == 'MTC-Conf-15')]
            cov_rows.append(dict(
                alpha=a, backbone=bb, n_periods=len(s),
                cov_mean=float(s.thr_cov.mean()), cov_std=float(s.thr_cov.std(ddof=1)),
                cov_min=float(s.thr_cov.min()), cov_max=float(s.thr_cov.max()),
                cov_median=float(s.thr_cov.median()),
                min_period=str(s.loc[s.thr_cov.idxmin(), 'period']),
                max_period=str(s.loc[s.thr_cov.idxmax(), 'period']),
            ))
    pd.DataFrame(cov_rows).to_csv(OUT / 'e1_coverage_spread.csv', index=False)
    print(f'evaluate_v3_deep finished in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
