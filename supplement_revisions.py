"""Three targeted supplementary robustness audits:
3A. Novel-Vector Test Subset Evaluation (NetFlow-v3 UNSW/ToN/CIC): evaluates all key methods strictly on
    test flows whose 47-dim feature vector NEVER appeared in the training or calibration splits (without altering real base rates).
3B. Benign Feature-Dependent MNAR Stress Test (all 16 periods): high-packet benign flows drop {iat,hist} at
    p_high in {0.3, 0.6, 0.8} vs p_low = 0.10, directly testing the boundary of Proposition 2 (X perp M | Y=0).
3C. Large Calibration Set Sensitivity at alpha=0.1%: compares standard 5,000-flow calibration (~4.5k benign, ~5 tail
    samples) vs 20,000-flow contiguous calibration (~18k benign, ~18 tail samples) on UNSW and CIC.
"""
import os
import warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier
from common import *
from evaluate_v2 import thr_quantile, eval_metrics, aps, route_members, greedy_select
from evaluate_v2_1 import fit_mtc_atom_safe, POPCOUNT
from evaluate_v3_deep import load_unit, ALL_PERIODS

OUT = ROOT / 'results' / 'v3'


def audit_3a_novel_vector():
    """Evaluate strictly on test flows whose exact 47-dim vector never appeared in train or calibration."""
    rows = []
    nf_periods = [p for p in ALL_PERIODS if not p.startswith('HIK')]
    for period in nf_periods:
        corpus = 'UNSW' if period.startswith('UNSW') else ('ToN' if period.startswith('ToN') else 'CIC')
        d = np.load(ROOT / 'data' / 'periods' / f'{period}_raw.npz')
        x, y, g = d['x'].astype(np.float32), d['y'], d['g']
        seen_set = {r.tobytes() for r in x[g != 2]}
        xte = x[g == 2]
        yte = y[g == 2]
        novel = np.array([r.tobytes() not in seen_set for r in xte], dtype=bool)
        n_nov_pos = int((yte[novel] == 1).sum())
        n_nov_neg = int((yte[novel] == 0).sum())
        overlap_rate = float(1.0 - novel.mean())

        for seed in (0, 1):
            data = load_unit(period, seed)
            yc, nca = data['y_cal'], data['n_cal']
            neg_cal, pos_cal = (yc == 0), (yc == 1)
            E, V, T = partition(0)
            Ea, Va, Ta = np.array(E), np.array(V), np.array(T)
            cand = np.array(sorted(set(E) | set(V)))

            for a in (0.01, 0.001):
                for bb, kpre in (('ET', 'GD_ET'), ('HGB', 'GD_HGB'), ('LGBM', 'GD_LGBM'), ('ResMLP', 'GD_MLP')):
                    M = data[f'{kpre}_p0']
                    Sc, St = M[:, :nca], M[:, nca:]
                    q_all = thr_quantile(Sc[:, neg_cal], a)
                    thrs = fit_mtc_atom_safe(q_all, Ea, Va, Ta, seed=seed)
                    for tn in ('T0', 'MTC-GBR', 'MTC-Conf-15', 'T1-VM'):
                        # Evaluate on novel subset only
                        al = St[Ta][:, novel] > thrs[tn][:, None]
                        yn = yte[novel]
                        fpr_n = al[:, yn == 0].mean(1) if n_nov_neg > 0 else np.full(len(Ta), np.nan)
                        rec_n = al[:, yn == 1].mean(1) if n_nov_pos > 0 else np.full(len(Ta), np.nan)
                        rows.append(dict(
                            corpus=corpus, period=period, seed=seed, backbone=bb, alpha=a,
                            method=f'GD+{tn}', overlap_rate=overlap_rate,
                            n_novel=int(novel.sum()), n_nov_pos=n_nov_pos, n_nov_neg=n_nov_neg,
                            recall_novel=float(np.nanmean(rec_n)), fpr_novel=float(np.nanmean(fpr_n)),
                            over3x_novel=float(np.nanmean(fpr_n > 3 * a))
                        ))
                for bb in ('ET', 'HGB', 'LGBM'):
                    M = data[f'pool_{bb}']
                    Sc, St = M[:, :nca], M[:, nca:]
                    q_all = thr_quantile(Sc[:, neg_cal], a)
                    rec_c = (Sc[:, pos_cal] > q_all[:, None]).mean(1) if pos_cal.any() else np.zeros(NT)
                    mar_c = np.clip(Sc[:, pos_cal] - q_all[:, None], -1, 1).mean(1) if pos_cal.any() else np.zeros(NT)
                    ap_c = aps(Sc, yc)
                    u_p = rec_c + 0.05 * mar_c + 0.02 * POPCOUNT + 0.01 * ap_c
                    sel = greedy_select(cand, Va, u_p, 16)
                    for nm, ch in (('CORE', np.zeros(len(Ta), int)),
                                   ('BSEL+(K=16)', route_members(sel[:16], u_p, Ta)),
                                   ('ORACLE', Ta)):
                        al = St[ch][:, novel] > q_all[ch][:, None]
                        yn = yte[novel]
                        fpr_n = al[:, yn == 0].mean(1) if n_nov_neg > 0 else np.full(len(Ta), np.nan)
                        rec_n = al[:, yn == 1].mean(1) if n_nov_pos > 0 else np.full(len(Ta), np.nan)
                        rows.append(dict(
                            corpus=corpus, period=period, seed=seed, backbone=bb, alpha=a,
                            method=nm, overlap_rate=overlap_rate,
                            n_novel=int(novel.sum()), n_nov_pos=n_nov_pos, n_nov_neg=n_nov_neg,
                            recall_novel=float(np.nanmean(rec_n)), fpr_novel=float(np.nanmean(fpr_n)),
                            over3x_novel=float(np.nanmean(fpr_n > 3 * a))
                        ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'audit_3a_novel_vector.csv', index=False)
    print('Wrote audit_3a_novel_vector.csv:', len(df))


def audit_3b_benign_mnar():
    """Benign Feature-Dependent MNAR: high-volume benign flows (IN_PKTS / fwd_pkts_tot > benign median)
    drop {iat, hist} at p_high in {0.3, 0.6, 0.8} while low-volume benign flows drop at 0.10.
    Directly tests failure boundary of Proposition 2 (X perp M | Y=0).
    """
    rows = []
    for period in ALL_PERIODS:
        corpus = 'HIK' if period.startswith('HIK') else ('UNSW' if period.startswith('UNSW') else ('ToN' if period.startswith('ToN') else 'CIC'))
        d = np.load(ROOT / 'data' / 'periods' / f'{period}_raw.npz')
        x, y, g = d['x'].astype(np.float32), d['y'], d['g']
        # Column index of packet count: IN_PKTS (idx 3) for NF-v3, fwd_pkts_tot (idx 1) for HIK
        pkt_col = 1 if period.startswith('HIK') else 3
        xtr_pkt = x[g == 0, pkt_col]
        ytr = y[g == 0]
        med_pkt = float(np.median(xtr_pkt[ytr == 0]))
        xte_pkt = x[g == 2, pkt_col]
        yte = y[g == 2]
        is_high_pkt = (xte_pkt > med_pkt)
        drop_mask = FULL ^ ((1 << 4) | (1 << 6)) if period.startswith('HIK') else FULL ^ ((1 << 4) | (1 << 5) | (1 << 6))

        for seed in (0, 1):
            data = load_unit(period, seed)
            yc, nca = data['y_cal'], data['n_cal']
            neg_cal, pos_cal = (yc == 0), (yc == 1)
            E, V, T = partition(0)
            Ea, Va = np.array(E), np.array(V)
            cand = np.array(sorted(set(E) | set(V)))
            rng = np.random.default_rng(8800 + seed)
            u_rand = rng.random(len(yte))

            for a in (0.01, 0.001):
                for bb, kpre in (('ET', 'GD_ET'), ('HGB', 'GD_HGB'), ('LGBM', 'GD_LGBM'), ('ResMLP', 'GD_MLP')):
                    M = data[f'{kpre}_p0']
                    Sc, St = M[:, :nca], M[:, nca:]
                    q_all = thr_quantile(Sc[:, neg_cal], a)
                    th_m = fit_mtc_atom_safe(q_all, Ea, Va, np.array([FULL, drop_mask]), seed=seed)
                    for p_high in (0.30, 0.60, 0.80):
                        # Benign high-pkt drop at p_high, benign low-pkt drop at 0.10; attacks drop at 0.30
                        p_drop = np.where(yte == 0, np.where(is_high_pkt, p_high, 0.10), 0.30)
                        is_drop = u_rand < p_drop
                        for tn in ('T0', 'MTC-GBR', 'MTC-Conf-15', 'T1-VM'):
                            s_mix = np.where(is_drop, St[drop_mask], St[FULL])
                            t_mix = np.where(is_drop, th_m[tn][1], th_m[tn][0])
                            al = s_mix > t_mix
                            rows.append(dict(corpus=corpus, period=period, seed=seed, backbone=bb, alpha=a,
                                             p_high_ben=p_high, method=f'GD+{tn}',
                                             recall=float(al[yte == 1].mean()), fpr=float(al[yte == 0].mean())))
                for bb in ('ET', 'HGB', 'LGBM'):
                    M = data[f'pool_{bb}']
                    Sc, St = M[:, :nca], M[:, nca:]
                    q_all = thr_quantile(Sc[:, neg_cal], a)
                    rec_c = (Sc[:, pos_cal] > q_all[:, None]).mean(1) if pos_cal.any() else np.zeros(NT)
                    mar_c = np.clip(Sc[:, pos_cal] - q_all[:, None], -1, 1).mean(1) if pos_cal.any() else np.zeros(NT)
                    ap_c = aps(Sc, yc)
                    u_p = rec_c + 0.05 * mar_c + 0.02 * POPCOUNT + 0.01 * ap_c
                    sel = greedy_select(cand, Va, u_p, 16)
                    ch = route_members(sel[:16], u_p, np.array([FULL, drop_mask]))
                    for p_high in (0.30, 0.60, 0.80):
                        p_drop = np.where(yte == 0, np.where(is_high_pkt, p_high, 0.10), 0.30)
                        is_drop = u_rand < p_drop
                        s_mix = np.where(is_drop, St[ch[1]], St[ch[0]])
                        t_mix = np.where(is_drop, q_all[ch[1]], q_all[ch[0]])
                        al = s_mix > t_mix
                        rows.append(dict(corpus=corpus, period=period, seed=seed, backbone=bb, alpha=a,
                                         p_high_ben=p_high, method='BSEL+(K=16)',
                                         recall=float(al[yte == 1].mean()), fpr=float(al[yte == 0].mean())))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'audit_3b_benign_mnar.csv', index=False)
    print('Wrote audit_3b_benign_mnar.csv:', len(df))


def audit_3c_large_cal():
    """Large Calibration Set Sensitivity at alpha=0.1%: compare N_cal=5,000 (~4.5k benign) vs N_cal=20,000 (~18k benign)
    drawn chronologically from the larger UNSW & CIC parquets (no test leakage).
    """
    rows = []
    for corpus, fname in (('UNSW', 'NF-UNSW-NB15-v3.parquet'), ('CIC', 'NF-CSE-CIC-IDS2018-v3.parquet')):
        f = ROOT / 'data' / fname
        db = duckdb.connect(config={'threads': 4, 'memory_limit': '4GB'})
        total = db.execute('select count(*) from read_parquet(?)', [str(f)]).fetchone()[0]
        ids = pd.DataFrame({'rn': np.random.default_rng(77123).choice(total, 120000, replace=False)})
        cols = ','.join(COLS)
        df = db.execute(f"""select {cols}, Label, FLOW_END_MILLISECONDS as tm
            from read_parquet(?,file_row_number=true) semi join ids on file_row_number=ids.rn
            order by tm""", [str(f)]).df()
        db.close()
        df[COLS] = df[COLS].replace([np.inf], 1e5).fillna(-1.0)
        x = df[COLS].to_numpy(dtype=np.float32)
        y = df['Label'].to_numpy(dtype=int)
        # Take second half (where UNSW has balanced attacks, CIC has balanced attacks): 15k train, up to 20k cal, 15k test
        s0 = 60000 if corpus == 'UNSW' else 0
        xtr, ytr = x[s0:s0 + 15000], y[s0:s0 + 15000]
        xca_big, yca_big = x[s0 + 15000:s0 + 35000], y[s0 + 15000:s0 + 35000]
        xte, yte = x[s0 + 35000:s0 + 50000], y[s0 + 35000:s0 + 50000]
        E, V, T = partition(0)
        Ea, Va, Ta = np.array(E), np.array(V), np.array(T)

        for bb, use_nan in (('ET', False), ('LGBM', True)):
            rng = np.random.default_rng(42)
            xs, bs = [], []
            for _ in range(4):
                mk = rng.choice(Ea, len(xtr)); z = xtr.copy()
                for m in np.unique(mk):
                    rws = np.where(mk == m)[0]; mc = missing_cols(m)
                    if len(mc): z[np.ix_(rws, mc)] = np.nan if use_nan else 0.0
                xs.append(z)
                if not use_nan: bs.append(np.array([mask_bits(m) for m in mk]))
            xz = np.vstack(xs) if use_nan else np.hstack([np.vstack(xs), np.vstack(bs)])
            yz = np.concatenate([ytr] * 4)
            mod = (ExtraTreesClassifier(64, min_samples_leaf=3, n_jobs=8, random_state=0) if bb == 'ET'
                   else lgb.LGBMClassifier(n_estimators=100, num_leaves=31, learning_rate=0.1, n_jobs=8, verbose=-1, random_state=0)).fit(xz, yz)
            ev = np.vstack([xca_big, xte])
            S = np.zeros((NT, len(ev)), np.float32)
            for m in range(NT):
                mc = missing_cols(m); z = ev.copy()
                if len(mc): z[:, mc] = np.nan if use_nan else 0.0
                zi = z if use_nan else np.hstack([z, np.tile(mask_bits(m), (len(ev), 1))])
                S[m] = mod.predict_proba(zi)[:, 1]
            Sc_big, St = S[:, :len(xca_big)], S[:, len(xca_big):]
            for n_cal in (5000, 20000):
                # Most recent n_cal flows before test
                Sc = Sc_big[:, -n_cal:]
                yc = yca_big[-n_cal:]
                neg_c = (yc == 0)
                q_all = thr_quantile(Sc[:, neg_c], 0.001)
                thrs = fit_mtc_atom_safe(q_all, Ea, Va, Ta, seed=0)
                for tn in ('T0', 'MTC-GBR', 'MTC-Conf-15', 'T1-VM'):
                    met = eval_metrics(St[Ta], yte, thrs[tn], 0.001)
                    rows.append(dict(
                        corpus=corpus, backbone=bb, n_cal=n_cal, n_cal_neg=int(neg_c.sum()),
                        tail_rank=int(np.ceil(0.001 * neg_c.sum())), thr=tn,
                        recall=float(met['recall'].mean()), fpr=float(met['fpr'].mean()),
                        fpr_std=float(met['fpr'].std()), over3x=float(met['over3x'].mean()),
                        ferr=float(met['ferr'].mean()), thr_cov=float((thrs[tn] >= q_all[Ta]).mean())
                    ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'audit_3c_large_cal.csv', index=False)
    print('Wrote audit_3c_large_cal.csv:', len(df))
    print(df.round(4).to_string(index=False))


if __name__ == '__main__':
    audit_3a_novel_vector()
    audit_3b_benign_mnar()
    audit_3c_large_cal()
