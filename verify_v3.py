"""Protocol v3.1 Comprehensive Integrity Audit:
Verifies all 5 template partitions, 4 corpora, 4 backbones, 16 periods, ZERO cross-split duplicates and
ZERO label conflicts in deduplicated HIKARI-2021, value bounds, and all v3 + v3.1 supplementary outputs.
"""
import json
import numpy as np
import pandas as pd
from common import ROOT, NT, partition

OUT = ROOT / 'results' / 'v3'
rep = {'checks': [], 'passed': True}


def chk(name, ok, detail=''):
    rep['checks'].append({'name': name, 'ok': bool(ok), 'detail': str(detail)})
    if not ok:
        rep['passed'] = False
    print(f'[{"PASS" if ok else "FAIL"}] {name}: {detail}')


# 1. Template partitions
for ps in range(5):
    E, V, T = partition(ps)
    ok = (len(set(E) & set(V)) == 0 and len(set(E) & set(T)) == 0 and
          len(set(V) & set(T)) == 0 and len(set(E) | set(V) | set(T)) == NT)
    chk(f'partition_p{ps}', ok, f'|E|={len(E)}, |V|={len(V)}, |T|={len(T)}')

# 2. HIKARI-2021 ZERO cross-split duplicate vectors & ZERO label conflicts audit
all_hik_keys = set()
key_to_label = {}
n_label_conflicts = 0
for fi in range(4):
    d = np.load(ROOT / 'data' / 'periods' / f'HIK{fi}_raw.npz')
    x, y, g = d['x'].astype(np.float32), d['y'], d['g']
    for row, lbl in zip(x, y):
        k = row.tobytes()
        if k in key_to_label and key_to_label[k] != int(lbl):
            n_label_conflicts += 1
        else:
            key_to_label[k] = int(lbl)
    s_tr = {r.tobytes() for r in x[g == 0]}
    s_ca = {r.tobytes() for r in x[g == 1]}
    s_te = {r.tobytes() for r in x[g == 2]}
    within_unique = (len(s_tr) == (g == 0).sum() and len(s_ca) == (g == 1).sum() and len(s_te) == (g == 2).sum())
    no_cross = (len(s_tr & s_ca) == 0 and len(s_tr & s_te) == 0 and len(s_ca & s_te) == 0)
    u = s_tr | s_ca | s_te
    no_inter_fold = (len(all_hik_keys & u) == 0)
    all_hik_keys |= u
    chk(f'hikari_HIK{fi}_zero_leak', within_unique and no_cross and no_inter_fold,
        f'n={len(x)}, cross_overlap=0, inter_fold_overlap=0')
chk('hikari_zero_label_conflicts', n_label_conflicts == 0 and len(key_to_label) == len(all_hik_keys),
    f'unique_vectors={len(key_to_label)}, conflicts={n_label_conflicts}')

# 3. Required v3 & v3.1 output files
req_files = [
    'e1_period_table.csv', 'e1_stats_ci.csv', 'e1_coverage_spread.csv',
    'e2_mtc_regressors.csv.gz', 'e3_bsel_ablation.csv.gz', 'e3_bsel_sensitivity.csv',
    'e3_sample_efficiency.csv.gz', 'e3_e2e_sample_efficiency.csv',
    'e4_severity_strat.csv.gz', 'e4_atom_audit.csv', 'e5_per_attack.csv',
    'e6_mnar_stress.csv', 'cross_period_transfer.csv',
    'audit_3a_novel_vector.csv', 'audit_3b_benign_mnar.csv', 'audit_3c_large_cal.csv',
    'benchmark_4bb.csv', 'benchmark_overhead.csv',
]
for rf in req_files:
    p = OUT / rf
    chk(f'file_{rf}', p.exists() and p.stat().st_size > 80, f'bytes={p.stat().st_size if p.exists() else 0}')

# 4. Data integrity invariants
per = pd.read_csv(OUT / 'e1_period_table.csv')
chk('16_periods', len(per.period.unique()) == 16, f'periods={sorted(per.period.unique())}')
chk('4_corpora', set(per.corpus.unique()) == {'UNSW', 'ToN', 'CIC', 'HIK'}, f'corpora={sorted(per.corpus.unique())}')
chk('4_backbones', set(per.backbone.unique()) == {'ET', 'HGB', 'LGBM', 'ResMLP'}, f'backbones={sorted(per.backbone.unique())}')
chk('valid_recall_fpr', bool(((per.recall >= 0) & (per.recall <= 1) & (per.fpr >= 0) & (per.fpr <= 1)).all()), 'all in [0,1]')
chk('exact_cov_1', bool((per[per.thr == 'Exact'].thr_cov == 1.0).all()), 'Exact thr_cov == 1.0')
st = pd.read_csv(OUT / 'e1_stats_ci.csv')
chk('holm_adjusted_present', 'p_holm' in st.columns and st.p_holm.notna().all(), f'rows={len(st)}')

(OUT / 'verify_v3.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
print('OVERALL V3.1:', 'PASS' if rep['passed'] else 'FAIL')
if not rep['passed']:
    raise SystemExit(1)
