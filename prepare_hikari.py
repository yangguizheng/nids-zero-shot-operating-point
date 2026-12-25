"""Prepare HIKARI-2021 (Zeek/FlowMeter 79-feature encrypted traffic corpus) as a cross-schema
deduplicated, zero-conflict external holdout benchmark:
- Drops all identifier columns (uid, originh, originp, responh, responp).
- Globally removes exact 79-feature duplicate vectors and drops any vector with conflicting binary labels,
  guaranteeing ZERO train/cal/test vector overlap and ZERO label conflicts across all 4 disjoint folds.
"""
import hashlib
import os
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from common import ROOT

HIKARI_ZIP = Path(os.environ['HIKARI_ZIP']) if os.environ.get('HIKARI_ZIP') else None

HIK_CORE = [
    'flow_duration', 'fwd_pkts_tot', 'bwd_pkts_tot',
    'fwd_data_pkts_tot', 'bwd_data_pkts_tot', 'down_up_ratio',
]
HIK_GROUPS = {
    'rate': ['fwd_pkts_per_sec', 'bwd_pkts_per_sec', 'flow_pkts_per_sec', 'payload_bytes_per_second'],
    'hdr':  ['fwd_header_size_tot', 'fwd_header_size_min', 'fwd_header_size_max',
             'bwd_header_size_tot', 'bwd_header_size_min', 'bwd_header_size_max'],
    'flags': ['flow_FIN_flag_count', 'flow_SYN_flag_count', 'flow_RST_flag_count',
              'fwd_PSH_flag_count', 'bwd_PSH_flag_count', 'flow_ACK_flag_count',
              'fwd_URG_flag_count', 'bwd_URG_flag_count', 'flow_CWR_flag_count', 'flow_ECE_flag_count'],
    'payload': ['fwd_pkts_payload.min', 'fwd_pkts_payload.max', 'fwd_pkts_payload.tot',
                'fwd_pkts_payload.avg', 'fwd_pkts_payload.std',
                'bwd_pkts_payload.min', 'bwd_pkts_payload.max', 'bwd_pkts_payload.tot',
                'bwd_pkts_payload.avg', 'bwd_pkts_payload.std',
                'flow_pkts_payload.min', 'flow_pkts_payload.max', 'flow_pkts_payload.tot',
                'flow_pkts_payload.avg', 'flow_pkts_payload.std'],
    'iat': ['fwd_iat.min', 'fwd_iat.max', 'fwd_iat.tot', 'fwd_iat.avg', 'fwd_iat.std',
            'bwd_iat.min', 'bwd_iat.max', 'bwd_iat.tot', 'bwd_iat.avg', 'bwd_iat.std',
            'flow_iat.min', 'flow_iat.max', 'flow_iat.tot', 'flow_iat.avg', 'flow_iat.std'],
    'subflow': ['fwd_subflow_pkts', 'bwd_subflow_pkts', 'fwd_subflow_bytes', 'bwd_subflow_bytes'],
    'bulk': ['fwd_bulk_bytes', 'bwd_bulk_bytes', 'fwd_bulk_packets', 'bwd_bulk_packets',
             'fwd_bulk_rate', 'bwd_bulk_rate'],
    'act_idle_win': ['active.min', 'active.max', 'active.tot', 'active.avg', 'active.std',
                     'idle.min', 'idle.max', 'idle.tot', 'idle.avg', 'idle.std',
                     'fwd_init_window_size', 'bwd_init_window_size', 'fwd_last_window_size'],
}
HIK_GNAMES = list(HIK_GROUPS)
HIK_COLS = HIK_CORE + [c for g in HIK_GNAMES for c in HIK_GROUPS[g]]
assert len(HIK_COLS) == 79 and len(set(HIK_COLS)) == 79

HIK_CORE_IDX = np.arange(len(HIK_CORE))
HIK_GIDX = {}
_p = len(HIK_CORE)
for _g in HIK_GNAMES:
    HIK_GIDX[_g] = np.arange(_p, _p + len(HIK_GROUPS[_g]))
    _p += len(HIK_GROUPS[_g])


def hik_mask_cols(mask):
    parts = [HIK_CORE_IDX] + [HIK_GIDX[g] for i, g in enumerate(HIK_GNAMES) if (mask >> i) & 1]
    return np.concatenate(parts)


def hik_missing_cols(mask):
    parts = [HIK_GIDX[g] for i, g in enumerate(HIK_GNAMES) if not ((mask >> i) & 1)]
    return np.concatenate(parts) if parts else np.array([], dtype=int)


def prepare_hikari():
    with HIK_ZIP.open('rb') as fp:
        sha = hashlib.file_digest(fp, 'sha256').hexdigest()
    print('HIKARI zip sha256:', sha, flush=True)
    with zipfile.ZipFile(HIK_ZIP) as zf:
        with zf.open('ALLFLOWMETER_HIKARI2021.csv') as f:
            df = pd.read_csv(f, usecols=HIK_COLS + ['traffic_category', 'Label'])
    raw_n = len(df)
    # Clean to exact float32 representation BEFORE global deduplication so float32 vectors are 100% unique!
    x32 = df[HIK_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    y_raw = df['Label'].to_numpy(dtype=int)
    atk_raw = df['traffic_category'].to_numpy(dtype=str)

    # Exact byte-key hashing of float32 rows for fast, exact global deduplication & conflict removal
    keys = np.array([row.tobytes() for row in x32], dtype=object)
    k_df = pd.DataFrame({'key': keys, 'y': y_raw, 'idx': np.arange(raw_n)})
    grp = k_df.groupby('key', sort=False)
    n_labels = grp['y'].nunique()
    conflict_keys = set(n_labels[n_labels > 1].index)
    keep_first = k_df[~k_df['key'].isin(conflict_keys)].drop_duplicates(subset='key', keep='first')['idx'].to_numpy()
    print(f'HIKARI global dedup: raw={raw_n} -> unique_clean={len(keep_first)} '
          f'(dropped {len(conflict_keys)} conflicting unique vectors, {raw_n - len(keep_first)} total rows)', flush=True)

    x = x32[keep_first]
    y = y_raw[keep_first]
    atk = atk_raw[keep_first]
    # Verify 100% unique float32 feature vectors
    assert len({r.tobytes() for r in x}) == len(x), 'Duplicate vectors remained!'

    # Create 4 strictly disjoint stratified folds of 30,000 unique flows each (120,000 total; 15k/5k/10k per fold)
    rng = np.random.default_rng(91423)
    cats = np.unique(atk)
    fold_idx = [[] for _ in range(4)]
    target_total = min(120000, len(x))
    for c in cats:
        idx = np.where(atk == c)[0]
        rng.shuffle(idx)
        take = min(len(idx), int(round(len(idx) / len(x) * target_total)))
        parts = np.array_split(idx[:take], 4)
        for fi in range(4):
            fold_idx[fi].append(parts[fi])

    out_dir = ROOT / 'data' / 'periods'
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = []
    seen = set()
    for fi in range(4):
        idx = np.concatenate(fold_idx[fi])
        assert len(seen.intersection(idx.tolist())) == 0, 'Fold overlap!'
        seen.update(idx.tolist())
        tr_l, ca_l, te_l = [], [], []
        for c in cats:
            ci = idx[atk[idx] == c]
            rng.shuffle(ci)
            n = len(ci)
            a, b = n // 2, 2 * n // 3
            tr_l.append(ci[:a]); ca_l.append(ci[a:b]); te_l.append(ci[b:])
        tr = np.concatenate(tr_l); ca = np.concatenate(ca_l); te = np.concatenate(te_l)
        all_i = np.concatenate([tr, ca, te])
        g = np.concatenate([np.zeros(len(tr), int), np.ones(len(ca), int), np.full(len(te), 2, int)])
        xf = x[all_i]
        # Verify zero train/cal/test overlap inside fold
        s_tr = {r.tobytes() for r in xf[g == 0]}
        s_ca = {r.tobytes() for r in xf[g == 1]}
        s_te = {r.tobytes() for r in xf[g == 2]}
        assert len(s_tr & s_ca) == 0 and len(s_tr & s_te) == 0 and len(s_ca & s_te) == 0
        np.savez_compressed(out_dir / f'HIK{fi}_raw.npz', x=xf, y=y[all_i], g=g, atk=atk[all_i])
        stats.append(dict(
            corpus='HIK', period=f'HIK{fi}', phase='dedup', usable=True, zip_sha256=sha,
            raw_corpus_rows=raw_n, unique_clean_rows=len(x), dropped_conflict_keys=len(conflict_keys),
            n_train=len(tr), n_cal=len(ca), n_test=len(te),
            pos_train=int(y[tr].sum()), pos_cal=int(y[ca].sum()), pos_test=int(y[te].sum()),
        ))
    tab = pd.DataFrame(stats)
    tab.to_csv(ROOT / 'results' / 'HIK_profile.csv', index=False)
    print(tab.drop(columns=['zip_sha256']).to_string(index=False))


if __name__ == '__main__':
    prepare_hikari()
