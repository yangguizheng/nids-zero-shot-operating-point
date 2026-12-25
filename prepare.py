import sys, hashlib
import numpy as np, pandas as pd, duckdb
from common import *
def prepare(name):
    f = ROOT / 'data' / f'{ALLCORP[name]}.parquet'
    with f.open('rb') as r:
        assert hashlib.file_digest(r, 'sha256').hexdigest() == SHA[name]
    db = duckdb.connect(config={'threads': 4, 'memory_limit': '4GB'})
    total, pos = db.execute('select count(*),sum(Label) from read_parquet(?)', [str(f)]).fetchone()
    ids = pd.DataFrame({'rn': np.random.default_rng(SAMPLE_SEED).choice(total, 240000, replace=False)})
    cols = ','.join(COLS)
    df = db.execute(f"""select {cols}, Label, Attack, FLOW_END_MILLISECONDS as tm, file_row_number as rn
        from read_parquet(?,file_row_number=true) semi join ids on file_row_number=ids.rn
        order by tm, rn""", [str(f)]).df()
    db.close()
    assert len(df) == 240000 and df.rn.is_unique
    nan = df[COLS].isna().sum(); nan = nan[nan > 0]
    pd.DataFrame({'column': nan.index, 'n_nan': nan.values, 'n_nan_attack': [int(df.loc[df[c].isna(), 'Label'].sum()) for c in nan.index]}
                 ).to_csv(ROOT / 'results' / f'{name}_nan_audit.csv', index=False)
    print('NaN columns', dict(nan))
    inf = {c: int(np.isinf(df[c].to_numpy(float)).sum()) for c in COLS}; inf = {c: v for c, v in inf.items() if v}
    pd.DataFrame({'column': list(inf), 'n_inf': list(inf.values())}).to_csv(ROOT / 'results' / f'{name}_inf_audit.csv', index=False)
    print('inf columns', inf)
    # source-side undefined rates (zero-duration flows): NaN -> -1, +inf -> 1e5 (above every finite value seen); audited above
    df[COLS] = df[COLS].replace([np.inf], 1e5).fillna(-1.0)
    t = df.tm.to_numpy().astype('int64'); y = df.Label.to_numpy().astype(int)
    x = df[COLS].to_numpy(dtype=np.float64); assert np.isfinite(x).all()
    atk = df.Attack.to_numpy().astype(str)
    uid = pd.MultiIndex.from_frame(df[COLS]).factorize()[0]
    bounds = np.r_[np.searchsorted(t, t[::30000]), len(t)]
    stats = []
    (ROOT / 'data' / 'periods').mkdir(exist_ok=True, parents=True)
    for k, (s, e) in enumerate(zip(bounds, bounds[1:])):
        a, b = np.searchsorted(t, t[s + np.array([(e - s) // 2, 2 * (e - s) // 3])])
        row = np.arange(s, e)
        first = np.sort(np.unique(uid[row], return_index=True)[1])
        for phase, r in [('raw', row), ('unique', row[first])]:
            g = np.where(r < a, 0, np.where(r < b, 1, 2))      # 0 train, 1 calibration, 2 test
            tr, ca, te = [r[g == j] for j in (0, 1, 2)]
            ok = (y[tr].sum() >= MIN_POS_TRAIN and (len(tr) - y[tr].sum()) > 0 and
                  y[te].sum() >= MIN_POS_TEST and (len(te) - y[te].sum()) >= MIN_NEG_TEST and
                  (len(ca) - y[ca].sum()) >= MIN_NEG_CAL)
            stats.append(dict(corpus=name, period=f'{name}{k}', phase=phase, usable=bool(ok), total=total, positive=pos,
                n_train=len(tr), n_cal=len(ca), n_test=len(te), pos_train=int(y[tr].sum()), pos_cal=int(y[ca].sum()),
                pos_test=int(y[te].sum()), tm_start=int(t[s]), tm_end=int(t[e - 1])))
            np.savez_compressed(ROOT / 'data' / 'periods' / f'{name}{k}_{phase}.npz',
                                x=x[r].astype(np.float32), y=y[r], g=g, atk=atk[r])
    tab = pd.DataFrame(stats)
    print(tab.drop(columns=['total', 'positive', 'tm_start', 'tm_end']).to_string(index=False))
    tab.to_csv(ROOT / 'results' / f'{name}_profile.csv', index=False)
if __name__ == '__main__':
    for n in sys.argv[1:]: prepare(n)
