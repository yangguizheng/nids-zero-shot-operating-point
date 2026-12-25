# Data placement

Raw corpora and generated model caches are intentionally excluded from this release because of size and upstream licensing constraints.

Place the prepared Parquet files under `data/` with the filenames expected by `common.py`, or adapt the data-loading paths in `prepare.py` and `prepare_hikari.py`.

The release is source-only and contains no access credentials or local execution records.
