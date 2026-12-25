# Zero-Shot Operating-Point Stabilization for Flow-Based Intrusion Detection

This repository contains the public research code, experiment protocol, compact result tables, and standalone figures for evaluating zero-shot operating-point stabilization under structured feature-group missingness in flow-based network intrusion detection.

## Release scope

Included materials are limited to reusable research code, the public experiment protocol, compact result summaries, verification records, and figures. The release excludes raw datasets, generated model pools, manuscript materials, personal metadata, and local execution records.

## Repository layout

- Python scripts for data preparation, model pools, evaluation, verification, stress tests, and latency benchmarks
- `protocols/protocol_v3.md` and `protocols/public_release.sha256`
- `results/v3/` compact CSV and JSON outputs from the final experiment suite, including exporter-profile summaries used by the figure generator
- `figures/` standalone PDF and PNG figures
- `data/README.md` data placement notes

## Requirements

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
```

GPU support for the residual MLP is optional. Install the appropriate PyTorch build for the target platform when that experiment is enabled.

## Data preparation

Raw datasets are not redistributed. Obtain the public NetFlow-v3 and HIKARI-2021 datasets from their original providers and review their licenses before use.

Place the prepared NetFlow-v3 Parquet files under `data/` using the filenames expected by `common.py`, then run:

```bash
python prepare.py UNSW ToN CIC
```

Set the HIKARI archive path explicitly before preparing the external holdout:

```bash
export HIKARI_ZIP=/path/to/ALLFLOWMETER_HIKARI2021.csv.zip
python prepare_hikari.py
```

## Main workflow

The workflow below regenerates model pools, evaluation tables, verification output, and figures. The large intermediate pools are intentionally excluded from the repository.

```bash
export NJOBS=4
python pool_v2.py raw 0 1
python pool_v3_trees.py 0 1
python pool_v3_mlp_gpu.py 0 1
python cross_period_v3.py
python evaluate_v3_deep.py
python supplement_revisions.py
python benchmark_latency.py
python verify_v3.py
python make_figures_v3.py
```

All paths are resolved relative to the repository root. No fixed server, username, SSH key, or private environment path is required.

## Reproducibility

Experiment seeds, template partitions, and data-processing assumptions are recorded in `protocols/protocol_v3.md`. Verification scripts write reports under `results/`. Large raw data and model caches must be regenerated locally from the public source datasets.

## Citation

`CITATION.cff` is provided as a citation template. Update the repository URL, release version, and author metadata before publishing the GitHub repository and creating a Zenodo release.

## License

The package currently includes the MIT License as a provisional default. Confirm that license choice and all upstream dataset terms before public publication.
