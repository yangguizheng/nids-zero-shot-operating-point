# Experimental Protocol: Zero-Shot Operating-Point Stabilization Under Structured Feature-Group Missingness

This document records the fixed experimental protocol, feature-group schemas, data-splitting rules, backbone configurations, and evaluation metrics used across the public release. Script integrity hashes are recorded in `protocols/public_release.sha256`.

## 1. Corpora, Feature Schemas, and Split Rules

- **NetFlow-v3 Chronological Corpora (12 periods):** `NF-UNSW-NB15-v3`, `NF-ToN-IoT-v3`, and held-out confirmation corpus `NF-CSE-CIC-IDS2018-v3`. From each corpus, 240,000 records are uniformly sampled (`SAMPLE_SEED = 81311`), sorted chronologically by `FLOW_END_MILLISECONDS`, and sliced into 8 contiguous 30,000-flow periods (15,000 train / 5,000 calibration / 10,000 test) without splitting identical timestamps across boundaries. All IP addresses, L4 ports, and timestamps are excluded, leaving 47 flow features partitioned into an 8-feature `core` block plus `G = 8` optional feature groups (`tcp`, `ttl_len`, `rate`, `retx`, `hist`, `iat_fwd`, `iat_bwd`, `app`; `2^8 = 256` templates). Fixed period-usability thresholds (`>= 100` train attacks, `>= 100` test attacks, `>= 1,000` calibration benign flows, `>= 1,000` test benign flows) yield 12 usable periods: `UNSW4-UNSW7`, `ToN2-ToN5`, and `CIC0, CIC1, CIC6, CIC7`.
- **Cross-Schema Encrypted Holdout (4 folds):** `HIKARI-2021` (`ALLFLOWMETER_HIKARI2021.csv`, 555,278 raw rows, Zeek/FlowMeter). Dropping `uid`, IP, and port identifiers leaves 79 numerical flow features partitioned into a 6-feature `core` block plus `G = 8` optional groups (`rate`, `hdr`, `flags`, `payload`, `iat`, `subflow`, `bulk`, `act_idle_win`; `2^8 = 256` templates). Because raw `HIKARI-2021` lacks flow timestamps and concatenates traffic categories sequentially, exact global float32 deduplication and label-conflict removal are applied before splitting: 34,246 conflicting unique feature keys (216,329 duplicate or conflicting rows in total) are removed, leaving 338,949 unique conflict-free flows. From this clean pool, 120,000 unique flows are partitioned into 4 strictly disjoint stratified folds (`HIK0-HIK3`, 15k/5k/10k each, ~4.1% attack prevalence) with verified zero cross-split overlap, zero inter-fold overlap, and zero label conflicts.

## 2. Template Partitioning and Statistical Protocol

- **Template Space:** Across all `2^8 = 256` masks, 5 independent disjoint template partitions (`pseed = 0..4`) assign `|E| = 48` exposed training templates (always containing the core-only `0` and full `1` templates), `|V| = 48` validation templates for conformal calibration and library selection, and `|T| = 160` completely unseen test templates (`E`, `V`, `T` pairwise disjoint).
- **Backbones (2 model seeds per period):**
  - `ET` (ExtraTrees, 64 trees, `min_samples_leaf=3`, zero-fill + availability mask)
  - `HGB` (HistGradientBoosting, 100 iterations, `max_leaf_nodes=31`, native `NaN` splits)
  - `LGBM` (LightGBM, 100 trees, `num_leaves=31`, native `NaN` splits)
  - `ResMLP` (PyTorch GPU Feature-Gated Residual MLP, 280.7K parameters, 2 residual blocks with LayerNorm and SiLU, 25 epochs AdamW)
- **Operating-Point Budgets & Metrics:** Target false-positive rate budgets `alpha in {1.0%, 0.1%}`. Metrics averaged over unseen templates `m* in T`: Attack Recall, Test FPR, severe alert-spike rate (`FPR > 3*alpha`), continuity-corrected symmetric log-FPR error `ferr = |log2((FPR + 0.5 / |D_te^(0)|) / alpha)|`, and calibration-quantile coverage `P(tau_hat >= tau_alpha)`.
- **Statistical Inference:** Within each period, metrics are averaged over the 2 model seeds x 5 template partitions before inference so the `N = 16` periods serve as independent statistical units. Significance tests use 10,000-resample period-level Bootstrap 95% confidence intervals and two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction.

## 3. Core Experiments and Robustness Audits

1. **Main 4-Backbone Evaluation (`evaluate_v3_deep.py`):** Full-template imputation baselines (`F0`, `F1`, `F2`, `F3`, `F0_MLP`), monolithic group-dropout models with static thresholds (`T0`, `T_Emed`), six MTC regressors (`MTC-Lin`, `MTC-Poly`, `MTC-RF`, `MTC-MLP`, `MTC-GBR`, Pinball `MTC-QGBR-85`), conformal upper bounds (`MTC-Conf(delta)` for `delta in {0.05..0.30}`), budgeted subset-expert libraries (`CORE`, `LIB-rand`, `BSEL+` for `K in {1, 4, 8, 16}`), online virtual masking oracle (`T1-VM`), and infeasible 256-model upper bound (`ORACLE`).
2. **Ablations & Diagnostics:** 8-variant `BSEL+` component ablation, `5 x 5` `(gamma_margin, gamma_spec)` sensitivity grid, missing-group severity stratification (`k = 1..7`), 1-ULP discrete probability-atom flip audit, end-to-end template sample efficiency (`|E| in {12, 24, 48, 96}` via `e2e_sample_efficiency.py`), and 30+ attack-family recall breakdown.
3. **Stress Tests & Supplementary Audits (`cross_period_v3.py`, `supplement_revisions.py`, `benchmark_latency.py`):**
   - Attack-biased and benign feature-dependent MNAR stress tests
   - Cross-period forward transfer (`UNSW4 -> 5/6/7`, `ToN3 -> 4/5`, `CIC6 -> 7`)
   - Novel-vector test subset evaluation (excluding all exact 47-dim vectors present in train or calibration splits)
   - Large calibration window sensitivity (`N_cal = 20,000` vs `5,000` at `alpha = 0.1%`)
   - Eight structured non-exchangeable exporter profiles (`P1-P8`)
   - CPU/GPU latency and serialized storage benchmarks (`benchmark_latency.py`)
4. **Automated Integrity Verification (`verify_v3.py`):** Confirms partition disjointness, HIKARI zero-leak and zero-conflict guarantees, valid metric bounds, exact oracle coverage, and presence of all expected outputs.
