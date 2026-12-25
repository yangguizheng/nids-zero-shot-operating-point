"""Generate 8 publication-grade figures (PDF + 300-DPI PNG) for the expanded Protocol v3 manuscript."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIGDIR = ROOT / 'figures'
FIGDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.0,
    'axes.titlesize': 10.0,
    'axes.labelsize': 9.0,
    'xtick.labelsize': 8.2,
    'ytick.labelsize': 8.2,
    'legend.fontsize': 7.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

CORPORA = ['UNSW', 'ToN', 'CIC', 'HIK']
CLBL = {'UNSW': 'UNSW-NB15\n(NF-v3 Dev)', 'ToN': 'ToN-IoT\n(NF-v3 Dev)',
        'CIC': 'CIC-IDS2018\n(NF-v3 Confirm)', 'HIK': 'HIKARI-2021\n(Zeek Ext.)'}
BB_COLS = {'ET': '#1f77b4', 'HGB': '#ff7f0e', 'LGBM': '#2ca02c', 'ResMLP': '#9467bd'}


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(FIGDIR / f'{name}.{ext}')
    plt.close(fig)


def fig1_bidirectional_collapse():
    per = pd.read_csv(ROOT / 'results/v3/e1_period_table.csv')
    sub = per[(per.alpha == 0.01) & (per.thr == 'T0')]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=300)

    # Panel A: Signed log2(FPR / alpha) under T0 showing BIDIRECTIONAL collapse (+ = alert flood, - = silent blindness)
    ax = axes[0]
    items = [('F0', 'F0\n(ET Zero)'), ('F1', 'F1\n(ET Mean)'), ('F3_LGBM', 'F3\n(LGBM NaN)'),
             ('F0_MLP', 'F0\n(MLP Zero)'), ('GD_ET', 'GD-ET\n(Drop)'), ('GD_HGB', 'GD-HGB\n(Drop)'),
             ('GD_LGBM', 'GD-LGBM\n(Drop)'), ('GD_ResMLP', 'GD-MLP\n(GPU Drop)')]
    x = np.arange(len(items))
    w = 0.20
    ccols = ['#4c78a8', '#f58518', '#54a24b', '#e45756']
    for i, c in enumerate(CORPORA):
        vals = []
        for m, _ in items:
            s = sub[(sub.corpus == c) & (sub.method == m)]
            fpr = max(1e-4, s.fpr.mean())
            vals.append(np.log2(fpr / 0.01))
        ax.bar(x + (i - 1.5) * w, vals, w, label=CLBL[c].replace('\n', ' '), color=ccols[i], edgecolor='white', lw=0.4)
    ax.axhline(0, color='black', lw=0.9)
    ax.axhspan(-np.log2(3), np.log2(3), color='#2ca02c', alpha=0.10, label='Safe [α/3, 3α] band')
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in items], fontsize=7.5)
    ax.set_ylabel('Signed Log-Ratio: log₂(Mean Test FPR / α)')
    ax.set_title('(a) Bidirectional T0 Collapse: Alert Flooding (+) vs. Silent Blindness (−)')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(frameon=True, facecolor='white', framealpha=0.9, edgecolor='none', loc='lower left', ncol=2, fontsize=7.0)

    # Panel B: OOB rate conditioned on |dAUC| <= 0.02 across 4 backbones & 4 corpora
    ax = axes[1]
    for i, c in enumerate(CORPORA):
        vals = [sub[(sub.corpus == c) & (sub.method == m)].oob_close.mean() * 100 for m, _ in items]
        ax.bar(x + (i - 1.5) * w, vals, w, color=ccols[i], edgecolor='white', lw=0.4)
    ax.axhline(20, color='#d62728', ls='--', lw=1.0, label='H1 threshold (20%)')
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in items], fontsize=7.5)
    ax.set_ylabel('Out-of-Band Templates (%) [|ΔAUC| ≤ 0.02]')
    ax.set_title('(b) Operating-Point Violations Despite Near-Invariant Ranking (α = 1%)')
    ax.set_ylim(0, 108)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(frameon=False, loc='upper right')

    fig.tight_layout()
    save(fig, 'fig1_operating_point_collapse')


def fig2_mtc_conformal_4bb():
    e2 = pd.read_csv(ROOT / 'results/v3/e2_mtc_regressors.csv.gz')
    p2 = e2.groupby(['period', 'backbone', 'alpha', 'thr'])[['recall', 'fpr', 'over3x', 'ferr', 'thr_cov']].mean().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=300)

    # Panel A: 6-regressor comparison + Direct Pinball QGBR vs Split-Conformal MTC-Conf-15 (alpha=0.1%, 16 periods)
    ax = axes[0]
    regs = ['MTC-Lin', 'MTC-Poly', 'MTC-RF', 'MTC-MLP', 'MTC-GBR', 'MTC-QGBR-85', 'MTC-Conf-15']
    rlbl = ['Lin', 'Poly', 'RF', 'MLP', 'GBR', 'QGBR-85\n(Pinball)', 'MTC-Conf\n(δ=0.15)']
    x = np.arange(len(regs))
    w = 0.20
    sub = p2[p2.alpha == 0.001]
    for i, bb in enumerate(['ET', 'HGB', 'LGBM', 'ResMLP']):
        vals = [sub[(sub.backbone == bb) & (sub.thr == r)].over3x.mean() * 100 for r in regs]
        ax.bar(x + (i - 1.5) * w, vals, w, label=bb, color=BB_COLS[bb], edgecolor='white', lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(rlbl, fontsize=8.0)
    ax.set_ylabel('Templates Exceeding 3α FPR (%) [lower is safer]')
    ax.set_title('(a) 6 MTC Regressors vs. Direct Quantile-GBR & Conformal (α = 0.1%)')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(frameon=False, loc='upper left', ncol=2)

    # Panel B: 6-point Conformal delta curve across all 4 backbones (alpha=0.1% & 1.0%)
    ax = axes[1]
    deltas = [0.30, 0.25, 0.20, 0.15, 0.10, 0.05]
    nom = [1 - d for d in deltas]
    ax.plot([0.68, 0.97], [0.68, 0.97], 'k--', lw=1.2, label='Theoretical bound (1 − δ)')
    for bb, sty in [('ET', '-o'), ('HGB', '-s'), ('LGBM', '-^'), ('ResMLP', '-d')]:
        for a, ls, al in [(0.01, '-', 0.95), (0.001, ':', 0.75)]:
            s = p2[(p2.backbone == bb) & (p2.alpha == a)]
            cov = [s[s.thr == f'MTC-Conf-{int(round(d*100)):02d}'].thr_cov.mean() for d in deltas]
            lbl = f'{bb} (α={a*100:.1f}%)'
            ax.plot(nom, cov, ls, marker=sty[1], color=BB_COLS[bb], alpha=al, lw=1.5, ms=4.5, label=lbl)
    # Mark QGBR-85 points at 0.85 to show uncalibrated spread!
    for bb in ['ET', 'HGB', 'LGBM', 'ResMLP']:
        qv = p2[(p2.backbone == bb) & (p2.alpha == 0.001) & (p2.thr == 'MTC-QGBR-85')].thr_cov.mean()
        ax.scatter([0.85], [qv], color=BB_COLS[bb], marker='x', s=55, linewidths=1.8, zorder=6)
    ax.scatter([], [], color='gray', marker='x', s=50, label='QGBR-85 (no guarantee)')
    ax.set_xlabel('Nominal Conformal Coverage Target (1 − δ)')
    ax.set_ylabel('Empirical Unseen-Template Coverage (16 Periods)')
    ax.set_title('(b) Conformal Calibration Curve Across 4 Backbones')
    ax.set_xlim(0.68, 0.97)
    ax.set_ylim(0.68, 0.99)
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, facecolor='white', framealpha=0.88, edgecolor='none', loc='lower right', ncol=2, fontsize=6.8)

    fig.tight_layout()
    save(fig, 'fig2_mtc_conformal_calibration')


def fig3_severity_and_efficiency():
    sev = pd.read_csv(ROOT / 'results/v3/e4_severity_strat.csv.gz')
    eff = pd.read_csv(ROOT / 'results/v3/e3_sample_efficiency.csv.gz')
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=300)

    # Panel A: Missingness severity stratification k=1..7 (alpha=1%, FPR%)
    ax = axes[0]
    ks = list(range(1, 8))
    sub = sev[sev.alpha == 0.01]
    styles = [
        ('ET', 'GD+T0', '#1f77b4', '--x', 'ET: GD+T0'),
        ('LGBM', 'GD+T0', '#2ca02c', '--x', 'LGBM: GD+T0'),
        ('ResMLP', 'GD+T0', '#9467bd', '--x', 'ResMLP: GD+T0'),
        ('ET', 'GD+MTC-Conf-15', '#1f77b4', '-o', 'ET: GD+MTC-Conf'),
        ('LGBM', 'GD+MTC-Conf-15', '#2ca02c', '-s', 'LGBM: GD+MTC-Conf'),
        ('ResMLP', 'GD+MTC-Conf-15', '#9467bd', '-^', 'ResMLP: GD+MTC-Conf'),
        ('LGBM', 'BSEL+(K=16)', '#d62728', '-*', 'LGBM: BSEL+(16)'),
    ]
    for bb, m, col, sty, lbl in styles:
        s = sub[(sub.backbone == bb) & (sub.method == m)]
        y = [s[s.k_miss == k].fpr.mean() * 100 for k in ks]
        ax.plot(ks, y, sty, color=col, lw=1.6, ms=5.5, label=lbl)
    ax.axhline(1.0, color='black', ls=':', lw=1.0, label='Target α = 1.0%')
    ax.axhline(3.0, color='#d62728', ls=':', lw=1.0, alpha=0.6)
    ax.set_xlabel('Number of Missing Feature Groups k')
    ax.set_ylabel('Mean Test FPR (%) Across 16 Periods')
    ax.set_title('(a) Operating-Point Stability vs. Missingness Severity (α = 1%)')
    ax.set_xticks(ks)
    ax.set_ylim(0, 22.5)
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, facecolor='white', framealpha=0.9, edgecolor='none', loc='upper left', ncol=2, fontsize=7.2)

    # Panel B: TRUE End-to-End Exposed-Template Sample Efficiency |E| in {12, 24, 48, 96} (alpha=0.1%)
    ax = axes[1]
    e2e = pd.read_csv(ROOT / 'results/v3/e3_e2e_sample_efficiency.csv')
    nEs = [12, 24, 48, 96]
    s_e2e = e2e[e2e.alpha == 0.001]
    for bb in ['ET', 'LGBM']:
        s_t0 = s_e2e[(s_e2e.backbone == bb) & (s_e2e.thr == 'T0')]
        s_cf = s_e2e[(s_e2e.backbone == bb) & (s_e2e.thr == 'MTC-Conf-15')]
        ax.plot(nEs, [s_t0[s_t0.nE == e].ferr.mean() for e in nEs], '--x', color=BB_COLS[bb], lw=1.5, ms=5.5, label=f'{bb} E2E: GD+T0 (ferr)')
        ax.plot(nEs, [s_cf[s_cf.nE == e].ferr.mean() for e in nEs], '-o', color=BB_COLS[bb], lw=1.7, ms=5.5, label=f'{bb} E2E: GD+MTC-Conf (ferr)')
    ax2 = ax.twinx()
    ax2.spines['top'].set_visible(False)
    for bb in ['ET', 'LGBM']:
        s_cf = s_e2e[(s_e2e.backbone == bb) & (s_e2e.thr == 'MTC-Conf-15')]
        ax2.plot(nEs, [s_cf[s_cf.nE == e].recall.mean() * 100 for e in nEs], ':^', color=BB_COLS[bb], lw=1.5, ms=5.5, alpha=0.85, label=f'{bb} E2E: GD+MTC-Conf Recall')
    ax.set_xscale('log', base=2)
    ax.set_xticks(nEs)
    ax.set_xticklabels([str(e) for e in nEs])
    ax.set_xlabel('End-to-End Exposed Training Templates |E| (out of 256)')
    ax.set_ylabel('Log-FPR Error (ferr, solid/dashed ↓)')
    ax2.set_ylabel('E2E Recall @ α = 0.1% (%, dotted ↑)')
    ax.set_title('(b) End-to-End Template Sample Efficiency (Retrained GD, α = 0.1%)')
    ax.grid(alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor='white', framealpha=0.9, edgecolor='none', loc='center right', fontsize=6.7)

    fig.tight_layout()
    save(fig, 'fig3_severity_and_sample_efficiency')


def fig4_bsel_4corpora():
    per = pd.read_csv(ROOT / 'results/v3/e1_period_table.csv')
    sub = per[per.alpha == 0.001]
    fig, axes = plt.subplots(3, 4, figsize=(12.2, 7.6), dpi=300, sharex=True)
    ks = [1, 4, 8, 16]
    for ri, bb in enumerate(['ET', 'HGB', 'LGBM']):
        for ci, c in enumerate(CORPORA):
            ax = axes[ri, ci]
            sc = sub[(sub.corpus == c) & (sub.backbone == bb)]
            y_bp = [sc[(sc.method == f'CORE_{bb}')].recall.mean()] + \
                   [sc[(sc.method == f'BSEL-plus_{bb}') & (sc.K == k)].recall.mean() for k in [4, 8, 16]]
            y_rn = [sc[(sc.method == f'CORE_{bb}')].recall.mean(), np.nan,
                    sc[(sc.method == f'LIB-rand_{bb}') & (sc.K == 8)].recall.mean(),
                    sc[(sc.method == f'LIB-rand_{bb}') & (sc.K == 16)].recall.mean()]
            ax.plot(ks, y_bp, '-o', color='#d62728', lw=1.8, ms=5.5, label='BSEL+ (ours)')
            ax.plot([1, 8, 16], [y_rn[0], y_rn[2], y_rn[3]], ':v', color='#7f7f7f', lw=1.5, ms=5, label='LIB-rand')
            orc = sc[sc.method == f'ORACLE_{bb}'].recall.mean()
            gd_vm = sc[(sc.method == f'GD_{bb}') & (sc.thr == 'T1-VM')].recall.mean()
            gd_cf = sc[(sc.method == f'GD_{bb}') & (sc.thr == 'MTC-Conf-15')].recall.mean()
            ax.axhline(orc, color='black', lw=1.1, alpha=0.8, label='ORACLE (256)')
            ax.axhline(gd_vm, color='#ff7f0e', ls='--', lw=1.3, label='GD + T1-VM')
            ax.axhline(gd_cf, color='#9467bd', ls=':', lw=1.4, label='GD + MTC-Conf(0.15)')
            ax.set_xticks(ks)
            ax.set_xticklabels([str(k) for k in ks])
            ax.grid(alpha=0.25)
            if ri == 0: ax.set_title(CLBL[c], fontsize=9.2)
            if ci == 0: ax.set_ylabel(f'{bb}\nRecall @ 0.1%')
            if ri == 2: ax.set_xlabel('Budget K')

    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', bbox_to_anchor=(0.5, -0.02), ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle('Budgeted Subset-Expert Library (BSEL+) vs. Monolithic Group-Dropout Across 3 Tree Backbones & 4 Corpora (α = 0.1%)', y=1.005, fontsize=10.5)
    fig.tight_layout(rect=[0, 0.03, 1, 0.99])
    save(fig, 'fig4_bsel_4corpora')


def fig5_ablation_and_sensitivity():
    abl = pd.read_csv(ROOT / 'results/v3/e3_bsel_ablation.csv.gz')
    sens = pd.read_csv(ROOT / 'results/v3/e3_bsel_sensitivity.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=300)

    # Panel A: Component ablation on CIC (where calibration saturation occurs) + 16-period mean
    ax = axes[0]
    vars_ = ['BSEL-AP', 'BSEL-RecOnly', 'BSEL-Rec+AP', 'BSEL-SpecOnly', 'BSEL-Rec+Spec', 'BSEL-Rec+Margin', 'BSEL-plus']
    vlbl = ['AP', 'Rec', 'Rec+AP', 'SpecOnly', 'Rec+Spec', 'Rec+Mar', 'BSEL+\n(Full)']
    sub = abl[(abl.alpha == 0.001) & (abl.K == 16)]
    x = np.arange(len(vars_))
    w = 0.25
    all_y = []
    for i, bb in enumerate(['ET', 'HGB', 'LGBM']):
        y = [sub[(sub.backbone == bb) & (sub.variant == v)].recall.mean() * 100 for v in vars_]
        all_y.extend(y)
        ax.bar(x + (i - 1) * w, y, w, label=bb, color=BB_COLS[bb], edgecolor='white', lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(vlbl, rotation=18, ha='right', fontsize=8.0)
    ax.set_ylabel('Mean Recall Across 16 Periods (%)')
    ax.set_title('(a) BSEL+ Component Ablation (K = 16, α = 0.1%)')
    ax.set_ylim(min(all_y) - 2.0, max(all_y) + 2.5)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(frameon=False, loc='lower right', ncol=3)

    # Panel B: 5x5 Sensitivity heatmap for ET (showing sharp jump from (0,0) to flat plateau)
    ax = axes[1]
    piv = sens[sens.backbone == 'ET'].pivot_table(index='g_margin', columns='g_spec', values='recall', aggfunc='mean') * 100
    vmin_, vmax_ = float(piv.values.min()) - 0.3, float(piv.values.max()) + 0.3
    im = ax.imshow(piv.values, cmap='YlGnBu', aspect='auto', vmin=vmin_, vmax=vmax_)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f'{v:.2f}' for v in piv.columns])
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f'{v:.2f}' for v in piv.index])
    ax.set_xlabel('Specificity Weight γ_spec')
    ax.set_ylabel('Positive-Margin Weight γ_margin')
    ax.set_title('(b) BSEL+ Hyperparameter Plateau (ET, 16-Period Recall %)')
    mid_ = 0.5 * (vmin_ + vmax_)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.values[i, j]
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    color='white' if val > mid_ else 'black', fontsize=8.0, fontweight='bold' if (i == 2 and j == 2) else 'normal')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Recall (%)')

    fig.tight_layout()
    save(fig, 'fig5_ablation_and_sensitivity')


def fig6_atom_and_attacks():
    at = pd.read_csv(ROOT / 'results/v3/e4_atom_audit.csv')
    e5 = pd.read_csv(ROOT / 'results/v3/e5_per_attack.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1), dpi=300)

    # Panel A: Discrete-Atom Mass & Max 1-ULP Flip across 4 backbones
    ax = axes[0]
    bbs = ['ET', 'HGB', 'LGBM', 'ResMLP']
    x = np.arange(len(bbs))
    w = 0.26
    s01 = at[at.alpha == 0.01]
    s001 = at[at.alpha == 0.001]
    ax.bar(x - w, [s01[s01.backbone == b].mean_ulp_flip.mean() * 100 for b in bbs], w, color='#4c78a8', label='Mean 1-ULP Flip (α=1%)')
    ax.bar(x, [s01[s01.backbone == b].max_ulp_flip.max() * 100 for b in bbs], w, color='#e45756', label='Worst-Case 1-ULP Flip (α=1%)')
    ax.bar(x + w, [s001[s001.backbone == b].max_ulp_flip.max() * 100 for b in bbs], w, color='#f58518', label='Worst-Case 1-ULP Flip (α=0.1%)')
    ax.set_yscale('symlog', linthresh=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(['ExtraTrees', 'HGB', 'LightGBM', 'ResMLP\n(GPU)'])
    ax.set_ylabel('Benign FPR Jump from −1 ULP (%) [symlog]')
    ax.set_title('(a) Discrete-Atom 1-ULP Fragility Across 4 Backbones')
    ax.set_ylim(0, 260)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(frameon=True, facecolor='white', framealpha=0.9, edgecolor='none', loc='upper right', fontsize=7.2)

    # Panel B: Per-attack recall on key challenging/stealthy attack families (LGBM, alpha=0.1%)
    ax = axes[1]
    fams = [
        ('CIC', 'DoS_attacks-Hulk', 'CIC:\nHulk'),
        ('CIC', 'DoS_attacks-GoldenEye', 'CIC:\nGoldenEye'),
        ('CIC', 'DoS_attacks-Slowloris', 'CIC:\nSlowloris'),
        ('CIC', 'Infilteration', 'CIC:\nInfiltr.'),
        ('ToN', 'password', 'ToN:\nPassword'),
        ('ToN', 'ddos', 'ToN:\nDDoS'),
        ('HIK', 'Bruteforce', 'HIK:\nBruteforce'),
        ('UNSW', 'Exploits', 'UNSW:\nExploits'),
    ]
    s5 = e5[(e5.alpha == 0.001) & (e5.backbone == 'LGBM')]
    x2 = np.arange(len(fams))
    w2 = 0.20
    for i, (m, col, lbl) in enumerate([('CORE', '#7f7f7f', 'CORE'), ('GD+MTC-Conf-15', '#9467bd', 'GD+MTC-Conf'),
                                       ('BSEL+(K=16)', '#d62728', 'BSEL+(16)'), ('ORACLE', '#222222', 'ORACLE')]):
        vals = [s5[(s5.corpus == c) & (s5.attack == a) & (s5.method == m)].recall.mean() * 100 for c, a, _ in fams]
        ax.bar(x2 + (i - 1.5) * w2, vals, w2, color=col, label=lbl, edgecolor='white', lw=0.3)
    ax.set_xticks(x2)
    ax.set_xticklabels([l for _, _, l in fams], fontsize=7.3)
    ax.set_ylabel('Test Recall @ α = 0.1% (%)')
    ax.set_title('(b) Granular Attack-Family Recall (LGBM, α = 0.1%)')
    ax.set_ylim(0, 108)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(frameon=False, loc='upper left', ncol=2, fontsize=7.3)

    fig.tight_layout()
    save(fig, 'fig6_atom_audit_and_per_attack')


def fig7_mnar_and_cross_period():
    cp = pd.read_csv(ROOT / 'results/v3/cross_period_transfer.csv')
    mn = pd.read_csv(ROOT / 'results/v3/e6_mnar_stress.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=300)

    # Panel A: Cross-Period Forward Temporal Transfer (UNSW4->5,6,7 and ToN3->4,5; LGBM alpha=1% FPR%)
    ax = axes[0]
    pairs = [('UNSW4', 'UNSW5', 'UNSW\n4→5'), ('UNSW4', 'UNSW6', 'UNSW\n4→6'), ('UNSW4', 'UNSW7', 'UNSW\n4→7'),
             ('ToN3', 'ToN4', 'ToN\n3→4'), ('ToN3', 'ToN5', 'ToN\n3→5 (Drift)'), ('CIC6', 'CIC7', 'CIC\n6→7')]
    sc = cp[(cp.alpha == 0.01) & (cp.backbone == 'LGBM')]
    x = np.arange(len(pairs))
    w = 0.20
    for i, (m, col, lbl) in enumerate([('GD+T0', '#7f7f7f', 'GD+T0'), ('GD+MTC-GBR', '#1f77b4', 'GD+MTC-GBR'),
                                       ('GD+MTC-Conf-15', '#2ca02c', 'GD+MTC-Conf'), ('BSEL+(K=16)', '#d62728', 'BSEL+(16)')]):
        vals = [sc[(sc.src == s) & (sc.tgt == t) & (sc.method == m)].fpr.mean() * 100 for s, t, _ in pairs]
        ax.bar(x + (i - 1.5) * w, vals, w, color=col, label=lbl, edgecolor='white', lw=0.4)
    ax.axhline(1.0, color='black', ls=':', lw=1.0, label='Target α = 1.0%')
    ax.axhline(3.0, color='#d62728', ls='--', lw=0.9, label='3α ceiling')
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, _, l in pairs], fontsize=7.6)
    ax.set_ylabel('Future-Period Test FPR (%) [log]')
    ax.set_title('(a) Cross-Period Forward Transfer Without Retraining (LGBM)')
    ax.set_ylim(0.3, 45)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(frameon=True, facecolor='white', framealpha=0.9, edgecolor='none', loc='upper right', ncol=2, fontsize=7.0)

    # Panel B: Benign Feature-Dependent MNAR Stress Test (Audit 3B, alpha=1%, p_high_ben = 0.3, 0.6, 0.8)
    ax = axes[1]
    bm = pd.read_csv(ROOT / 'results/v3/audit_3b_benign_mnar.csv')
    ps_ = [0.3, 0.6, 0.8]
    sm = bm[bm.alpha == 0.01]
    all_my = []
    for bb, col in [('ET', '#1f77b4'), ('LGBM', '#2ca02c'), ('ResMLP', '#9467bd')]:
        y_cf = [sm[(sm.backbone == bb) & (sm.p_high_ben == p) & (sm.method == 'GD+MTC-Conf-15')].recall.mean() * 100 for p in ps_]
        all_my.extend(y_cf)
        ax.plot(ps_, y_cf, '-o', color=col, lw=1.6, ms=5.5, label=f'{bb}: GD+MTC-Conf')
        if bb != 'ResMLP':
            y_bs = [sm[(sm.backbone == bb) & (sm.p_high_ben == p) & (sm.method == 'BSEL+(K=16)')].recall.mean() * 100 for p in ps_]
            all_my.extend(y_bs)
            ax.plot(ps_, y_bs, '--*', color=col, lw=1.6, ms=7, label=f'{bb}: BSEL+(16)')
    ax.set_xlabel('High-Packet Benign Group-Drop Prob. p_high (Low-Pkt = 0.10)')
    ax.set_ylabel('Test Recall under Benign MNAR (%) [FPR ≤ 1.35%]')
    ax.set_title('(b) Benign Feature-Dependent MNAR Stress Test (16-Period Mean)')
    ax.set_xticks(ps_)
    ax.set_ylim(min(all_my) - 3.0, max(all_my) + 2.5)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc='lower left', ncol=2, fontsize=7.2)

    fig.tight_layout()
    save(fig, 'fig7_mnar_and_cross_period')


def fig8_profiles_and_frontier_4bb():
    prof = pd.read_csv(ROOT / 'results/v3/profiles_raw.csv.gz')
    per = pd.read_csv(ROOT / 'results/v3/e1_period_table.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), dpi=300)

    # Panel A: Non-exchangeable simulated exporter profiles (H5, alpha=1%)
    ax = axes[0]
    pp = prof[prof.alpha == 0.01].groupby(['backbone', 'period', 'method'])[['fpr']].mean().reset_index()
    items = [('T0', 'GD+T0'), ('T_Emed', 'GD+E-Med'), ('MTC-GBR', 'GD+MTC-GBR'),
             ('MTC-Conf-15', 'GD+MTC-Conf'), ('T1-VM', 'GD+T1-VM'), ('BSEL-plus-16', 'BSEL+(16)')]
    x = np.arange(len(items))
    w = 0.36
    for i, (bb, col) in enumerate([('ET', '#1f77b4'), ('HGB', '#ff7f0e')]):
        vals = [pp[(pp.backbone == bb) & (pp.method == (f'GD_{bb}+{s}' if s.startswith(('T', 'MTC')) else f'{s}_{bb}'))].fpr.mean() * 100 for s, _ in items]
        ax.bar(x + (i - 0.5) * w, vals, w, label=f'{bb} Backbone', color=col, edgecolor='white')
    ax.axhline(1.0, color='#2ca02c', ls=':', lw=1.2, label='Target α = 1.0%')
    ax.axhline(3.0, color='#d62728', ls='--', lw=1.0, label='3α ceiling')
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in items], rotation=20, ha='right')
    ax.set_ylabel('Mean FPR on 8 Exporter Profiles (%) [log]')
    ax.set_title('(a) Non-Exchangeable Exporter Profiles (H5, α = 1%)')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(frameon=False, loc='upper right')

    # Panel B: 4-Backbone Zero-Shot Frontier across ALL 16 periods (alpha=0.1%)
    ax = axes[1]
    sub = per[per.alpha == 0.001]
    pts = [
        ('ET: GD+T0', 'GD_ET', 'T0', 1, '#1f77b4', 'x', (8, 8)),
        ('ET: GD+MTC-Conf (321KB, 0.09ms)', 'GD_ET', 'MTC-Conf-15', 1, '#1f77b4', '^', (10, -14)),
        ('ET: BSEL+(16, 4.2MB, <0.01ms)', 'BSEL-plus_ET', 'Exact', 16, '#1f77b4', '*', (14, -18)),
        ('HGB: GD+MTC-Conf (433KB, 0.09ms)', 'GD_HGB', 'MTC-Conf-15', 1, '#ff7f0e', '^', (10, 8)),
        ('HGB: BSEL+(16, 6.0MB, <0.01ms)', 'BSEL-plus_HGB', 'Exact', 16, '#ff7f0e', '*', (16, -4)),
        ('LGBM: GD+MTC-Conf (392KB, 0.09ms)', 'GD_LGBM', 'MTC-Conf-15', 1, '#2ca02c', '^', (10, -4)),
        ('LGBM: BSEL+(16, 5.3MB, <0.01ms)', 'BSEL-plus_LGBM', 'Exact', 16, '#2ca02c', '*', (14, 8)),
        ('ResMLP: GD+T0', 'GD_ResMLP', 'T0', 1, '#9467bd', 'x', (-45, -14)),
        ('ResMLP: GD+MTC-Conf (1.1MB, 0.09ms)', 'GD_ResMLP', 'MTC-Conf-15', 1, '#9467bd', '^', (10, -6)),
    ]
    xs_, ys_ = [], []
    for lbl, m, t, K, col, mk, off in pts:
        r = sub[(sub.method == m) & (sub.thr == t) & (sub.K == K)]
        xv = r.over3x.mean() * 100
        yv = r.recall.mean() * 100
        xs_.append(xv); ys_.append(yv)
        ax.scatter(xv, yv, color=col, marker=mk, s=95 if mk == '*' else 58, zorder=5)
        ax.annotate(lbl, (xv, yv), xytext=off, textcoords='offset points', fontsize=6.6, color=col,
                    arrowprops=dict(arrowstyle='-', color=col, lw=0.6, alpha=0.6))
    ax.set_xlabel('Templates Exceeding 3α FPR (%) [16 Periods, lower is safer]')
    ax.set_ylabel('Mean Recall Across 16 Periods (%) [higher is better]')
    ax.set_title('(b) 4-Backbone Zero-Shot Frontier (16 Periods, α = 0.1%)')
    ax.set_xlim(-1.0, max(xs_) + 6.0)
    ax.set_ylim(min(ys_) - 3.0, max(ys_) + 3.0)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    save(fig, 'fig8_profiles_and_frontier')


if __name__ == '__main__':
    fig1_bidirectional_collapse()
    fig2_mtc_conformal_4bb()
    fig3_severity_and_efficiency()
    fig4_bsel_4corpora()
    fig5_ablation_and_sensitivity()
    fig6_atom_and_attacks()
    fig7_mnar_and_cross_period()
    fig8_profiles_and_frontier_4bb()
    print('Generated all 8 v3 figures in', FIGDIR)
