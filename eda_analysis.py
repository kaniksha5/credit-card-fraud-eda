"""
Credit Card Fraud Detection - Exploratory Data Analysis
Author: Delta Syntax | KPRIET
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# ── Dark Theme Setup ──────────────────────────────────────────────────────────
DARK_BG    = '#0d1117'
PANEL_BG   = '#161b22'
ACCENT1    = '#58a6ff'   # blue
ACCENT2    = '#f78166'   # red/fraud
ACCENT3    = '#3fb950'   # green
ACCENT4    = '#d2a8ff'   # purple
ACCENT5    = '#ffa657'   # orange
TEXT_COL   = '#c9d1d9'
GRID_COL   = '#21262d'

plt.rcParams.update({
    'figure.facecolor':  DARK_BG,
    'axes.facecolor':    PANEL_BG,
    'axes.edgecolor':    GRID_COL,
    'axes.labelcolor':   TEXT_COL,
    'axes.titlecolor':   TEXT_COL,
    'xtick.color':       TEXT_COL,
    'ytick.color':       TEXT_COL,
    'text.color':        TEXT_COL,
    'grid.color':        GRID_COL,
    'grid.alpha':        0.5,
    'legend.facecolor':  PANEL_BG,
    'legend.edgecolor':  GRID_COL,
    'font.family':       'monospace',
})

FRAUD_PALETTE = {0: ACCENT1, 1: ACCENT2}

# ── Load Data ─────────────────────────────────────────────────────────────────
df = pd.read_csv('data/creditcard.csv')
fraud = df[df['Class'] == 1]
legit = df[df['Class'] == 0]
V_COLS = [c for c in df.columns if c.startswith('V')]

print("=" * 60)
print("  CREDIT CARD FRAUD EDA — SUMMARY")
print("=" * 60)
print(f"  Total transactions : {len(df):,}")
print(f"  Legitimate         : {len(legit):,}  ({len(legit)/len(df)*100:.2f}%)")
print(f"  Fraudulent         : {len(fraud):,}  ({len(fraud)/len(df)*100:.2f}%)")
print(f"  Features           : {len(V_COLS)} PCA components + Amount, Time, Hour")
print("=" * 60)


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 1 ▸ Class Distribution + Amount Distribution
# ═══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 6), facecolor=DARK_BG)
fig.suptitle('Credit Card Fraud Detection — Dataset Overview',
             fontsize=15, fontweight='bold', color=TEXT_COL, y=1.01)
gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

# 1a. Class imbalance donut
ax1 = fig.add_subplot(gs[0])
sizes  = [len(legit), len(fraud)]
colors = [ACCENT1, ACCENT2]
wedges, texts, autotexts = ax1.pie(
    sizes, colors=colors, autopct='%1.2f%%',
    startangle=90, pctdistance=0.75,
    wedgeprops=dict(width=0.55, edgecolor=DARK_BG, linewidth=2)
)
for at in autotexts:
    at.set(color=TEXT_COL, fontsize=10, fontweight='bold')
ax1.set_title('Class Distribution', fontsize=12, pad=12)
ax1.legend(['Legitimate', 'Fraudulent'], loc='lower center',
           bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9)

# 1b. Transaction Amount — log scale
ax2 = fig.add_subplot(gs[1])
ax2.hist(legit['Amount'].clip(upper=1000),  bins=60, color=ACCENT1,
         alpha=0.7, label='Legitimate', density=True)
ax2.hist(fraud['Amount'].clip(upper=1000),  bins=40, color=ACCENT2,
         alpha=0.8, label='Fraudulent', density=True)
ax2.set(title='Transaction Amount Distribution', xlabel='Amount (USD)',
        ylabel='Density')
ax2.legend(fontsize=9)
ax2.grid(True, ls='--', alpha=0.4)
ax2.set_yscale('log')

# 1c. Hourly transaction pattern
ax3 = fig.add_subplot(gs[2])
legit_h = legit['Hour'].value_counts().sort_index()
fraud_h = fraud['Hour'].value_counts().sort_index()
ax3.fill_between(legit_h.index, legit_h.values, alpha=0.35, color=ACCENT1)
ax3.plot(legit_h.index, legit_h.values, color=ACCENT1, lw=2, label='Legitimate')
ax3.fill_between(fraud_h.index, fraud_h.values * (len(legit)/len(fraud)),
                 alpha=0.35, color=ACCENT2)
ax3.plot(fraud_h.index, fraud_h.values * (len(legit)/len(fraud)),
         color=ACCENT2, lw=2, label='Fraud (scaled)')
ax3.set(title='Hourly Transaction Volume', xlabel='Hour of Day', ylabel='Count')
ax3.legend(fontsize=9)
ax3.grid(True, ls='--', alpha=0.4)

plt.tight_layout()
plt.savefig('plots/01_overview.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("  ✓ Plot 1: Overview saved")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 2 ▸ Statistical Summary Heatmap (mean comparison)
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=DARK_BG)
fig.suptitle('Feature Statistics: Legitimate vs Fraudulent Transactions',
             fontsize=14, fontweight='bold', color=TEXT_COL)

# Mean difference
means = pd.DataFrame({
    'Legitimate': legit[V_COLS].mean(),
    'Fraudulent': fraud[V_COLS].mean()
})
diff = (means['Fraudulent'] - means['Legitimate']).to_frame('Mean Diff')
sns.heatmap(diff, ax=axes[0], cmap='RdBu_r', center=0,
            annot=True, fmt='.2f', linewidths=0.5,
            cbar_kws={'shrink': 0.8},
            annot_kws={'size': 8, 'color': TEXT_COL})
axes[0].set_title('Mean Difference (Fraud − Legit)', fontsize=11)
axes[0].tick_params(axis='y', labelsize=8)

# Std comparison
stds = pd.DataFrame({
    'Legitimate': legit[V_COLS].std(),
    'Fraudulent': fraud[V_COLS].std()
})
stds_ratio = (stds['Fraudulent'] / stds['Legitimate']).to_frame('Std Ratio')
sns.heatmap(stds_ratio, ax=axes[1], cmap='YlOrRd',
            annot=True, fmt='.2f', linewidths=0.5,
            cbar_kws={'shrink': 0.8},
            annot_kws={'size': 8, 'color': 'black'})
axes[1].set_title('Std Dev Ratio (Fraud / Legit)', fontsize=11)
axes[1].tick_params(axis='y', labelsize=8)

plt.tight_layout()
plt.savefig('plots/02_feature_stats.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("  ✓ Plot 2: Feature statistics saved")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 3 ▸ Correlation Heatmap
# ═══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 11), facecolor=DARK_BG)
corr = df[V_COLS + ['Amount', 'Class']].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax, cmap='coolwarm', center=0,
            vmin=-1, vmax=1, annot=False, linewidths=0.3,
            cbar_kws={'shrink': 0.8, 'label': 'Pearson r'})
ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('plots/03_correlation.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("  ✓ Plot 3: Correlation heatmap saved")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 4 ▸ Top Discriminative Features (violin plots)
# ═══════════════════════════════════════════════════════════════════════════════
corr_with_class = df[V_COLS + ['Amount']].corrwith(df['Class']).abs().sort_values(ascending=False)
top_features = corr_with_class.head(8).index.tolist()

fig, axes = plt.subplots(2, 4, figsize=(18, 8), facecolor=DARK_BG)
fig.suptitle('Top 8 Discriminative Features — Violin Plot (Fraud vs Legit)',
             fontsize=13, fontweight='bold', color=TEXT_COL)

for i, feat in enumerate(top_features):
    ax = axes[i // 4][i % 4]
    plot_data = pd.DataFrame({
        'value': pd.concat([
            legit[feat].clip(*legit[feat].quantile([0.01, 0.99])),
            fraud[feat].clip(*fraud[feat].quantile([0.01, 0.99]))
        ]),
        'Class': ['Legit'] * len(legit) + ['Fraud'] * len(fraud)
    })
    sns.violinplot(data=plot_data, x='Class', y='value', ax=ax,
                   palette={'Legit': ACCENT1, 'Fraud': ACCENT2},
                   inner='quartile', cut=0)
    ax.set_title(f'{feat}\n(|r|={corr_with_class[feat]:.3f})', fontsize=9)
    ax.set_xlabel('')
    ax.grid(True, ls='--', alpha=0.3)

plt.tight_layout()
plt.savefig('plots/04_violin_features.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("  ✓ Plot 4: Violin plots saved")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 5 ▸ PCA 2D Scatter
# ═══════════════════════════════════════════════════════════════════════════════
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[V_COLS + ['Amount']])
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=DARK_BG)
fig.suptitle('PCA 2D Projection — Transaction Clustering',
             fontsize=14, fontweight='bold', color=TEXT_COL)

for ax, sample_size, title in zip(
    axes,
    [None, None],
    ['Full Dataset', 'Zoomed (±10 range)']
):
    idx_l = np.where(df['Class'] == 0)[0]
    idx_f = np.where(df['Class'] == 1)[0]
    ax.scatter(X_pca[idx_l, 0], X_pca[idx_l, 1], c=ACCENT1,
               alpha=0.2, s=6, label=f'Legit ({len(idx_l):,})')
    ax.scatter(X_pca[idx_f, 0], X_pca[idx_f, 1], c=ACCENT2,
               alpha=0.9, s=18, label=f'Fraud ({len(idx_f):,})', zorder=5)
    ax.set(title=title, xlabel=f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)',
           ylabel=f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)')
    ax.legend(fontsize=9, markerscale=2)
    ax.grid(True, ls='--', alpha=0.3)

axes[1].set_xlim(-10, 10)
axes[1].set_ylim(-10, 10)

plt.tight_layout()
plt.savefig('plots/05_pca_scatter.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("  ✓ Plot 5: PCA scatter saved")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 6 ▸ Amount Analysis (box + KDE)
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor=DARK_BG)
fig.suptitle('Transaction Amount Deep Dive', fontsize=13,
             fontweight='bold', color=TEXT_COL)

# Box plot
bp_data = [legit['Amount'].clip(0, 500), fraud['Amount'].clip(0, 500)]
bp = axes[0].boxplot(bp_data, patch_artist=True, notch=True,
                      medianprops=dict(color='white', lw=2))
bp['boxes'][0].set_facecolor(ACCENT1 + '80')
bp['boxes'][1].set_facecolor(ACCENT2 + '80')
for w in bp['whiskers'] + bp['caps'] + bp['fliers']:
    w.set_color(TEXT_COL)
axes[0].set_xticklabels(['Legitimate', 'Fraudulent'])
axes[0].set(title='Amount Distribution\n(clipped at $500)', ylabel='USD')
axes[0].grid(True, ls='--', alpha=0.3)

# KDE
from scipy.stats import gaussian_kde
for data, color, label in [
    (legit['Amount'].clip(0, 500), ACCENT1, 'Legitimate'),
    (fraud['Amount'].clip(0, 500), ACCENT2, 'Fraudulent')
]:
    kde = gaussian_kde(data, bw_method=0.3)
    x = np.linspace(0, 500, 300)
    axes[1].fill_between(x, kde(x), alpha=0.3, color=color)
    axes[1].plot(x, kde(x), color=color, lw=2, label=label)
axes[1].set(title='KDE: Amount (0–$500)', xlabel='Amount (USD)', ylabel='Density')
axes[1].legend(fontsize=9)
axes[1].grid(True, ls='--', alpha=0.3)

# Amount bracket breakdown
bins = [0, 10, 50, 100, 500, 1000, np.inf]
labels = ['<$10', '$10-50', '$50-100', '$100-500', '$500-1K', '>$1K']
legit['bracket']  = pd.cut(legit['Amount'],  bins=bins, labels=labels)
fraud['bracket']  = pd.cut(fraud['Amount'],  bins=bins, labels=labels)
lc = legit['bracket'].value_counts().reindex(labels, fill_value=0)
fc = fraud['bracket'].value_counts().reindex(labels, fill_value=0)
x   = np.arange(len(labels))
w   = 0.35
axes[2].bar(x - w/2, lc.values / lc.sum() * 100, w, color=ACCENT1, alpha=0.85, label='Legit %')
axes[2].bar(x + w/2, fc.values / fc.sum() * 100, w, color=ACCENT2, alpha=0.85, label='Fraud %')
axes[2].set_xticks(x)
axes[2].set_xticklabels(labels, rotation=30, fontsize=8)
axes[2].set(title='Amount Bracket Share (%)', ylabel='% of class')
axes[2].legend(fontsize=9)
axes[2].grid(True, ls='--', alpha=0.3)

plt.tight_layout()
plt.savefig('plots/06_amount_analysis.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("  ✓ Plot 6: Amount analysis saved")


# ═══════════════════════════════════════════════════════════════════════════════
# PLOT 7 ▸ Key Insights Summary Card
# ═══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(14, 7), facecolor=DARK_BG)
ax = fig.add_subplot(111)
ax.set_facecolor(DARK_BG)
ax.axis('off')

# Stats
fraud_rate   = len(fraud) / len(df) * 100
avg_fraud_amt = fraud['Amount'].mean()
avg_legit_amt = legit['Amount'].mean()
top_feat      = top_features[0]
peak_fraud_hr = fraud['Hour'].value_counts().idxmax()

insights = [
    ("Dataset Size",        f"{len(df):,} transactions"),
    ("Fraud Rate",          f"{fraud_rate:.2f}% ({len(fraud):,} cases)"),
    ("Avg Fraud Amount",    f"${avg_fraud_amt:.2f}"),
    ("Avg Legit Amount",    f"${avg_legit_amt:.2f}"),
    ("Top Fraud Indicator", f"{top_feat} (|r|={corr_with_class[top_feat]:.3f})"),
    ("Peak Fraud Hour",     f"{peak_fraud_hr}:00 — {peak_fraud_hr+1}:00"),
    ("Class Imbalance",     f"1:{int(len(legit)/len(fraud))} (Fraud:Legit)"),
    ("PCA Variance",        f"PC1={pca.explained_variance_ratio_[0]*100:.1f}%, PC2={pca.explained_variance_ratio_[1]*100:.1f}%"),
]

title_txt = "KEY INSIGHTS"
ax.text(0.5, 0.96, title_txt, transform=ax.transAxes,
        ha='center', va='top', fontsize=18, fontweight='bold',
        color=ACCENT1, fontfamily='monospace')
ax.axhline(y=0.90, color=ACCENT1, lw=1.5, xmin=0.1, xmax=0.9, alpha=0.5)

colors_cycle = [ACCENT1, ACCENT3, ACCENT5, ACCENT4, ACCENT2, ACCENT1, ACCENT3, ACCENT5]
for i, (label, value) in enumerate(insights):
    row = i // 2
    col = i % 2
    x = 0.05 + col * 0.50
    y = 0.82 - row * 0.17
    ax.text(x, y, f"▸ {label}", transform=ax.transAxes,
            fontsize=10, color=TEXT_COL, va='top', fontfamily='monospace')
    ax.text(x + 0.01, y - 0.065, value, transform=ax.transAxes,
            fontsize=13, fontweight='bold', color=colors_cycle[i],
            va='top', fontfamily='monospace')

ax.text(0.5, 0.04,
        "EDA by Delta Syntax | KPRIET | Credit Card Fraud Detection",
        transform=ax.transAxes, ha='center', fontsize=9,
        color=GRID_COL, style='italic')

plt.savefig('plots/07_insights.png', dpi=150, bbox_inches='tight',
            facecolor=DARK_BG)
plt.close()
print("  ✓ Plot 7: Insights card saved")
print("\n  All plots generated successfully!")
