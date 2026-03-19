#!/usr/bin/env python3
"""
Auto-extracted from 01_Digital_Orientation_Panel_Analysis.ipynb
Run: python3 scripts/01_digital_orientation.py
"""
import matplotlib
matplotlib.use('Agg')


import sys
import os
import warnings
warnings.filterwarnings('ignore')

# Core
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Statistics & ML
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import statsmodels.api as sm
import statsmodels.formula.api as smf

# Utils – project helpers
sys.path.insert(0, '.')
from utils.plotting import (
    set_style, save_chart, save_interactive, get_plotly_template,
    PALETTE, CATEGORICAL_COLORS, SINGLE, WIDE, TALL, DASHBOARD,
    SEQUENTIAL_PALETTE, DIVERGING_PALETTE,
)
from utils.data_utils import missing_summary, detect_outliers_iqr, winsorize_column

set_style()
print("All libraries loaded successfully.")


# Load data
df = pd.read_csv("panel_model_ready.csv")
print(f"Shape: {df.shape}")
print(f"\nColumn dtypes:\n{df.dtypes}")
df.head()


# ── 3.1  Panel structure validation ──────────────────────────────────
n_tickers = df['ticker'].nunique()
n_years   = df['year'].nunique()
year_range = (df['year'].min(), df['year'].max())

print(f"Unique tickers : {n_tickers}")
print(f"Unique years   : {n_years}  ({year_range[0]}–{year_range[1]})")
print(f"Expected rows (balanced): {n_tickers * n_years}")
print(f"Actual rows              : {len(df)}")
print(f"Panel is {'balanced' if len(df) == n_tickers * n_years else 'unbalanced'}.")

# Check for gaps per ticker
obs_per_ticker = df.groupby('ticker')['year'].count()
print(f"\nObs per ticker – min: {obs_per_ticker.min()}, max: {obs_per_ticker.max()}, "
      f"median: {obs_per_ticker.median()}")

obs_per_year = df.groupby('year')['ticker'].count()
print(f"\nObs per year:\n{obs_per_year.to_string()}")


# ── 3.2  ISIC-2 industry mapping ─────────────────────────────────────
ISIC2_MAP = {
    10: "Food Products",
    20: "Chemicals",
    21: "Pharmaceuticals",
    26: "Electronics",
    27: "Electrical Equipment",
    28: "Machinery",
    29: "Motor Vehicles",
    30: "Other Transport",
    46: "Wholesale Trade",
    58: "Publishing",
    61: "Telecommunications",
    62: "IT / Software",
    63: "Information Services",
    72: "R&D / Scientific",
}

df['industry'] = df['isic2'].map(ISIC2_MAP).fillna("Other")
print("Industry distribution:")
print(df['industry'].value_counts().to_string())


# ── 3.3  Composite Digital Orientation Index ─────────────────────────
# Normalize each component to [0, 1] then take weighted average
scaler = MinMaxScaler()

cols_to_norm = ['kindermann_total_score', 'dt_intensity_winz', 'finbert_compound']
for col in cols_to_norm:
    normed = scaler.fit_transform(df[[col]])
    df[f'{col}_norm'] = normed

df['digital_orientation_index'] = (
    0.4 * df['kindermann_total_score_norm'] +
    0.4 * df['dt_intensity_winz_norm'] +
    0.2 * df['finbert_compound_norm']
)

print("Digital Orientation Index — descriptive stats:")
print(df['digital_orientation_index'].describe().round(4))


# ── 3.4  Year-over-year changes & lagged variables ───────────────────
df = df.sort_values(['ticker', 'year'])

df['delta_kindermann'] = df.groupby('ticker')['kindermann_total_score'].diff()
df['delta_roa']        = df.groupby('ticker')['roa'].diff()

df['kindermann_lag1']   = df.groupby('ticker')['kindermann_total_score'].shift(1)
df['dt_intensity_lag1'] = df.groupby('ticker')['dt_intensity_winz'].shift(1)

print("Lagged / differenced columns created.")
print(df[['ticker', 'year', 'kindermann_total_score', 'kindermann_lag1',
           'delta_kindermann', 'roa', 'delta_roa']].head(14))


# ── 3.5  Digital orientation quartiles (per year) ────────────────────
df['doi_quartile'] = df.groupby('year')['digital_orientation_index'].transform(
    lambda x: pd.qcut(x, 4, labels=['Q1 (Low)', 'Q2', 'Q3', 'Q4 (High)'])
)
print("Quartile distribution (all years):")
print(df['doi_quartile'].value_counts().sort_index())


# ── 3.6  Missing data summary ────────────────────────────────────────
ms = missing_summary(df)
if len(ms) == 0:
    print("No missing values detected.")
else:
    print(ms.to_string())


# ── 4.1  Descriptive statistics ──────────────────────────────────────
key_cols = [
    'kindermann_total_score', 'tech_scope_score', 'capabilities_score',
    'ecosystem_score', 'architecture_score',
    'dt_intensity_winz', 'finbert_compound', 'digital_orientation_index',
    'roa', 'ebitda_margin', 'revenue_growth',
]
df[key_cols].describe().round(4).T


fig, axes = plt.subplots(1, 3, figsize=WIDE)

sns.histplot(df['kindermann_total_score'], kde=True, ax=axes[0], color=PALETTE['primary'])
axes[0].set_title('Kindermann Total Score')
axes[0].set_xlabel('Score')
axes[0].set_ylabel('Frequency')

sns.histplot(df['dt_intensity_winz'], kde=True, ax=axes[1], color=PALETTE['secondary'])
axes[1].set_title('DT Intensity (winsorized)')
axes[1].set_xlabel('Intensity')
axes[1].set_ylabel('Frequency')

sns.histplot(df['digital_orientation_index'], kde=True, ax=axes[2], color=PALETTE['success'])
axes[2].set_title('Digital Orientation Index')
axes[2].set_xlabel('Index')
axes[2].set_ylabel('Frequency')

fig.suptitle('Distributions of Key Digital Orientation Metrics', fontsize=15, fontweight='bold', y=1.02)
fig.tight_layout()
save_chart(fig, "eda_distributions")
plt.show()


yearly = df.groupby('year')[['kindermann_total_score', 'dt_intensity_winz',
                              'digital_orientation_index']].mean()

fig, ax = plt.subplots(figsize=SINGLE)
for col, color, label in zip(
    ['kindermann_total_score', 'dt_intensity_winz', 'digital_orientation_index'],
    [PALETTE['primary'], PALETTE['secondary'], PALETTE['success']],
    ['Kindermann Total', 'DT Intensity (winz)', 'Digital Orientation Index']
):
    ax.plot(yearly.index, yearly[col], marker='o', color=color, label=label, linewidth=2)

ax.set_title('Average Digital Orientation Metrics by Year (2018–2024)')
ax.set_xlabel('Year')
ax.set_ylabel('Mean Score')
ax.legend()
fig.tight_layout()
save_chart(fig, "eda_yearly_trends")
plt.show()


fig, ax = plt.subplots(figsize=SINGLE)
order = sorted(df['digital_disruption_label'].dropna().unique())
sns.boxplot(data=df, x='digital_disruption_label', y='digital_orientation_index',
            order=order, palette=CATEGORICAL_COLORS, ax=ax)
ax.set_title('Digital Orientation Index by Disruption Category')
ax.set_xlabel('Digital Disruption Label')
ax.set_ylabel('Digital Orientation Index')
fig.tight_layout()
save_chart(fig, "eda_doi_by_disruption")
plt.show()


corr_cols = ['roa', 'ebitda_margin', 'revenue_growth',
             'kindermann_total_score', 'dt_intensity_winz', 'finbert_compound',
             'tech_scope_score', 'capabilities_score', 'ecosystem_score',
             'architecture_score']
corr = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=DIVERGING_PALETTE,
            center=0, linewidths=0.5, ax=ax, square=True,
            cbar_kws={"shrink": 0.8, "label": "Pearson r"})
ax.set_title('Correlation Heatmap — Financial & Digital Orientation Metrics')
fig.tight_layout()
save_chart(fig, "chart01_correlation_heatmap")
plt.show()


avg_score = df.groupby('ticker')['kindermann_total_score'].mean().sort_values()
bottom5 = avg_score.head(5).index.tolist()
top5    = avg_score.tail(5).index.tolist()

fig, axes = plt.subplots(2, 5, figsize=(20, 8), sharey=True)

for i, ticker in enumerate(top5):
    ax = axes[0, i]
    sub = df[df['ticker'] == ticker].sort_values('year')
    ax.plot(sub['year'], sub['kindermann_total_score'], marker='o',
            color=PALETTE['primary'], linewidth=2)
    ax.set_title(ticker, fontsize=11)
    ax.set_xlabel('Year')
    if i == 0:
        ax.set_ylabel('Kindermann Score')
    ax.tick_params(axis='x', rotation=45)

for i, ticker in enumerate(bottom5):
    ax = axes[1, i]
    sub = df[df['ticker'] == ticker].sort_values('year')
    ax.plot(sub['year'], sub['kindermann_total_score'], marker='o',
            color=PALETTE['danger'], linewidth=2)
    ax.set_title(ticker, fontsize=11)
    ax.set_xlabel('Year')
    if i == 0:
        ax.set_ylabel('Kindermann Score')
    ax.tick_params(axis='x', rotation=45)

fig.suptitle('Kindermann Total Score Trajectories — Top 5 (blue) vs Bottom 5 (red)',
             fontsize=15, fontweight='bold', y=1.02)
fig.tight_layout()
save_chart(fig, "chart02_top_bottom_trajectories")
plt.show()


sub_scores = ['tech_scope_score', 'capabilities_score',
              'ecosystem_score', 'architecture_score']
order = sorted(df['digital_disruption_label'].dropna().unique())

melted = df.melt(id_vars='digital_disruption_label', value_vars=sub_scores,
                 var_name='Sub-Score', value_name='Value')
melted['Sub-Score'] = melted['Sub-Score'].str.replace('_score', '').str.replace('_', ' ').str.title()

fig, ax = plt.subplots(figsize=WIDE)
sns.barplot(data=melted, x='digital_disruption_label', y='Value',
            hue='Sub-Score', order=order, palette=CATEGORICAL_COLORS[:4],
            ci=95, ax=ax)
ax.set_title('Mean Kindermann Sub-Scores by Digital Disruption Category')
ax.set_xlabel('Digital Disruption Label')
ax.set_ylabel('Mean Score')
ax.legend(title='Sub-Score', bbox_to_anchor=(1.02, 1), loc='upper left')
fig.tight_layout()
save_chart(fig, "chart03_subscores_by_disruption")
plt.show()


plot_df = df.dropna(subset=['digital_orientation_index', 'roa', 'digital_disruption_label'])

g = sns.lmplot(data=plot_df, x='digital_orientation_index', y='roa',
               hue='digital_disruption_label', height=7, aspect=1.3,
               scatter_kws={'alpha': 0.6, 's': 40}, palette=CATEGORICAL_COLORS,
               legend=True)
g.set_xlabels('Digital Orientation Index')
g.set_ylabels('ROA')
g.figure.suptitle('Digital Orientation Index vs ROA by Disruption Category',
                  fontsize=15, fontweight='bold', y=1.02)
g.figure.tight_layout()
save_chart(g.figure, "chart04_doi_vs_roa_scatter")
plt.show()


sub_scores = ['tech_scope_score', 'capabilities_score',
              'ecosystem_score', 'architecture_score']
labels = ['Tech Scope', 'Capabilities', 'Ecosystem', 'Architecture']
categories = sorted(df['digital_disruption_label'].dropna().unique())

fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
angles += angles[:1]  # close the polygon

for idx, cat in enumerate(categories):
    values = df[df['digital_disruption_label'] == cat][sub_scores].mean().tolist()
    values += values[:1]
    ax.plot(angles, values, 'o-', linewidth=2, label=cat,
            color=CATEGORICAL_COLORS[idx])
    ax.fill(angles, values, alpha=0.1, color=CATEGORICAL_COLORS[idx])

ax.set_thetagrids(np.degrees(angles[:-1]), labels)
ax.set_title('Kindermann Sub-Score Profiles by Disruption Category',
             fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), title='Disruption')
fig.tight_layout()
save_chart(fig, "chart05_radar_subscores")
plt.show()


fig, ax = plt.subplots(figsize=WIDE)
sns.boxplot(data=df, x='year', y='dt_intensity_winz', palette='Blues', ax=ax)
ax.set_title('Distribution of DT Intensity (Winsorized) by Year')
ax.set_xlabel('Year')
ax.set_ylabel('DT Intensity (winsorized)')
fig.tight_layout()
save_chart(fig, "chart06_dt_intensity_by_year")
plt.show()


categories = sorted(df['digital_disruption_label'].dropna().unique())
pos_means = [df[df['digital_disruption_label'] == c]['finbert_pos'].mean() for c in categories]
neg_means = [-df[df['digital_disruption_label'] == c]['finbert_neg'].mean() for c in categories]

fig, ax = plt.subplots(figsize=SINGLE)
y_pos = range(len(categories))

ax.barh(y_pos, pos_means, color=PALETTE['success'], label='Positive Sentiment', height=0.6)
ax.barh(y_pos, neg_means, color=PALETTE['danger'], label='Negative Sentiment', height=0.6)

ax.set_yticks(y_pos)
ax.set_yticklabels(categories)
ax.set_xlabel('Mean Sentiment Proportion')
ax.set_title('FinBERT Positive vs Negative Sentiment by Disruption Category')
ax.axvline(0, color='black', linewidth=0.8)
ax.legend()
fig.tight_layout()
save_chart(fig, "chart07_diverging_sentiment")
plt.show()


template = get_plotly_template()

bubble_df = df.dropna(subset=['firm_size', 'roa', 'kindermann_total_score',
                               'digital_disruption_label'])

fig8 = px.scatter(
    bubble_df, x='firm_size', y='roa',
    size='kindermann_total_score',
    color='digital_disruption_label',
    hover_data=['ticker', 'year'],
    title='Firm Size vs ROA — Bubble Size = Kindermann Score',
    labels={'firm_size': 'Firm Size (log assets)', 'roa': 'ROA',
            'digital_disruption_label': 'Disruption'},
    opacity=0.7,
    size_max=25,
)
fig8.update_layout(**template)
save_interactive(fig8, "chart08_bubble_size_roa")
fig8.show()


anim_df = df.dropna(subset=['digital_orientation_index', 'roa', 'firm_size',
                              'digital_disruption_label']).copy()
anim_df['year'] = anim_df['year'].astype(int)

fig9 = px.scatter(
    anim_df, x='digital_orientation_index', y='roa',
    animation_frame='year',
    color='digital_disruption_label',
    size='firm_size',
    hover_data=['ticker'],
    title='Digital Orientation vs ROA — Animated by Year',
    labels={'digital_orientation_index': 'Digital Orientation Index',
            'roa': 'ROA',
            'digital_disruption_label': 'Disruption'},
    size_max=20,
    opacity=0.7,
    range_x=[anim_df['digital_orientation_index'].min() - 0.05,
             anim_df['digital_orientation_index'].max() + 0.05],
    range_y=[anim_df['roa'].quantile(0.01) - 0.02,
             anim_df['roa'].quantile(0.99) + 0.02],
)
fig9.update_layout(**template)
save_interactive(fig9, "chart09_animated_doi_roa")
fig9.show()


cluster_cols = ['tech_scope_score', 'capabilities_score',
                'ecosystem_score', 'architecture_score']
cluster_df = df[cluster_cols].dropna()

# Standardize
X = StandardScaler().fit_transform(cluster_df)

# K-Means
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X)

# PCA → 2D
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)

fig, ax = plt.subplots(figsize=SINGLE)
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters,
                     cmap='viridis', alpha=0.6, s=30, edgecolors='w', linewidth=0.3)
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
ax.set_title('K-Means Clusters (k=4) on Kindermann Sub-Scores — PCA Projection')
legend1 = ax.legend(*scatter.legend_elements(), title="Cluster", loc='best')
ax.add_artist(legend1)
fig.tight_layout()
save_chart(fig, "chart10_pca_clusters")
plt.show()

print(f"Explained variance (PC1 + PC2): {pca.explained_variance_ratio_.sum():.1%}")
print(f"Cluster sizes: {np.bincount(clusters)}")


# Pivot and sort
pivot = df.pivot_table(index='ticker', columns='year',
                       values='digital_orientation_index', aggfunc='mean')
ticker_order = pivot.mean(axis=1).sort_values(ascending=True).index
pivot = pivot.loc[ticker_order]

fig, ax = plt.subplots(figsize=(12, max(18, len(ticker_order) * 0.22)))
sns.heatmap(pivot, cmap=SEQUENTIAL_PALETTE, linewidths=0.3, linecolor='white',
            ax=ax, cbar_kws={"shrink": 0.5, "label": "Digital Orientation Index"})
ax.set_title('Digital Orientation Index — Firm × Year Panel Heatmap', fontsize=14, fontweight='bold')
ax.set_xlabel('Year')
ax.set_ylabel('Ticker')
ax.tick_params(axis='y', labelsize=7)
fig.tight_layout()
save_chart(fig, "chart11_panel_heatmap")
plt.show()


# Prepare regression dataset (drop missing)
reg_cols = ['roa', 'kindermann_total_score', 'firm_size', 'leverage',
            'capital_intensity', 'ticker', 'year']
reg_df = df[reg_cols].dropna()

# Fixed-effects via entity dummies (LSDV)
formula = 'roa ~ kindermann_total_score + firm_size + leverage + capital_intensity + C(ticker)'
model = smf.ols(formula, data=reg_df).fit(cov_type='HC1')

# Print summary — suppress dummy coefficients for readability
print("=" * 70)
print("PANEL REGRESSION: ROA ~ Kindermann + Controls + Firm FE")
print("=" * 70)
print(f"N obs        : {int(model.nobs)}")
print(f"R-squared    : {model.rsquared:.4f}")
print(f"Adj R-squared: {model.rsquared_adj:.4f}")
print(f"F-statistic  : {model.fvalue:.2f}  (p = {model.f_pvalue:.4e})")
print()

# Show only non-dummy coefficients
params = model.params
pvals  = model.pvalues
se     = model.bse

main_vars = ['Intercept', 'kindermann_total_score', 'firm_size', 'leverage', 'capital_intensity']
summary_rows = []
for v in main_vars:
    if v in params.index:
        stars = '***' if pvals[v] < 0.01 else '**' if pvals[v] < 0.05 else '*' if pvals[v] < 0.1 else ''
        summary_rows.append({
            'Variable': v,
            'Coeff': f"{params[v]:.6f}",
            'Std Err': f"{se[v]:.6f}",
            'p-value': f"{pvals[v]:.4f}",
            'Sig': stars,
        })
print(pd.DataFrame(summary_rows).to_string(index=False))
print()
print(f"Number of entity (ticker) dummies: {sum(1 for k in params.index if 'ticker' in k)}")


# Lead-lag correlation
lag_df = df[['roa', 'kindermann_lag1', 'dt_intensity_lag1']].dropna()

corr_k = lag_df['roa'].corr(lag_df['kindermann_lag1'])
corr_d = lag_df['roa'].corr(lag_df['dt_intensity_lag1'])

print("Lead-Lag Correlations (lagged predictor → current ROA):")
print(f"  Kindermann(t-1) ↔ ROA(t) : r = {corr_k:.4f}")
print(f"  DT Intensity(t-1) ↔ ROA(t): r = {corr_d:.4f}")

# Simple OLS: ROA ~ kindermann_lag1 + controls
lag_reg_df = df[['roa', 'kindermann_lag1', 'firm_size', 'leverage',
                  'capital_intensity', 'ticker']].dropna()
formula_lag = 'roa ~ kindermann_lag1 + firm_size + leverage + capital_intensity + C(ticker)'
model_lag = smf.ols(formula_lag, data=lag_reg_df).fit(cov_type='HC1')

print(f"\nLagged regression — Kindermann(t-1) → ROA(t):")
print(f"  Coeff: {model_lag.params.get('kindermann_lag1', float('nan')):.6f}")
print(f"  p-val: {model_lag.pvalues.get('kindermann_lag1', float('nan')):.4f}")
print(f"  R²   : {model_lag.rsquared:.4f}")
print(f"  N obs : {int(model_lag.nobs)}")

