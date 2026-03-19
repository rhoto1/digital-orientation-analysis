# Digital Orientation Panel Analysis

> Investigating the relationship between digital transformation and financial performance across S&P 500 firms (2018–2024)

![Digital Orientation vs ROA](outputs/charts/chart04_doi_vs_roa_scatter.png)

## Overview

This project analyzes how digital orientation — measured through textual analysis of MD&A filings, FinBERT sentiment scores, and Kindermann digital transformation frameworks — relates to firm financial performance (ROA, EBITDA margin, revenue growth) using panel econometric methods.

## Key Findings

- **Digital Orientation Index** positively correlates with ROA across disruption categories
- Firms with higher Kindermann total scores consistently outperform peers
- FinBERT sentiment analysis reveals a gap between "digital talk" and actual digital intensity
- K-means clustering identifies 4 distinct digital orientation archetypes among S&P 500 firms
- The digital divide between high and low-orientation firms has widened since 2018

## Methodology: CRISP-DM Framework

| Phase | Description |
|-------|-------------|
| **Business Understanding** | Investigate whether digital transformation investment translates to measurable financial performance improvements |
| **Data Understanding** | Panel dataset of 92 firms × 7 years (625 observations), 35 features including Kindermann sub-scores, FinBERT sentiment, ISIC industry codes |
| **Data Preparation** | Composite Digital Orientation Index (weighted: Kindermann 40%, DT Intensity 40%, FinBERT 20%), lagged variables, YoY deltas, quartile binning |
| **Modeling** | Fixed-effects panel regression (LSDV with HC1 robust errors), K-means clustering, PCA dimensionality reduction |
| **Evaluation** | Statistical significance testing, lead-lag analysis, cluster validation |
| **Deployment** | Interactive Plotly dashboards, exportable chart gallery, reproducible Python pipeline |

## Visualizations

### Correlation Heatmap
![Correlation Matrix](outputs/charts/chart01_correlation_heatmap.png)

### Kindermann Sub-Scores by Disruption Category
![Sub-Scores](outputs/charts/chart03_subscores_by_disruption.png)

### Digital Orientation vs Financial Performance
![DOI vs ROA](outputs/charts/chart04_doi_vs_roa_scatter.png)

### Radar Chart: Digital Profiles
![Radar](outputs/charts/chart05_radar_subscores.png)

### DT Intensity Trends (2018-2024)
![DT Intensity](outputs/charts/chart06_dt_intensity_by_year.png)

### PCA Cluster Analysis
![Clusters](outputs/charts/chart10_pca_clusters.png)

### Panel Heatmap: Ticker × Year
![Panel Heatmap](outputs/charts/chart11_panel_heatmap.png)

## Project Structure

```
digital-orientation-analysis/
├── 01_Digital_Orientation_Panel_Analysis.ipynb   # Main analysis notebook
├── scripts/
│   └── 01_digital_orientation.py                 # Standalone pipeline script
├── data/
│   └── panel_model_ready.csv                     # Panel dataset (625 × 35)
├── utils/
│   ├── __init__.py
│   ├── plotting.py                               # Shared visualization theme
│   └── data_utils.py                             # Data engineering utilities
├── outputs/
│   ├── charts/                                   # Static visualizations (PNG)
│   └── interactive/                              # Interactive Plotly (HTML)
├── requirements.txt
└── README.md
```

## Tech Stack

`Python` `Pandas` `NumPy` `Matplotlib` `Seaborn` `Plotly` `Statsmodels` `Scikit-learn` `FinBERT` `Panel Econometrics`

## Getting Started

```bash
git clone https://github.com/rhoto1/digital-orientation-analysis.git
cd digital-orientation-analysis
pip install -r requirements.txt
jupyter notebook 01_Digital_Orientation_Panel_Analysis.ipynb
```

## License

MIT

---

*Part of [Rufaro Hoto's Business Analyst Portfolio](https://rufarohotoanalystportfolio.vercel.app)*
