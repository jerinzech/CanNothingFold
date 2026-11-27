# Can Nothing Fold?

University group project for *Fundamentals of Artificial Intelligence and Machine
Learning*. Five AI engines plus a measured margin KPI answer one business question:
**should Nothing launch a foldable phone in 2027?**

Team: Jerin James, Vignesh Dillibabu (Group E). Full write-up:
`Can Nothing Fold - Detailed Analysis Report.pdf`.

## The answer

**Conditional GO.** Launch a flip-style Nothing foldable in 2027 at **$1,299**.
Over eight quarters (2027Q1–2028Q4) the simulated pricing policy generates
**$151.88M** of contribution against an assumed **$150M** launch cost; the cost is
recovered only in the final quarter, 2028Q4, with **+$1.88M** to spare.

The go/no-go scorecard passes **5/5**, but one check passes by a hair: break-even
needs a **0.99%** share of the foldable market and we assumed **1.0%**. The plan works
only if Nothing captures about 1% of foldable buyers and launch costs stay at or
below $150M. All demand figures are simulated and flagged as such everywhere.

| # | Finding | Source |
|---|---|---|
| 1 | A well-specced Nothing foldable should sell for about **$1,141** (90% interval $862–$1,653) | Price model, 1,712 listings |
| 2 | A neural network said $1,898 and scored worse than simpler models — price is the biggest uncertainty | Deep learning |
| 3 | Top complaint: **"not worth the money"** (33.6% of negative reviews) — Nothing's home ground | Review text analysis |
| 4 | Quarterly price changes add only **+$2.7M (+1.8%)** over holding $1,299 | Reinforcement learning |
| 5 | Review sentiment is **flat**, no trend for or against a 2027 launch | LSTM forecast |

## Five engines, one decision

| Engine | Notebook | Method | Headline result |
|---|---|---|---|
| ML — price regression | `02_ml_price_segmentation.ipynb` | Random forest (300 trees) vs linear regression, same 5 CV folds, seed 42 | Forest wins: **R² 0.753 ± 0.035** vs 0.636 ± 0.028 (MSE 31,696 vs 46,696; holdout 0.822). Storage (0.46), release year (0.22) and PPI (0.11) dominate importance |
| ML — segmentation | `02_ml_price_segmentation.ipynb` | k-means on 2,876 India-only listings (elbow + silhouette, k=4) | Premium cluster = 12.5% of listings, avg $909, rating 4.54, holds 10 of 13 foldables → test premium positioning |
| Deep learning | `03_dl_neural_network.ipynb` | Feed-forward 128-64-32, ReLU, 10% dropout, Adam, log prices, early stopping | **R² 0.580 ± 0.126** — below even linear regression; priced the foldable at $1,898 (range $1,434–$2,197). Kept as a price-risk warning; the forest stays the KPI reference |
| NLP | `04_nlp_foldable_reviews.ipynb` | VADER (±0.05) + LDA (5 topics) on the 4,109 foldable review rows | 75.6% positive / 17.3% negative, mean 0.415; top complaints: **value for money 33.6%**, stability 25.4%, speaker/audio 11.1%, camera 10.5% |
| Reinforcement learning | `05_rl_pricing_agent.ipynb` | Q-learning, 10,000 episodes (α 0.1, γ 0.95, ε→0.05), DQN as check; simulated demand | Holds $1,299, dips to $1,199 in 2027Q4/2028Q2 → **$151.61M ± 2.75** vs $148.89M for the best fixed price (**+$2.72M, +1.8%**) |
| RNN/LSTM | `06_rnn_lstm_sentiment.ipynb` | 16-unit LSTM + 8-unit dense, 6-month windows, walk-forward on 37 monthly scores | Beats the last-value baseline at 2–3 months, loses at 1; series is flat (+0.001/yr) → **no launch-timing signal** |

The reference price is for a hypothetical flip-style Nothing (512 GB / 16 GB / 210 g /
6.9" / 420 PPI / 4,300 mAh / 2027), with brand flags averaged over ten challenger
brands — a high-spec challenger estimate, not an established Nothing foldable.

## Business case (`src/kpi.py`)

| Indicator | Value |
|---|---|
| Reference marketplace price | $1,140.50 (90% interval $861.74–$1,652.89) |
| Launch price | $1,299, dipping to $1,199 in two quarters |
| Unit cost | $684.30 (assumed 60% of the reference price) |
| Contribution per unit at $1,299 | $614.70 |
| Annual foldable market | 20.6M units (2025, cited IDC/Omdia figure) |
| Nothing share parameter | 1%, tested at 0.5–2% |
| Sales volume | ~32,179 units/quarter; ~257,000 over 8 quarters (simulated) |
| Eight-quarter contribution | $151.88M (before launch cost) |
| Upfront launch cost | $150M, tested at $100M / $300M / $450M |
| Break-even | 244,021 units, reached 2028Q4 with +$1.88M spare |
| Break-even share | 0.99% vs the assumed 1.0% |

**Scorecard (5/5):** contribution positive every quarter · 8-quarter contribution
covers the $150M launch cost · $1,299 sits inside the $862–$1,653 interval · the
learned policy beats the best fixed price (+$2.72M) · break-even share ≤ assumed
share. Quarterly figures: `results/kpi_cashflow.csv`; charts: `figures/`.

## Scenario analysis (`src/scenario_analysis.py`)

One assumption changed at a time, surplus measured after launch cost:

| Scenario | 8-quarter surplus vs base |
|---|---:|
| Base case (RL $1,299/$1,199) | **+$1.89M** |
| Fixed $1,349 | −$0.50M |
| Fixed $1,499 | −$6.81M |
| Two variants ($1,349/$1,499, share split) | −$3.65M |
| Market grows 10.7% (22.8M units) | +$18.14M |
| Market grows ~25% (25.8M units) | +$39.86M |
| Combined upside (two variants + 1.2% share + ~25% growth) | +$69.47M |

Higher prices and a two-variant line-up lose — lost demand outweighs margin. Market
growth helps but is hypothetical upside, not the plan.

## Honest limitations

1. **Demand is simulated.** No real Nothing foldable sales exist; share, price
   sensitivity and unit cost are assumptions. The price model shows market
   positioning, not willingness to pay.
2. **The review corpus is synthetic-like** — 4,109 foldable rows but only 110 unique
   texts about two models; complaint rankings are exploratory.
3. **Only 83 foldable listings in 1,712 regression rows**, so the $862–$1,653
   interval matters more than the $1,141 point estimate.
4. **Segmentation is India-only listings**, not sales, and says nothing about Europe
   or the US.
5. **Marketplace prices are not launch prices**; 30 model × country launch-price
   cells remain missing (`nothing_prices_template.csv`).
6. **Razor-thin break-even** (0.99% share needed vs 1.0% assumed) leaves almost no
   room for lower demand or higher cost.
7. **Fixed FX (2026-10-29) and fixed historical sentiment**; TensorFlow results vary
   ~±0.01 R² between runs (all other engines seeded, `random_state=42`).

## Reproduce

Python 3.9, pinned versions in `requirements.txt`, ~5 minutes total:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# data/raw/ is not in git: unzip the shared data_raw.zip at the repo root first,
# then verify against the sha256 inventory in data/raw/MANIFEST.csv (33 files)

python src/build_enrichment.py         # compiled prices, foldables, market tables
python src/build_manifest.py           # raw-file hashes and row/column inventory

for nb in notebooks/0*.ipynb; do       # six notebooks, in order, clean kernel
  python -m jupyter nbconvert --to notebook --execute "$nb" --inplace
done

python src/kpi.py                      # business case + scorecard (GO, 5/5)
python src/plot_figures.py             # re-renders all 23 figures/*.png (Plotly)
python src/scenario_analysis.py        # section-7 scenario ledger
```

Optional network refreshers: `src/collect_nothing_prices.py` (official store
snapshot) and `src/fetch_worldbank.py` (World Bank API; uses cached JSON). The
teammate walk-through is `HANDOFF.md`.

## Data foundation

Full verified inventory, shapes, quirks and corrections:
**[`data/datasets.md`](data/datasets.md)**.

Four core datasets (records > 1,000, features ≥ 25):

| ID | Dataset | Shape | Role |
|---|---|---|---|
| D01 | Phone Information 2024 (Kaggle: willianoliveiragibin) | 1,715 × 31 | Core specs + UK/DE/US marketplace prices, local currency; 83 foldable listings / 21 models; feeds engines 1–2 |
| D06 | Mobile Reviews Sentiment & Specification (Kaggle: mohankrishnathalla) | 50,000 × 25 | Primary foldable review corpus: 4,109 rows, 8 countries, 2022-10 → 2025-10; feeds engines 3 & 5 |
| D05 | Smartphone Sale Dataset (Kaggle: yaminh) | 3,114 × 12 | India-only sales with prices, ratings, discounts (labelled India-only everywhere); feeds k-means |
| D03 | Mobiles Dataset 2025 (Kaggle: abdulmalik1518) | 930 × 15 | Competitor launch-price comparator, 5 countries; **zero Nothing rows** (verified); gated through the compiled table |

Supporting data: Nothing's official stores (scraped 2026-10-29, 15 markets), World
Bank indicators (20 countries), IDC/Omdia market figures (cited per row), India and
Spain retail supplements, and a compiled 19,347-row price table. One synthetic
dataset and one unverified-provenance dataset (D14) were rejected and excluded from
verified outputs. Notebook 01 runs the graded verification gate
(`results/data_verification.csv`) and writes nine `data/processed/*_clean.csv` tables.

### Compiled enrichment (`data/enrichment/`)

| File | Rows × cols | Contents |
|---|---:|---|
| `price_by_country.csv` | 19,347 × 22 | Main long price table: model × country × source × price type |
| `foldable_prices.csv` | 334 × 22 | Foldable subset for notebooks 02–04 |
| `nothing_prices.csv` | 182 × 22 | Nothing-only prices across all sources |
| `nothing_prices_template.csv` | 104 × 10 | 13 models × 8 target countries; 30 `need` cells |
| `nothing_official_current.csv` | 123 × 11 | Official store snapshot, 15 markets |
| `nothing_launch_prices_manual.csv` | 24 × 8 | Cited launch anchors, 8 models / 4 markets |
| `enrichment_wb.csv` / `_latest.csv` | 220 / 20 × 11 | World Bank country(-year) panel |
| `enrichment_market.csv` / `_country.csv` | 3 / 18 | Global and country market seed (cited rows + `to_fill`) |

### Price-type rules (do not mix)

Never combine these in a ratio or chart without grouping by `price_type`:

- `official_launch` — original MSRP. D03 rows are competitors; manual anchors are Nothing.
- `official_current` — current Nothing store price on 2026-10-29 (not launch).
- `marketplace` — D01 Amazon/brand-store listings, median per model × country.
- `retail` — D08/D11/D27/D29 discounted retail snapshots.
- `retail_unverified` — D14 holdout; excluded from verified outputs.

Country indices in `results/country_price_index.csv` are within-model ratios versus
the US, grouped by segment and price type. The fixed FX table (`FX_ASOF = 2026-10-29`)
is documented in `data/datasets.md`; `USD 0.92 EUR` is an explicit assumption, not a
live rate. Nothing's official prices run ~30% above the US in the UK and ~20% in
Germany/Spain, so a global price needs local adjustment.

## Results files (`results/`)

25 CSVs plus 5 seeded figure caches in `results/figure_data/`:

| Analysis | Files |
|---|---|
| Data checks | `data_verification.csv`, `data_quality_summary.csv`, `data_missingness.csv` |
| Country comparisons | `country_price_index.csv` |
| Machine learning | `ml_cv_metrics.csv`, `predicted_price.csv`, `segments.csv` |
| Deep learning | `dl_vs_ml_comparison.csv`, `dl_predicted_price.csv` |
| NLP | `sentiment_summary.csv`, `negative_topics.csv`, `pain_points.csv`, `foldable_reviews_sentiment.csv` |
| Reinforcement learning | `rl_policy.csv`, `rl_vs_fixed_margin.csv`, `rl_sensitivity.csv` |
| Sentiment forecasting | `sentiment_forecast_metrics.csv`, `sentiment_forecast.csv` |
| Financial indicators | `kpi_summary.csv`, `kpi_cashflow.csv` |
| Scenarios | `scenario_assumption_ledger.csv`, `scenario_price_variants.csv`, `scenario_duo.csv`, `scenario_market_growth.csv`, `scenario_share_market_grid.csv` |

## Layout and deliverables

- `src/` — data collection (`collect_nothing_prices.py`, `fetch_worldbank.py`),
  compilation (`build_enrichment.py`, `build_manifest.py`), KPI module (`kpi.py`),
  figure renderer (`plot_figures.py`), scenario engine (`scenario_analysis.py`),
  report builders (`build_report_pdf.py`, `build_report_docx.py`).
- `Can Nothing Fold - Detailed Analysis Report.pdf` — the 26-page report: executive
  summary, business problem, data foundation, methodology (and rejected
  alternatives), five engines, KPI scorecard, scenarios, recommendation,
  limitations, AI-use statement, reproducibility appendix.
- `figures/` — 23 report charts (PNG, Plotly via `src/plot_figures.py`).
- `submission/` — the packaged deliverable (report PDF, pitch deck, notebooks,
  `src/`, `results/`, `figures/`, `read_me.txt`).
- `HANDOFF.md` — teammate reproduction guide; `build_plan.md` — original brief.
- Everything was packaged for submission on 2 November 2026.
