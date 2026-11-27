"""Render every report figure with Plotly and export 300-dpi PNGs via Kaleido.

Why: the notebooks originally drew their figures in `figures/` with matplotlib.
This module re-renders all 19 charts that appear in the report (the 13 notebook
charts, keeping their original filenames so `report.md` keeps working, plus the
6 extra charts from `report1.pdf` — `figNN_*` named after their PDF figure
number) with Plotly (cleaner typography, grid, hover tooltips, consistent
palette) and exports static PNGs through Kaleido's bundled Chromium.

Data sources:
- `results/*.csv`                       model/KPI outputs written by the notebooks
- `results/figure_data/*.csv`           small seeded caches for the few series the
                                        notebooks plot but never persist (permutation
                                        importance, k-means table, segment scatter
                                        rows, RL learning curves, NN training
                                        history). Built once on first run with the
                                        same seed (42) and code as the notebooks.

Run from anywhere:
    .venv/bin/python src/plot_figures.py

Requires plotly + kaleido (see requirements.txt). Export resolution is
width x scale = 2400+ px wide, i.e. >= 300 dpi at report text width.
"""

from __future__ import annotations

import re
import warnings
from collections import deque
from pathlib import Path

# macOS Accelerate BLAS emits harmless overflow/divide-by-zero matmul warnings
# inside sklearn (known upstream issue; the notebooks suppress them too).
warnings.filterwarnings("ignore", message=".*encountered in matmul")
warnings.filterwarnings("ignore", message="invalid value encountered")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
PROCESSED = ROOT / "data" / "processed"
ENRICHMENT = ROOT / "data" / "enrichment"
FIGDATA = RESULTS / "figure_data"

RNG = 42  # single project-wide seed, same as the notebooks

# --- shared visual theme ------------------------------------------------------
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
INK = "#2D3748"
PAL = {
    "blue": "#2B6CB0",
    "green": "#2F855A",
    "orange": "#DD6B20",
    "red": "#C53030",
    "grey": "#A0AEC0",
    "purple": "#9F7AEA",
    "teal": "#4299E1",
    "gold": "#ECC94B",
    "darkgreen": "#48BB78",
}
GRID = "#EDF0F5"
LINE = "#CBD5E0"

# (width, height) in px at scale=1; exported at scale=2
SIZE = {
    # extra report1.pdf charts, named after their figure number in the PDF
    "fig01_market_context.png": (1600, 620),
    "fig02_price_premium.png": (1200, 660),
    "fig04_price_distribution.png": (1300, 660),
    "fig11_pain_points.png": (1300, 620),
    "fig15_rl_sensitivity.png": (1100, 680),
    "fig19_cashflow_sensitivity.png": (1300, 700),
    # notebook charts (original filenames kept)
    "02_permutation_importance.png": (1200, 720),
    "02_kmeans_selection.png": (1500, 600),
    "02_segments_scatter.png": (1200, 780),
    "03_training_curve.png": (1200, 700),
    "03_model_comparison.png": (1200, 700),
    "04_sentiment_by_model.png": (1200, 700),
    "04_sentiment_by_price_tier.png": (1200, 700),
    "04_negative_wordcloud.png": (1600, 800),
    "05_q_learning_curve.png": (1300, 650),
    "05_policy_price_path.png": (1700, 640),
    "06_sentiment_series.png": (1500, 600),
    "06_sentiment_forecast.png": (1500, 600),
    "kpi_cashflow.png": (1500, 830),
}
SCALE = 2


def style(fig, title, *, x=None, y=None, width, height):
    """Apply the shared report theme to a figure."""
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", y=0.98, yanchor="top",
                   font=dict(size=21, family=FONT, color=INK)),
        font=dict(family=FONT, size=15, color=INK),
        paper_bgcolor="white",
        plot_bgcolor="white",
        width=width,
        height=height,
        margin=dict(l=70, r=30, t=80, b=60),
        legend=dict(orientation="h", yanchor="top", y=0.99, xanchor="right", x=0.99,
                    font=dict(size=13), bgcolor="rgba(255,255,255,0.75)",
                    bordercolor="rgba(0,0,0,0)", borderwidth=0),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=LINE, zerolinecolor=LINE,
                     tickfont=dict(size=13), title_font=dict(size=15))
    fig.update_yaxes(gridcolor=GRID, linecolor=LINE, zerolinecolor=LINE,
                     tickfont=dict(size=13), title_font=dict(size=15))
    if x:
        fig.update_xaxes(title_text=x)
    if y:
        fig.update_yaxes(title_text=y)
    return fig


def save(fig, name):
    """Export a figure to figures/<name> as PNG via Kaleido."""
    width, height = SIZE[name]
    out = FIGURES / name
    fig.write_image(str(out), width=width, height=height, scale=SCALE)
    print(f"  wrote {out.relative_to(ROOT)}  ({width * SCALE}x{height * SCALE}px)")


# ==============================================================================
# figure_data caches — seeded reproductions of series the notebooks plot but
# never write to results/. Built once, then read back on every later run.
# ==============================================================================

NUM_FEATS = ["storage", "ram", "Weight", "Display_Size", "BATTERY",
             "PPI_Density", "release_year", "is_foldable"]


def _ensure_permutation_importance():
    """Notebook 02, cells 3+7: holdout random forest + permutation importance."""
    out = FIGDATA / "permutation_importance.csv"
    if out.exists():
        return
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    pm = pd.read_csv(PROCESSED / "phone_models_clean.csv")
    reg = pm.copy()
    reg["is_foldable"] = reg["is_foldable"].astype(int)
    reg = reg.dropna(subset=NUM_FEATS + ["price_usd"]).reset_index(drop=True)
    X = pd.get_dummies(reg[NUM_FEATS + ["brand"]], columns=["brand"], dtype=float)
    y = reg["price_usd"]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RNG)
    scaler = StandardScaler().fit(Xtr[NUM_FEATS])
    Xtr_s, Xte_s = Xtr.copy(), Xte.copy()
    Xtr_s[NUM_FEATS] = scaler.transform(Xtr[NUM_FEATS])
    Xte_s[NUM_FEATS] = scaler.transform(Xte[NUM_FEATS])

    rf = RandomForestRegressor(n_estimators=300, random_state=RNG, n_jobs=-1)
    rf.fit(Xtr_s, ytr)
    pi = permutation_importance(rf, Xte_s, yte, n_repeats=20,
                                random_state=RNG, n_jobs=-1)
    (pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean})
     .sort_values("importance", ascending=False)
     .to_csv(out, index=False))
    print(f"  cached {out.relative_to(ROOT)}")


def _ensure_kmeans_and_segments():
    """Notebook 02, cells 13+15+18: k selection table + row-level segment labels."""
    sel_out = FIGDATA / "kmeans_selection.csv"
    seg_out = FIGDATA / "segments_scatter.csv"
    if sel_out.exists() and seg_out.exists():
        return
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    sales = pd.read_csv(PROCESSED / "sales_india_clean.csv")
    seg = sales.dropna(subset=["rating", "selling_price_inr", "discount_pct"]).copy()
    brand_median = seg.groupby("brand")["selling_price_inr"].median()
    seg["brand_tier"] = seg["brand"].map(
        pd.qcut(brand_median, 3, labels=[0, 1, 2])).astype(int)

    SEG_FEATS = ["price_usd", "rating", "discount_pct", "brand_tier"]
    Z = StandardScaler().fit_transform(seg[SEG_FEATS])

    ks, inertias, sils = [], [], []
    for k in [3, 4, 5]:
        km = KMeans(n_clusters=k, random_state=RNG, n_init=10).fit(Z)
        ks.append(k)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(Z, km.labels_))
    pd.DataFrame({"k": ks, "inertia": inertias,
                  "silhouette": sils}).to_csv(sel_out, index=False)

    km = KMeans(n_clusters=4, random_state=RNG, n_init=10).fit(Z)
    seg["cluster"] = km.labels_
    seg[["price_usd", "rating", "cluster", "is_foldable"]].to_csv(seg_out, index=False)
    print(f"  cached {sel_out.relative_to(ROOT)} and {seg_out.relative_to(ROOT)}")


def _ensure_rl_curves():
    """Notebook 05, cells 1+3+5+7+9: tabular Q-learning and DQN reward series."""
    out = FIGDATA / "rl_learning_curves.csv"
    if out.exists():
        return
    import torch
    import torch.nn as nn

    pred = pd.read_csv(RESULTS / "predicted_price.csv").iloc[0]
    FAIR_PRICE = float(pred.predicted_price_usd)
    UNIT_COST = 0.60 * FAIR_PRICE
    market = pd.read_csv(ENRICHMENT / "enrichment_market.csv")
    BASE_UNITS_Q = (float(market.loc[market.year == 2025,
                                      "global_foldable_shipments_m"].iloc[0])
                    * 1e6 / 4)
    foldable_prices = pd.read_csv(ENRICHMENT / "foldable_prices.csv")
    COMPETITOR_MEDIAN = float(
        foldable_prices.loc[foldable_prices.price_type == "marketplace",
                            "price_usd"].median())
    sent_review = pd.read_csv(RESULTS / "foldable_reviews_sentiment.csv")

    LADDER = [899, 999, 1099, 1199, 1299]
    N_QUARTERS = 8
    sent_review["quarter"] = (sent_review.review_month.str[:4] + "Q"
                              + ((sent_review.review_month.str[5:7].astype(int) - 1)
                                 // 3 + 1).astype(str))
    quarterly = sent_review.groupby("quarter").vader_compound.mean().sort_index()
    profile = (quarterly.iloc[-N_QUARTERS:].to_numpy()
               if len(quarterly) >= N_QUARTERS
               else np.resize(quarterly.to_numpy(), N_QUARTERS))
    SENT_MEDIAN = float(np.median(profile))
    sent_bin = (profile >= SENT_MEDIAN).astype(int)

    K_ELAS, SHARE, SENT_ELAS, NOISE_SD = 1.0, 0.01, 25.0, 0.05

    def quarter_demand(price, s, k=K_ELAS, share=SHARE):
        k_q = k * (1 + SENT_ELAS * (SENT_MEDIAN - s))
        value = 1.0 if price <= FAIR_PRICE else max(
            0.0, 1 - k_q * (price - FAIR_PRICE) / FAIR_PRICE)
        return (BASE_UNITS_Q * share * value * (0.5 + s)
                * (COMPETITOR_MEDIAN / price) ** 0.5)

    def quarter_margin(price, s, noise=1.0, k=K_ELAS, share=SHARE):
        return quarter_demand(price, s, k=k, share=share) * noise * (price - UNIT_COST) / 1e6

    N_STATES = N_QUARTERS * len(LADDER) * 2

    def state_index(t, price_idx, s_bin):
        return (t * len(LADDER) + price_idx) * 2 + s_bin

    def train_q_learning(episodes=10_000, k=K_ELAS, share=SHARE, seed=RNG):
        rng = np.random.default_rng(seed)
        Q = np.zeros((N_STATES, len(LADDER)))
        episode_rewards = np.empty(episodes)
        for ep in range(episodes):
            eps = max(0.05, 1.0 - ep / (episodes / 2))
            price_idx, total = 2, 0.0
            for t in range(N_QUARTERS):
                s = state_index(t, price_idx, sent_bin[t])
                if rng.random() < eps:
                    a = int(rng.integers(len(LADDER)))
                else:
                    a = int(np.argmax(Q[s]))
                noise = rng.normal(1.0, NOISE_SD)
                reward = quarter_margin(LADDER[a], profile[t], noise, k=k, share=share)
                total += reward
                if t + 1 < N_QUARTERS:
                    target = reward + 0.95 * np.max(Q[state_index(t + 1, a, sent_bin[t + 1])])
                else:
                    target = reward
                Q[s, a] += 0.1 * (target - Q[s, a])
                price_idx = a
            episode_rewards[ep] = total
        return Q, episode_rewards

    _, rewards_tab = train_q_learning()

    # --- DQN (PyTorch), same architecture/hyperparameters as notebook 05 -----
    torch.manual_seed(RNG)
    np.random.seed(RNG)

    def state_features(t, price_idx, s_bin):
        return torch.tensor([t / N_QUARTERS, price_idx / (len(LADDER) - 1), s_bin],
                            dtype=torch.float32)

    dqn = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                        nn.Linear(32, len(LADDER)))
    target_net = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                               nn.Linear(32, len(LADDER)))
    target_net.load_state_dict(dqn.state_dict())
    optimizer = torch.optim.Adam(dqn.parameters(), lr=1e-3)
    loss_fn = nn.SmoothL1Loss()

    EPISODES_DQN, BATCH, BUFFER = 3_000, 64, 20_000
    buffer = deque(maxlen=BUFFER)
    rng = np.random.default_rng(RNG)
    rewards_dqn = np.empty(EPISODES_DQN)
    steps = 0
    for ep in range(EPISODES_DQN):
        eps = max(0.05, 1.0 - ep / (EPISODES_DQN / 2))
        price_idx, total = 2, 0.0
        for t in range(N_QUARTERS):
            s_bin = int(sent_bin[t])
            feats = state_features(t, price_idx, s_bin)
            if rng.random() < eps:
                a = int(rng.integers(len(LADDER)))
            else:
                with torch.no_grad():
                    a = int(dqn(feats).argmax())
            noise = rng.normal(1.0, NOISE_SD)
            reward = quarter_margin(LADDER[a], profile[t], noise)
            total += reward
            buffer.append((feats, a, reward,
                           t + 1 < N_QUARTERS,
                           state_features(t + 1, a, int(sent_bin[t + 1]))
                           if t + 1 < N_QUARTERS else None))
            price_idx = a
            steps += 1
            if len(buffer) >= BATCH and steps % 4 == 0:
                batch = rng.choice(len(buffer), BATCH)
                f, aa, rr, done_mask, nf = zip(*(buffer[i] for i in batch))
                f = torch.stack(f)
                aa = torch.tensor(aa)
                rr = torch.tensor(rr, dtype=torch.float32)
                q = dqn(f).gather(1, aa.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_q = torch.stack([
                        target_net(x).max() if d_ else torch.tensor(0.0)
                        for x, d_ in zip(nf, done_mask)])
                loss = loss_fn(q, rr + 0.95 * next_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if steps % 800 == 0:
                target_net.load_state_dict(dqn.state_dict())
        rewards_dqn[ep] = total

    # tabular has 10k episodes, dqn 3k — store aligned on the shorter length
    n = min(len(rewards_tab), len(rewards_dqn))
    pd.DataFrame({"episode": np.arange(n),
                  "q_learning_reward_musd": rewards_tab[:n],
                  "dqn_reward_musd": rewards_dqn[:n]}).to_csv(out, index=False)
    print(f"  cached {out.relative_to(ROOT)}")


def _ensure_nn_history():
    """Notebook 03, last CV fold: early-stopped training/validation loss.

    TensorFlow is not bit-for-bit deterministic (see HANDOFF), so this cache is
    built once and then reused; the curve shape (stable convergence) is what the
    figure shows.
    """
    out = FIGDATA / "nn_training_history.csv"
    if out.exists():
        return
    import os
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    tf.random.set_seed(RNG)
    tf.get_logger().setLevel("ERROR")

    pm = pd.read_csv(PROCESSED / "phone_models_clean.csv")
    reg = pm.copy()
    reg["is_foldable"] = reg["is_foldable"].astype(int)
    reg = reg.dropna(subset=NUM_FEATS + ["price_usd"]).reset_index(drop=True)
    X = pd.get_dummies(reg[NUM_FEATS + ["brand"]], columns=["brand"], dtype=float)
    y = reg["price_usd"].to_numpy()

    def build_nn(n_features):
        model = keras.Sequential([
            keras.layers.Input(shape=(n_features,)),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.1),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(0.1),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(1),
        ])
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
        return model

    folds = list(KFold(n_splits=5, shuffle=True, random_state=RNG).split(X))
    tr, te = folds[-1]  # last_history in the notebook is the last fold
    Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
    scaler = StandardScaler().fit(Xtr[NUM_FEATS])
    Xtr[NUM_FEATS] = scaler.transform(Xtr[NUM_FEATS])
    Xte[NUM_FEATS] = scaler.transform(Xte[NUM_FEATS])

    n_val = int(0.15 * len(tr))
    Xv, yv = Xtr.iloc[:n_val], y[tr][:n_val]
    Xt, yt = Xtr.iloc[n_val:], y[tr][n_val:]

    nn = build_nn(X.shape[1])
    early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=60,
                                          restore_best_weights=True)
    history = nn.fit(Xt, np.log1p(yt), validation_data=(Xv, np.log1p(yv)),
                     epochs=500, batch_size=32, verbose=0, callbacks=[early])
    pd.DataFrame({"epoch": history.epoch,
                  "loss": history.history["loss"],
                  "val_loss": history.history["val_loss"]}).to_csv(out, index=False)
    print(f"  cached {out.relative_to(ROOT)} ({len(history.epoch)} epochs)")


def ensure_caches():
    FIGDATA.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    print("building figure_data caches (skipped where already present):")
    _ensure_permutation_importance()
    _ensure_kmeans_and_segments()
    _ensure_rl_curves()
    _ensure_nn_history()


# ==============================================================================
# the figures
# ==============================================================================

# --- extra charts from report1.pdf (figure numbers as in the PDF) -------------

def plot_fig01_market_context():
    """PDF Figure 1 — foldable shipments vs all smartphones (left), foldable
    share of the global market (right), 2023–2025. Source: enrichment_market.csv."""
    mkt = pd.read_csv(ENRICHMENT / "enrichment_market.csv")
    fig = make_subplots(rows=1, cols=2, specs=[[{"secondary_y": True}, {}]],
                        subplot_titles=("Shipments: all smartphones vs foldables (M units)",
                                        "Foldable share of global market (%)"),
                        horizontal_spacing=0.10)
    fig.add_trace(go.Bar(x=mkt.year.astype(str), y=mkt.global_smartphone_shipments_m,
                         marker_color=PAL["grey"], name="all smartphones (M)",
                         width=0.55), row=1, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=mkt.year.astype(str), y=mkt.global_foldable_shipments_m,
                             mode="lines+markers", marker=dict(size=10),
                             line=dict(color=PAL["blue"], width=2.5),
                             name="foldables (M)"), row=1, col=1, secondary_y=True)
    fig.add_trace(go.Scatter(x=mkt.year.astype(str), y=mkt.foldable_share_pct,
                             mode="lines+markers", marker=dict(size=10),
                             line=dict(color=PAL["green"], width=2.5),
                             text=[f"{v:.2f}%" for v in mkt.foldable_share_pct],
                             textposition="top center", textfont=dict(size=13),
                             name="foldable share (%)", showlegend=False),
                  row=1, col=2)
    w, h = SIZE["fig01_market_context.png"]
    style(fig, "Market context — foldables are ~1 in 60 smartphones, but the premium niche is growing",
          width=w, height=h)
    fig.update_yaxes(title_text="all smartphones (M)", secondary_y=False, row=1, col=1)
    fig.update_yaxes(title_text="foldables (M)", secondary_y=True, showgrid=False, row=1, col=1)
    fig.update_yaxes(title_text="share (%)", row=1, col=2)
    fig.update_annotations(font_size=15)
    save(fig, "fig01_market_context.png")


def plot_fig02_price_premium():
    """PDF Figure 2 — Nothing official-store price premium vs the US by market
    (median within-model ratio, current prices 2026-10-29). official_current rows."""
    cpi = pd.read_csv(RESULTS / "country_price_index.csv")
    off = (cpi[(cpi.price_type == "official_current") & (cpi.country != "United States")]
           .sort_values("median_ratio_vs_us", ascending=True))  # largest on top in barh
    fig = go.Figure(go.Bar(
        y=off.country, x=off.median_ratio_vs_us, orientation="h",
        marker_color=PAL["blue"], marker_line_width=0,
        text=[f"{v:.2f}×" for v in off.median_ratio_vs_us],
        textposition="outside", textfont=dict(size=13, color=INK)))
    fig.add_vline(x=1.0, line_dash="dash", line_color=INK, line_width=1.5,
                  annotation_text="US parity (1.00×)", annotation_position="top left",
                  annotation_font_size=13)
    w, h = SIZE["fig02_price_premium.png"]
    style(fig, "Nothing official-store price premium vs the US, by market (median ratio, 2026-10-29)",
          x="median within-model price ratio vs US", width=w, height=h)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(range=[0.95, off.median_ratio_vs_us.max() * 1.12])
    save(fig, "fig02_price_premium.png")


def plot_fig04_price_distribution():
    """PDF Figure 4 — marketplace price distribution, foldables vs non-foldables
    (D01), with the RF fair price and its 90% bootstrap CI."""
    pm = pd.read_csv(PROCESSED / "phone_models_clean.csv")
    pred = pd.read_csv(RESULTS / "predicted_price.csv").iloc[0]
    non_fd = pm.loc[~pm.is_foldable.astype(bool), "price_usd"].dropna()
    fd = pm.loc[pm.is_foldable.astype(bool), "price_usd"].dropna()

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=non_fd, histnorm="probability density", nbinsx=60,
                               marker_color=PAL["grey"], opacity=0.55, name="non-foldables",
                               showlegend=True))
    fig.add_trace(go.Histogram(x=fd, histnorm="probability density", nbinsx=60,
                               marker_color=PAL["blue"], opacity=0.65, name="foldables",
                               showlegend=True))
    fig.add_vrect(x0=pred.ci90_low_usd, x1=pred.ci90_high_usd, fillcolor=PAL["blue"],
                  opacity=0.08, line_width=0, annotation_text="90% bootstrap CI",
                  annotation_position="top left", annotation_font_size=13)
    fig.add_vline(x=pred.predicted_price_usd, line_dash="dash", line_color=PAL["orange"],
                  line_width=2.5, annotation_text=f"RF fair price ${pred.predicted_price_usd:,.0f}",
                  annotation_position="top right", annotation_font_size=13)
    w, h = SIZE["fig04_price_distribution.png"]
    style(fig, "Marketplace price distribution — foldables sit in the premium tail; fair price is the going rate",
          x="price (USD)", y="density", width=w, height=h)
    fig.update_layout(barmode="overlay")
    save(fig, "fig04_price_distribution.png")


def plot_fig11_pain_points():
    """PDF Figure 11 — pain points ranked by share of negative foldable reviews."""
    pain = pd.read_csv(RESULTS / "pain_points.csv").sort_values(
        "share_of_negative_pct", ascending=True)  # largest on top in barh
    fig = go.Figure(go.Bar(
        y=pain.pain_point, x=pain.share_of_negative_pct, orientation="h",
        marker_color=PAL["red"], marker_line_width=0,
        text=[f"{v:.1f}%" for v in pain.share_of_negative_pct],
        textposition="outside", textfont=dict(size=13, color=INK)))
    w, h = SIZE["fig11_pain_points.png"]
    style(fig, "What negative foldable reviews complain about — price/value dominates",
          x="% of negative reviews", width=w, height=h)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(range=[0, pain.share_of_negative_pct.max() * 1.15])
    save(fig, "fig11_pain_points.png")


def plot_fig15_rl_sensitivity():
    """PDF Figure 15 — heatmap of learned-policy margin over elasticity k ×
    segment share; * marks cells where the learned policy beats the best fixed."""
    sens = pd.read_csv(RESULTS / "rl_sensitivity.csv")
    ks = sorted(sens.elasticity_k.unique())
    shares = sorted(sens.share_pct.unique())
    z = np.array([[sens[(sens.elasticity_k == k) & (sens.share_pct == s)]
                   .learned_margin_musd.iloc[0] for s in shares] for k in ks])
    beats = np.array([[bool(sens[(sens.elasticity_k == k) & (sens.share_pct == s)]
                         .learned_beats_fixed.iloc[0]) for s in shares] for k in ks])
    # per-cell labels with contrasting colour (dark text on light cells, white on dark)
    thr = z.min() + 0.65 * (z.max() - z.min())
    xlabels = [f"{s:.1f}%" for s in shares]
    ylabels = [f"k = {k:.1f}" for k in ks]

    fig = go.Figure(go.Heatmap(z=z, x=xlabels, y=ylabels, colorscale="YlGnBu",
                               colorbar=dict(title="learned<br>margin ($M)")))
    for i, k in enumerate(ks):
        for j, s in enumerate(shares):
            star = "*" if beats[i, j] else ""
            color = "white" if z[i, j] >= thr else INK
            fig.add_annotation(x=xlabels[j], y=ylabels[i], xref="x", yref="y",
                               text=f"{z[i, j]:.0f}{star}", showarrow=False,
                               font=dict(size=16, color=color))
    w, h = SIZE["fig15_rl_sensitivity.png"]
    style(fig, "Sensitivity — learned-policy margin ($M) by elasticity k × segment share (* = beats best fixed)",
          x="segment share", y="price elasticity k", width=w, height=h)
    save(fig, "fig15_rl_sensitivity.png")


def plot_fig19_cashflow_sensitivity():
    """PDF Figure 19 — net cumulative cashflow under four assumed launch costs."""
    cf = pd.read_csv(RESULTS / "kpi_cashflow.csv")
    costs = [100, 150, 300, 450]
    colors = {100: PAL["green"], 150: PAL["blue"], 300: PAL["orange"], 450: PAL["red"]}
    fig = go.Figure()
    for c in costs:
        fig.add_trace(go.Scatter(x=cf.launch_quarter, y=cf[f"net_cashflow_cost_{c}m"],
                                 mode="lines+markers", marker=dict(size=7),
                                 line=dict(color=colors[c], width=2.5,
                                           dash="solid" if c == 150 else "dash"),
                                 name=f"${c}M launch cost" + (" (base)" if c == 150 else "")))
    fig.add_hline(y=0, line_color="black", line_width=1.5)
    w, h = SIZE["fig19_cashflow_sensitivity.png"]
    style(fig, "Net cumulative cashflow under four assumed launch costs — break-even only at ≤ $150M",
          x="launch quarter", y="net cumulative cashflow ($M)", width=w, height=h)
    save(fig, "fig19_cashflow_sensitivity.png")


# --- notebook figures (original filenames) ------------------------------------

def plot_02_permutation_importance():
    imp = pd.read_csv(FIGDATA / "permutation_importance.csv").head(10)
    imp = imp.iloc[::-1]  # largest on top in a horizontal bar chart
    fig = go.Figure(go.Bar(
        y=imp["feature"], x=imp["importance"], orientation="h",
        marker_color=PAL["blue"], marker_line_width=0,
        text=[f"{v:.3f}" for v in imp["importance"]],
        textposition="outside", textfont=dict(size=13, color=INK),
    ))
    style(fig, "What drives phone market price? — top 10 features",
          x="Mean permutation importance (drop in R²)", width=SIZE["02_permutation_importance.png"][0],
          height=SIZE["02_permutation_importance.png"][1])
    fig.update_layout(showlegend=False)
    fig.update_xaxes(range=[0, imp["importance"].max() * 1.18])
    save(fig, "02_permutation_importance.png")


def plot_02_kmeans_selection():
    kt = pd.read_csv(FIGDATA / "kmeans_selection.csv")
    second_diff = [kt.inertia.iloc[i - 1] - 2 * kt.inertia.iloc[i] + kt.inertia.iloc[i + 1]
                   for i in range(1, len(kt) - 1)]
    best_k = int(kt.k.iloc[1 + int(np.argmax(second_diff))])

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Elbow", "Silhouette"),
                        horizontal_spacing=0.09)
    fig.add_trace(go.Scatter(x=kt.k, y=kt.inertia, mode="lines+markers",
                             marker=dict(size=11, color=PAL["blue"]),
                             line=dict(color=PAL["blue"], width=2.5),
                             name="inertia (WCSS)", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=kt.k, y=kt.silhouette, mode="lines+markers",
                             marker=dict(size=11, color=PAL["green"]),
                             line=dict(color=PAL["green"], width=2.5),
                             name="silhouette", showlegend=False), row=1, col=2)
    for col in (1, 2):
        fig.add_vline(x=best_k, line_dash="dash", line_color=PAL["orange"],
                      line_width=1.5, row=1, col=col)
        fig.update_xaxes(tickvals=kt.k.tolist(), row=1, col=col)
    fig.add_annotation(x=best_k, y=kt.inertia.max(), xref="x1", yref="y1",
                       text=f"chosen k={best_k}", showarrow=False,
                       xanchor="left", font=dict(size=13, color=PAL["orange"]))
    w, h = SIZE["02_kmeans_selection.png"]
    style(fig, "Choosing k — elbow and silhouette agree on k=4", x="k",
          width=w, height=h)
    fig.update_yaxes(title_text="inertia (WCSS)", row=1, col=1)
    fig.update_yaxes(title_text="silhouette", row=1, col=2)
    fig.update_layout(showlegend=False)
    save(fig, "02_kmeans_selection.png")


def plot_02_segments_scatter():
    seg = pd.read_csv(FIGDATA / "segments_scatter.csv")
    cluster_colors = [PAL["darkgreen"], PAL["teal"], PAL["orange"], PAL["purple"], PAL["red"]]
    fig = go.Figure()
    for c in sorted(seg.cluster.unique()):
        d = seg[seg.cluster == c]
        fig.add_trace(go.Scatter(
            x=d.price_usd, y=d.rating, mode="markers",
            marker=dict(size=7, color=cluster_colors[int(c) % len(cluster_colors)],
                        opacity=0.45),
            name=f"cluster {c} (n={len(d):,})"))
    fd = seg[seg.is_foldable.astype(bool)]
    fig.add_trace(go.Scatter(
        x=fd.price_usd, y=fd.rating, mode="markers",
        marker=dict(size=14, symbol="circle-open",
                    line=dict(color="black", width=2)),
        name=f"foldables (n={len(fd)})"))
    w, h = SIZE["02_segments_scatter.png"]
    style(fig, "India sales segmentation — foldables (circled) sit in the top segments",
          x="price (USD, fixed FX)", y="customer rating", width=w, height=h)
    fig.update_layout(legend=dict(font=dict(size=12), yanchor="bottom", y=0.01,
                                  xanchor="right", x=0.99))
    save(fig, "02_segments_scatter.png")


def plot_03_training_curve():
    hist = pd.read_csv(FIGDATA / "nn_training_history.csv")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.epoch, y=hist.loss, mode="lines",
                             line=dict(color=PAL["blue"], width=2.5),
                             name="train (log-MSE)"))
    fig.add_trace(go.Scatter(x=hist.epoch, y=hist.val_loss, mode="lines",
                             line=dict(color=PAL["orange"], width=2.5),
                             name="validation (log-MSE)"))
    last = int(hist.epoch.iloc[-1])
    fig.add_vline(x=last, line_dash="dash", line_color="grey", line_width=1.5,
                  annotation_text="early stop (best epoch restored)",
                  annotation_position="top left", annotation_font_size=13)
    w, h = SIZE["03_training_curve.png"]
    style(fig, "NN training — stable convergence, no overfitting",
          x="epoch", y="loss on log1p(price)", width=w, height=h)
    save(fig, "03_training_curve.png")


def plot_03_model_comparison():
    comp = pd.read_csv(RESULTS / "dl_vs_ml_comparison.csv")
    pretty = {"linear_regression": "linear regression",
              "random_forest": "random forest",
              "neural_network": "neural network"}
    colors = {"linear_regression": PAL["grey"], "random_forest": PAL["green"],
              "neural_network": PAL["blue"]}
    fig = go.Figure(go.Scatter(
        x=[pretty.get(m, m) for m in comp.model], y=comp.r2_mean,
        mode="markers+text", marker=dict(size=16, color=[colors.get(m, "black") for m in comp.model]),
        error_y=dict(type="data", array=comp.r2_std, visible=True, thickness=2,
                     width=7, color=INK),
        text=[f"R² {v:.3f}" for v in comp.r2_mean], textposition="top center",
        textfont=dict(size=13), showlegend=False))
    w, h = SIZE["03_model_comparison.png"]
    style(fig, "Does depth help? RF wins; NN vs linear is within run-to-run noise",
          y="R² (5-fold CV, mean ± std)", width=w, height=h)
    fig.update_yaxes(range=[0, 1.0])
    save(fig, "03_model_comparison.png")


ORDER = ["Negative", "Neutral", "Positive"]
LABEL_COLORS = {"Negative": PAL["red"], "Neutral": PAL["grey"], "Positive": PAL["green"]}


def _sentiment_shares(key, order=None):
    corpus = pd.read_csv(RESULTS / "foldable_reviews_sentiment.csv")
    ct = (pd.crosstab(corpus[key].astype(str), corpus.vader_label, normalize="index")
          .reindex(columns=ORDER, fill_value=0) * 100)
    if order is not None:
        ct = ct.reindex(order)
    return ct


def plot_04_sentiment_by_model():
    plot_df = _sentiment_shares("model")
    fig = go.Figure()
    for label in ORDER:
        fig.add_trace(go.Bar(y=plot_df.index, x=plot_df[label], orientation="h",
                             name=label, marker_color=LABEL_COLORS[label]))
    w, h = SIZE["04_sentiment_by_model.png"]
    style(fig, "Foldable sentiment by model — near-identical (template corpus)",
          x="% of reviews", width=w, height=h)
    fig.update_layout(barmode="stack", bargap=0.35)
    fig.update_xaxes(range=[0, 100])
    save(fig, "04_sentiment_by_model.png")


def plot_04_sentiment_by_price_tier():
    tiers = ["< $400", "$400-800", "> $800"]
    tier_df = _sentiment_shares("price_tier", order=tiers)
    fig = go.Figure()
    for label in ORDER:
        fig.add_trace(go.Bar(x=tier_df.index.astype(str), y=tier_df[label],
                             name=label, marker_color=LABEL_COLORS[label]))
    w, h = SIZE["04_sentiment_by_price_tier.png"]
    style(fig, "Foldable sentiment by price tier — flat across tiers",
          x="price tier (USD)", y="% of reviews", width=w, height=h)
    fig.update_layout(barmode="stack", bargap=0.35)
    fig.update_yaxes(range=[0, 100])
    save(fig, "04_sentiment_by_price_tier.png")


# offline-safe stopword list, copied verbatim from notebook 04 (cell 1)
STOPWORDS = set("""a an the and or but if while of to in on at for with from by is are was were be been
being this that these those it its as not no nor so too very can will just should now than then there
here what which who whom i you he she they we me my your his her their our them us do does did doing
have has had having off over under again further once don t d ll m o re ve y aren couldn didn
hadn hasn haven isn ma mightn mustn needn shan shouldn wasn weren won wouldn would could""".split())


def prep(text: str) -> str:
    tokens = [w for w in re.findall(r"[a-z]+", text.lower())
              if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)


def plot_04_negative_wordcloud():
    """Same word cloud as notebook 04 (WordCloud layout, seed 42, Reds colormap),
    rendered as a Plotly text scatter so it exports through Kaleido like every
    other figure. Notes on the mapping from WordCloud to Plotly:
    - layout_ positions are (row, col), i.e. (y, x) in pixel coords; row 0 is
      the TOP of the canvas, so the y axis range is reversed ([h, 0]).
    - the position is the TOP-LEFT corner of each word box (PIL draws with the
      default top-left anchor), so textposition="bottom right" — in Plotly the
      value names where the text sits relative to the anchor point, i.e. the
      anchor is the text's top-left corner.
    - Plotly cannot rotate individual words, so the cloud is generated with
      prefer_horizontal=1.0 (the matplotlib original allowed ~10% vertical).
    """
    from wordcloud import WordCloud

    corpus = pd.read_csv(RESULTS / "foldable_reviews_sentiment.csv")
    negative = corpus[corpus.vader_label == "Negative"]
    neg_text = " ".join(negative.review_text.map(prep))
    w, h = SIZE["04_negative_wordcloud.png"]
    wc = WordCloud(width=w, height=h, background_color="white", colormap="Reds",
                   prefer_horizontal=1.0, random_state=RNG).generate(neg_text)

    words, sizes, colors, xs, ys = [], [], [], [], []
    for (word, _freq), font_size, (row, col), _orient, color in wc.layout_:
        words.append(word)
        sizes.append(font_size)
        colors.append(color)
        xs.append(col)   # horizontal pixel
        ys.append(row)   # vertical pixel, 0 = top

    fig = go.Figure(go.Scatter(
        x=xs, y=ys, mode="text", text=words, textposition="bottom right",
        textfont=dict(family=FONT, size=sizes, color=colors),
        hoverinfo="text", hovertext=[f"{wd}" for wd in words]))
    fig.update_layout(
        title=dict(text="What negative foldable reviews talk about",
                   x=0.01, xanchor="left", font=dict(size=21, family=FONT, color=INK)),
        font=dict(family=FONT, color=INK),
        paper_bgcolor="white", plot_bgcolor="white",
        width=w, height=h, margin=dict(l=10, r=10, t=60, b=10),
        showlegend=False,
    )
    pad = 30
    fig.update_xaxes(visible=False, range=[-pad, w + pad])
    fig.update_yaxes(visible=False, range=[h + pad, -pad])  # row 0 at the top
    save(fig, "04_negative_wordcloud.png")


def plot_05_q_learning_curve():
    curves = pd.read_csv(FIGDATA / "rl_learning_curves.csv")
    fig = go.Figure()
    for col, label, color in [("q_learning_reward_musd", "tabular Q-learning", PAL["blue"]),
                              ("dqn_reward_musd", "DQN (PyTorch)", PAL["orange"])]:
        smooth = pd.Series(curves[col]).rolling(500, min_periods=100).mean()
        fig.add_trace(go.Scatter(x=curves.episode, y=smooth, mode="lines",
                                 line=dict(color=color, width=2.5), name=label))
    w, h = SIZE["05_q_learning_curve.png"]
    style(fig, "Learning curves — both agents converge to the same optimum",
          x="episode", y="cumulative margin per episode ($M)", width=w, height=h)
    save(fig, "05_q_learning_curve.png")


def plot_05_policy_price_path():
    policy = pd.read_csv(RESULTS / "rl_policy.csv")
    margin = pd.read_csv(RESULTS / "rl_vs_fixed_margin.csv")

    fig = make_subplots(rows=1, cols=2, column_widths=[0.52, 0.48],
                        specs=[[{"secondary_y": True}, {}]],
                        subplot_titles=("Learned policy: price dips in weak-sentiment quarters",
                                        "Learned policies vs fixed prices"),
                        horizontal_spacing=0.10)
    fig.add_trace(go.Scatter(
        x=policy.t, y=policy.chosen_price, mode="lines+markers",
        line=dict(color=PAL["blue"], width=2.5, shape="hv"),
        marker=dict(size=9, color=PAL["blue"]), name="chosen price (USD)"),
        row=1, col=1, secondary_y=False)
    fig.add_trace(go.Bar(x=policy.t, y=policy.sentiment_compound, name="quarterly sentiment",
                         marker_color=PAL["green"], opacity=0.22, width=0.6),
                  row=1, col=1, secondary_y=True)
    fig.update_xaxes(tickvals=policy.t, ticktext=policy.launch_quarter, row=1, col=1)
    fig.update_yaxes(range=[850, 1350], title_text="price (USD)", row=1, col=1,
                     secondary_y=False)
    fig.update_yaxes(title_text="sentiment (compound)", secondary_y=True, showgrid=False,
                     row=1, col=1)

    labels = margin.strategy.str.replace(" (learned)", "", regex=False)
    colors = [PAL["blue"] if "learned" in s else PAL["grey"] for s in margin.strategy]
    fig.add_trace(go.Bar(
        x=labels, y=margin.mean_margin_musd, marker_color=colors,
        error_y=dict(type="data", array=margin.std_margin_musd, visible=True,
                     thickness=1.5, width=5, color=INK),
        text=[f"{v:.0f}" for v in margin.mean_margin_musd], textposition="outside",
        textfont=dict(size=12, color=INK), showlegend=False), row=1, col=2)
    fig.update_yaxes(title_text="cumulative margin, 8 quarters ($M)", row=1, col=2)
    fig.update_xaxes(tickangle=30, row=1, col=2)

    w, h = SIZE["05_policy_price_path.png"]
    style(fig, "", width=w, height=h)
    fig.update_layout(title=dict(text="RL pricing agent — learned policy and margins",
                                 x=0.01, xanchor="left",
                                 font=dict(size=21, family=FONT, color=INK)))
    fig.update_annotations(font_size=15)
    save(fig, "05_policy_price_path.png")


def _monthly_sentiment():
    sent = pd.read_csv(RESULTS / "foldable_reviews_sentiment.csv")
    monthly = (sent.groupby("review_month")
               .agg(mean_compound=("vader_compound", "mean"),
                    reviews=("review_id", "size"))
               .sort_index().reset_index())
    return monthly


def plot_06_sentiment_series():
    monthly = _monthly_sentiment()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=monthly.review_month, y=monthly.mean_compound,
                             mode="lines+markers", marker=dict(size=5),
                             line=dict(color=PAL["blue"], width=2),
                             name="mean VADER compound"), secondary_y=False)
    fig.add_trace(go.Bar(x=monthly.review_month, y=monthly.reviews,
                         marker_color=PAL["green"], opacity=0.18, width=0.7,
                         name="review volume"), secondary_y=True)
    w, h = SIZE["06_sentiment_series.png"]
    style(fig, f"Foldable review sentiment — {len(monthly)} months, stable, no trend",
          y="monthly mean sentiment (VADER compound)", width=w, height=h)
    fig.update_yaxes(title_text="reviews per month", secondary_y=True, showgrid=False)
    fig.update_xaxes(tickangle=60, tickfont=dict(size=11))
    save(fig, "06_sentiment_series.png")


def plot_06_sentiment_forecast():
    monthly = _monthly_sentiment()
    forecast = pd.read_csv(RESULTS / "sentiment_forecast.csv")
    show = monthly.tail(24)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=show.review_month, y=show.mean_compound,
                             mode="lines+markers", marker=dict(size=5),
                             line=dict(color=PAL["blue"], width=2.5),
                             name="observed sentiment"))
    fig.add_trace(go.Scatter(x=forecast.month, y=forecast.band_high, mode="lines",
                             line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=forecast.month, y=forecast.band_low, mode="lines",
                             line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(221,107,32,0.15)",
                             name="seed ensemble band"))
    fig.add_trace(go.Scatter(x=forecast.month, y=forecast.forecast_compound,
                             mode="lines+markers", marker=dict(size=5),
                             line=dict(color=PAL["orange"], width=2.5, dash="dash"),
                             name="LSTM forecast (5-seed mean)"))
    fig.add_hline(y=monthly.mean_compound.mean(), line_dash="dot", line_color="grey",
                  line_width=1.5, annotation_text="full-series mean",
                  annotation_position="bottom right", annotation_font_size=13)
    w, h = SIZE["06_sentiment_forecast.png"]
    style(fig, "12-month sentiment forecast — band widens as errors compound",
          y="monthly mean sentiment (VADER compound)", width=w, height=h)
    fig.update_xaxes(tickangle=60, tickfont=dict(size=11))
    save(fig, "06_sentiment_forecast.png")


def plot_kpi_cashflow(cashflow: pd.DataFrame, summary: pd.DataFrame, out: Path):
    """Cumulative cashflow figure — also called by src/kpi.py."""
    cost = float(summary.loc[summary.kpi == "assumed_launch_cost_musd", "value"].iloc[0])
    x = cashflow.launch_quarter
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=cashflow.cumulative_musd, mode="lines+markers",
                             marker=dict(size=8), line=dict(color=PAL["blue"], width=2.5),
                             name="cumulative contribution (learned RL policy)"))
    fig.add_trace(go.Scatter(x=x, y=cashflow[f"net_cashflow_cost_{cost:.0f}m"],
                             mode="lines+markers", marker=dict(size=8, symbol="square"),
                             line=dict(color=PAL["green"], width=2.5, dash="dash"),
                             name=f"net of assumed launch cost (${cost:.0f}M)"))
    fig.add_hline(y=0, line_color="black", line_width=1.5)
    fig.add_hline(y=cost, line_dash="dot", line_color="grey", line_width=1.5,
                  annotation_text="assumed launch cost (break-even for contribution)",
                  annotation_position="top left", annotation_font_size=13)
    be = str(summary.loc[summary.kpi == "break_even_quarter_base", "value"].iloc[0])
    if be != "beyond 8 quarters":
        fig.add_annotation(x=be, y=cost * 0.45, ax=be, ay=0, axref="x", ayref="y",
                           text=f"break-even<br>{be}", showarrow=True, arrowhead=2,
                           arrowcolor=INK, font=dict(size=13, color=INK),
                           align="center")
    w, h = SIZE["kpi_cashflow.png"]
    style(fig, "Nothing foldable 2027 launch — 8-quarter cashflow (simulated demand)",
          x="launch quarter", y="M USD", width=w, height=h)
    fig.write_image(str(out), width=w, height=h, scale=SCALE)
    print(f"  wrote {out.relative_to(ROOT)}  ({w * SCALE}x{h * SCALE}px)")


# ==============================================================================

def main():
    print("CanNothingFold — rendering report figures with Plotly + Kaleido")
    ensure_caches()
    print("rendering figures:")
    plot_fig01_market_context()
    plot_fig02_price_premium()
    plot_fig04_price_distribution()
    plot_fig11_pain_points()
    plot_fig15_rl_sensitivity()
    plot_fig19_cashflow_sensitivity()
    plot_02_permutation_importance()
    plot_02_kmeans_selection()
    plot_02_segments_scatter()
    plot_03_training_curve()
    plot_03_model_comparison()
    plot_04_sentiment_by_model()
    plot_04_sentiment_by_price_tier()
    plot_04_negative_wordcloud()
    plot_05_q_learning_curve()
    plot_05_policy_price_path()
    plot_06_sentiment_series()
    plot_06_sentiment_forecast()
    plot_kpi_cashflow(pd.read_csv(RESULTS / "kpi_cashflow.csv"),
                      pd.read_csv(RESULTS / "kpi_summary.csv"),
                      FIGURES / "kpi_cashflow.png")
    print("done — 19 PNGs in figures/")


if __name__ == "__main__":
    main()
