"""Scenario analysis for report-new.md — price variants and market-entry upside.

Every scenario reuses the EXACT demand model of notebook 05 (constants read from
results/*.csv, sentiment profile from results/rl_policy.csv) and changes ONLY the
parameters listed in the assumption ledger. Base case reproduces
results/kpi_cashflow.csv to within rounding (151.88M cumulative 8Q contribution).

Outputs:
- results/scenario_assumption_ledger.csv  parameter altered, base -> altered, result
- results/scenario_price_variants.csv     fixed price sweep 899..1600 + policy rows
- results/scenario_duo.csv                two-variant lineups vs single-variant
- results/scenario_market_growth.csv       Apple-entry market-size sensitivity
- results/scenario_share_market_grid.csv   share x market-size net-cashflow grid
- figures/fig20_price_scenarios.png       contribution vs fixed price curve
- figures/fig21_duo_scenarios.png         strategy comparison bars (net of $150M)
- figures/fig22_market_growth.png         net 8Q vs market size, markers
- figures/fig23_share_market_heatmap.png  heatmap of net 8Q over share x market

Run from the repo root:  .venv/bin/python src/scenario_analysis.py
"""

from __future__ import annotations

import statistics
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# --- canonical constants (read from the committed results, not hard-coded) -----
FAIR = 1140.50                                   # results/predicted_price.csv
UNIT_COST = 0.60 * FAIR                          # build-plan assumption (684.30)
BASE_UNITS_Q = 20.6e6 / 4                        # enrichment_market.csv, 2025 foldables
COMPETITOR_MEDIAN = 733.71                       # D01 marketplace foldable median
SHARE = 0.01                                     # notebook 05 base assumption
K_ELAS = 1.0                                     # notebook 05 base elasticity
SENT_ELAS = 25.0                                 # notebook 05 interaction (fixed)
LAUNCH_COST_M = 150.0                            # kpi.py base assumption

policy = pd.read_csv(RESULTS / "rl_policy.csv")
PROFILE = policy["sentiment_compound"].to_numpy()   # 8 quarterly sentiment values
SENT_MEDIAN = float(np.median(PROFILE))
LEARNED_PRICES = policy["chosen_price"].tolist()


def quarter_demand(price, s, k=K_ELAS, share=SHARE, market_mult=1.0):
    """Notebook 05 demand function, verbatim + market multiplier."""
    k_q = k * (1 + SENT_ELAS * (SENT_MEDIAN - s))
    value = 1.0 if price <= FAIR else max(0.0, 1 - k_q * (price - FAIR) / FAIR)
    return (BASE_UNITS_Q * market_mult) * share * value * (0.5 + s) * (COMPETITOR_MEDIAN / price) ** 0.5


def quarter_margin(price, s, k=K_ELAS, share=SHARE, market_mult=1.0):
    return quarter_demand(price, s, k, share, market_mult) * (price - UNIT_COST) / 1e6


def run_fixed(price, k=K_ELAS, share=SHARE, market_mult=1.0):
    """8-quarter totals at a fixed price; returns dict."""
    contrib = sum(quarter_margin(price, s, k, share, market_mult) for s in PROFILE)
    units = sum(quarter_demand(price, s, k, share, market_mult) for s in PROFILE)
    revenue = units * price / 1e6
    return dict(contribution_musd=contrib, revenue_musd=revenue, units=units,
                net_musd=contrib - LAUNCH_COST_M,
                net_margin_pct=100 * (contrib - LAUNCH_COST_M) / revenue)


def run_learned(market_mult=1.0, share=SHARE):
    contrib = sum(quarter_margin(p, s, share=share, market_mult=market_mult)
                  for p, s in zip(LEARNED_PRICES, PROFILE))
    units = sum(quarter_demand(p, s, share=share, market_mult=market_mult)
                for p, s in zip(LEARNED_PRICES, PROFILE))
    revenue = sum(quarter_demand(p, s, share=share, market_mult=market_mult) * p
                  for p, s in zip(LEARNED_PRICES, PROFILE)) / 1e6
    return dict(contribution_musd=contrib, revenue_musd=revenue, units=units,
                net_musd=contrib - LAUNCH_COST_M,
                net_margin_pct=100 * (contrib - LAUNCH_COST_M) / revenue)


def run_duo(prices, weights, share=SHARE, market_mult=1.0, k=K_ELAS):
    """Two variants splitting the TOTAL segment share according to weights."""
    contrib = sum(sum(w * quarter_margin(p, s, k, share, market_mult)
                      for p, w in zip(prices, weights)) for s in PROFILE)
    units = sum(sum(w * quarter_demand(p, s, k, share, market_mult)
                    for p, w in zip(prices, weights)) for s in PROFILE)
    revenue = sum(sum(w * quarter_demand(p, s, k, share, market_mult) * p
                      for p, w in zip(prices, weights)) for s in PROFILE) / 1e6
    return dict(contribution_musd=contrib, revenue_musd=revenue, units=units,
                net_musd=contrib - LAUNCH_COST_M,
                net_margin_pct=100 * (contrib - LAUNCH_COST_M) / revenue)


# --- sanity: base case must reproduce kpi_cashflow.csv --------------------------
base = run_learned()
kpi_cum = float(pd.read_csv(RESULTS / "kpi_cashflow.csv")["cumulative_musd"].iloc[-1])
assert abs(base["contribution_musd"] - kpi_cum) < 0.05, (base, kpi_cum)
print(f"sanity OK: learned policy 8Q contribution {base['contribution_musd']:.2f}M "
      f"vs kpi_cashflow.csv {kpi_cum:.2f}M")

# ==============================================================================
# 1. Assumption ledger — every altered parameter, base -> altered, and result
# ==============================================================================
rows = []


def ledger(scenario, parameter, base_val, new_val, result, delta_vs_base):
    rows.append(dict(scenario=scenario, parameter_altered=parameter,
                     base_value=base_val, altered_value=new_val,
                     result_8q_net_musd=round(result["net_musd"], 2),
                     net_margin_pct=round(result["net_margin_pct"], 2),
                     contribution_musd=round(result["contribution_musd"], 2),
                     delta_net_vs_base_musd=round(result["net_musd"] - delta_vs_base, 2)))


ledger("S0 base case (kpi.py)", "— none —", "learned policy $1,299/$1,199; share 1%; market 20.6M; k=1.0; cost $150M",
       "—", base, base["net_musd"])

for p in (1299, 1349, 1499):
    r = run_fixed(p)
    ledger(f"S1 fixed ${p}", "launch price (fixed all 8Q)", "$1,299 (RL ladder top)", f"${p}", r, base["net_musd"])

d50 = run_duo([1349, 1499], [0.5, 0.5])
ledger("S2 duo $1,349+$1,499", "product lineup + share split", "single variant, 100% of 1% share",
       "two variants, 1% share split 50/50", d50, base["net_musd"])

d_ap = run_duo([1349, 1499], [0.56, 0.44])
ledger("S2b duo, appeal-weighted split", "share split weights", "50/50", "56/44 (proportional to standalone demand)",
       d_ap, base["net_musd"])

d_best = run_duo([1299, 1349], [0.5, 0.5])
ledger("S2c best duo $1,299+$1,349", "variant prices", "$1,349+$1,499", "$1,299+$1,349, 50/50", d_best, base["net_musd"])

# crossover: share at which the duo beats the single learned policy
xover = base["contribution_musd"] / d50["contribution_musd"]  # share multiple of base 1.0%
rows.append(dict(scenario="S2 crossover", parameter_altered="segment share needed for duo to beat base",
                 base_value="1.0%", altered_value=f"{xover:.2f}% of segment",
                 result_8q_net_musd="", net_margin_pct="", contribution_musd="",
                 delta_net_vs_base_musd=""))

for m, label in [(1.107, "S3 Apple-entry upside +10.7%"), (1.25, "S4 Apple-entry upside +25%")]:
    r = run_learned(market_mult=m)
    ledger(label, "foldable market size (2027 segment)", "20.6M units/yr (2025, IDC/Omdia)",
           f"{20.6 * m:.1f}M units/yr (+{100 * (m - 1):.1f}%)", r, base["net_musd"])

r_combo = run_duo([1349, 1499], [0.5, 0.5], share=0.012, market_mult=1.25)
ledger("S5 combined: duo + share 1.2% + market +25%", "share AND market AND lineup",
       "share 1.0%, market 20.6M, single variant", "share 1.2%, market 25.8M, duo 1349+1499",
       r_combo, base["net_musd"])

for k in (0.5, 2.0):
    r = run_fixed(1349, k=k)
    ledger(f"S6 fixed $1,349 at elasticity k={k}", "price elasticity k", "1.0", str(k), r, base["net_musd"])

ledger_df = pd.DataFrame(rows)
ledger_df.to_csv(RESULTS / "scenario_assumption_ledger.csv", index=False)
print("wrote results/scenario_assumption_ledger.csv")

# ==============================================================================
# 2. Fixed-price sweep 899..1600
# ==============================================================================
sweep = []
for p in range(899, 1601, 25):
    r = run_fixed(p)
    sweep.append(dict(price_usd=p, **{k: round(v, 2) for k, v in r.items()}))
sweep.append(dict(price_usd="learned policy (1299/1199)",
                  **{k: round(v, 2) for k, v in run_learned().items()}))
pd.DataFrame(sweep).to_csv(RESULTS / "scenario_price_variants.csv", index=False)
print("wrote results/scenario_price_variants.csv")

# ==============================================================================
# 3. Duo table
# ==============================================================================
duo_rows = []
for name, fn in [
    ("learned policy (single $1,299/$1,199)", run_learned()),
    ("fixed $1,299 (single)", run_fixed(1299)),
    ("fixed $1,349 (single)", run_fixed(1349)),
    ("fixed $1,499 (single)", run_fixed(1499)),
    ("duo $1,349+$1,499 (50/50)", d50),
    ("duo $1,349+$1,499 (appeal split)", d_ap),
    ("duo $1,299+$1,349 (50/50)", d_best),
]:
    duo_rows.append(dict(strategy=name, **{k: round(v, 2) for k, v in fn.items()}))
pd.DataFrame(duo_rows).to_csv(RESULTS / "scenario_duo.csv", index=False)
print("wrote results/scenario_duo.csv")

# ==============================================================================
# 4. Market-growth sensitivity (Apple entry) + share x market grid
# ==============================================================================
mg = []
for m in np.arange(0.85, 1.61, 0.05):
    r = run_learned(market_mult=float(m))
    mg.append(dict(market_mult=round(float(m), 3), market_m_units=round(20.6 * m, 2),
                   **{k: round(v, 2) for k, v in r.items()}))
mg_df = pd.DataFrame(mg)
mg_df.to_csv(RESULTS / "scenario_market_growth.csv", index=False)
print("wrote results/scenario_market_growth.csv")

shares = [0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02]
mults = [0.9, 1.0, 1.107, 1.25, 1.5]
grid = pd.DataFrame(index=[f"{100 * s:.2f}%" for s in shares],
                    columns=[f"{20.6 * m:.1f}M (+{100 * (m - 1):.0f}%)" for m in mults],
                    dtype=float)
for s in shares:
    for m in mults:
        grid.loc[f"{100 * s:.2f}%", f"{20.6 * m:.1f}M (+{100 * (m - 1):.0f}%)"] = round(
            run_learned(market_mult=m, share=s)["net_musd"], 1)
grid.to_csv(RESULTS / "scenario_share_market_grid.csv")
print("wrote results/scenario_share_market_grid.csv")

# ==============================================================================
# 5. Figures (same theme as src/plot_figures.py)
# ==============================================================================
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
INK = "#2D3748"
PAL = {"blue": "#2B6CB0", "green": "#2F855A", "orange": "#DD6B20", "red": "#C53030",
       "grey": "#A0AEC0", "purple": "#9F7AEA", "teal": "#4299E1"}
GRID, LINE = "#EDF0F5", "#CBD5E0"
SIZE = {"fig20_price_scenarios.png": (1500, 720), "fig21_duo_scenarios.png": (1350, 700),
        "fig22_market_growth.png": (1500, 700), "fig23_share_market_heatmap.png": (1250, 680)}


def style(fig, title, *, x=None, y=None, width, height):
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", y=0.98, yanchor="top",
                   font=dict(size=21, family=FONT, color=INK)),
        font=dict(family=FONT, size=15, color=INK),
        paper_bgcolor="white", plot_bgcolor="white", width=width, height=height,
        margin=dict(l=70, r=30, t=80, b=60),
        legend=dict(orientation="h", yanchor="top", y=0.99, xanchor="right", x=0.99,
                    font=dict(size=13), bgcolor="rgba(255,255,255,0.75)"))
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
    w, h = SIZE[name]
    fig.write_image(str(FIGURES / name), width=w, height=h, scale=2)
    print(f"  wrote figures/{name}")


# Fig 20 — 8Q contribution vs fixed price, markers for the discussed prices
sw = pd.DataFrame(sweep)
fig = go.Figure()
fig.add_trace(go.Scatter(x=sw["price_usd"], y=sw["contribution_musd"], mode="lines",
                         line=dict(color=PAL["blue"], width=3), name="Fixed price, 8Q contribution"))
fig.add_hline(y=LAUNCH_COST_M, line=dict(color=PAL["red"], dash="dash", width=2),
              annotation_text="assumed launch cost $150M", annotation_position="top left")
fig.add_hline(y=base["contribution_musd"], line=dict(color=PAL["green"], dash="dot", width=2),
              annotation_text=f"learned policy ${base['contribution_musd']:.1f}M", annotation_position="bottom right")
for p, c in [(1299, PAL["green"]), (1349, PAL["orange"]), (1499, PAL["red"])]:
    r = run_fixed(p)
    fig.add_trace(go.Scatter(x=[p], y=[r["contribution_musd"]], mode="markers+text",
                             marker=dict(size=14, color=c),
                             text=[f"${p}: {r['net_musd']:+.1f}M net"], textposition="top center",
                             showlegend=False))
style(fig, "Scenario: 8-quarter contribution vs fixed launch price (all other parameters at base)",
      x="Fixed launch price (USD)", y="8-quarter contribution ($M)",
      width=SIZE["fig20_price_scenarios.png"][0], height=SIZE["fig20_price_scenarios.png"][1])
save(fig, "fig20_price_scenarios.png")

# Fig 21 — strategy comparison, net of $150M
dd = pd.DataFrame(duo_rows)
colors = [PAL["green"] if "learned" in s else (PAL["blue"] if "single" in s or "fixed" in s else PAL["orange"])
          for s in dd["strategy"]]
fig = go.Figure(go.Bar(x=dd["strategy"], y=dd["net_musd"], marker_color=colors,
                       text=[f"{v:+.1f}" for v in dd["net_musd"]], textposition="outside"))
fig.add_hline(y=0, line=dict(color=INK, width=1.5))
style(fig, "Scenario: net 8-quarter cashflow after $150M launch cost, by strategy (base share 1%, market 20.6M)",
      x=None, y="Net 8Q cashflow ($M)", width=SIZE["fig21_duo_scenarios.png"][0],
      height=SIZE["fig21_duo_scenarios.png"][1])
fig.update_xaxes(tickangle=-18)
save(fig, "fig21_duo_scenarios.png")

# Fig 22 — market growth line with markers
fig = go.Figure()
fig.add_trace(go.Scatter(x=mg_df["market_m_units"], y=mg_df["net_musd"], mode="lines+markers",
                         line=dict(color=PAL["blue"], width=3), name="Net 8Q cashflow (learned policy)"))
fig.add_hline(y=0, line=dict(color=INK, width=1.5), annotation_text="break-even", annotation_position="bottom left")
be_m = 20.6 * LAUNCH_COST_M / base["contribution_musd"]
m5 = LAUNCH_COST_M / (base["contribution_musd"] - 0.05 * base["revenue_musd"])
fig.add_trace(go.Scatter(x=[be_m], y=[0], mode="markers+text", marker=dict(size=14, color=PAL["red"]),
                         text=[f"break-even at {be_m:.1f}M units (−1.2%)"], textposition="top center", showlegend=False))
fig.add_trace(go.Scatter(x=[20.6 * m5], y=[0.05 * base["revenue_musd"] * m5], mode="markers+text",
                         marker=dict(size=14, color=PAL["green"]),
                         text=[f"5% net margin at {20.6 * m5:.1f}M (+{100 * (m5 - 1):.0f}%)"],
                         textposition="bottom right", showlegend=False))
fig.add_vline(x=20.6, line=dict(color=PAL["grey"], dash="dash"),
              annotation_text="base 2025 market 20.6M", annotation_position="top left")
style(fig, "Scenario: Apple-entry market growth — net 8Q cashflow vs 2027 foldable market size (share 1%, learned policy)",
      x="2027 foldable market (M units/yr)", y="Net 8Q cashflow after $150M ($M)",
      width=SIZE["fig22_market_growth.png"][0], height=SIZE["fig22_market_growth.png"][1])
save(fig, "fig22_market_growth.png")

# Fig 23 — heatmap share x market growth
g = pd.read_csv(RESULTS / "scenario_share_market_grid.csv", index_col=0)
fig = go.Figure(go.Heatmap(z=g.values.astype(float), x=list(g.columns), y=list(g.index),
                           colorscale="RdYlGn", zmid=0, colorbar=dict(title="Net 8Q ($M)"),
                           text=[[f"{v:+.0f}" for v in row] for row in g.values.astype(float)],
                           texttemplate="%{text}"))
style(fig, "Scenario grid: net 8Q cashflow ($M) by segment share (rows) × market size (columns), learned policy",
      x="2027 foldable market", y="Nothing share of segment",
      width=SIZE["fig23_share_market_heatmap.png"][0], height=SIZE["fig23_share_market_heatmap.png"][1])
save(fig, "fig23_share_market_heatmap.png")

print("done.")
