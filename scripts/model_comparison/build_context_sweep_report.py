"""Context-length sweep of Chronos-3 (tiny and base) on the walk-forward CV.

Reads the `chronos3_*ctx*_day1_stitched` run directories (predictions +
metadata, no model is re-run) and writes `<out>/index.html`: MAE against
context length per horizon, run time against context length, a table, and paired
differences vs the 4000h run of the same size (95% moving-block bootstrap, see
`uncertainty.py`). Reference models (single context) are drawn as horizontal
lines.

    python scripts/model_comparison/build_context_sweep_report.py
"""

import argparse
import datetime
import html
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots
from uncertainty import BLOCK_DAYS, paired_difference, row_index, row_loss

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "model_comparison"
HORIZONS = (1, 12, 24)
REFERENCE_CONTEXT = 4000
# (size, context) -> run directory
RUNS = {
    ("tiny", 1024): "chronos3_tiny_ctx1024_day1_stitched",
    ("tiny", 4000): "chronos3_tiny_ctx4000_day1_stitched",
    ("tiny", 8760): "chronos3_tiny_ctx8760_day1_stitched",
    ("tiny", 16384): "chronos3_tiny_ctx16384_day1_stitched",
    ("tiny", 32768): "chronos3_tiny_ctx32768_day1_stitched",
    ("base", 4000): "chronos3_ctx4000_day1_stitched",
    ("base", 8760): "chronos3_ctx8760_day1_stitched",
    ("base", 16384): "chronos3_ctx16384_day1_stitched",
    ("base", 32768): "chronos3_ctx32768_day1_stitched",
}
SIZE_LABEL = {"tiny": "Chronos-3 tiny (25M)", "base": "Chronos-3 base (473M)"}
COLOUR = {"tiny": "#E69F00", "base": "#0072B2"}
# single-context reference models: label -> (run directory, colour)
REFERENCES = {
    "Chronos-2 (4000h)": ("chronos2_ctx4000_day1_stitched", "#56B4E9"),
    "t0-gamma (1024h)": ("t0_gamma_day1_stitched", "#9932CC"),
    "Kumo-Tabular": ("kumotabular_n8_full_forecast_safe", "#009E73"),
    "TabICL": ("tabicl_n8_full_forecast_safe", "#CC79A7"),
    "HGB quantile": ("hgb_quantile_q7_forecast_safe", "#777777"),
}
HISTORY_NOTE = (
    "Load starts 2021-01-01: fold 0 (test from 2023-06) has about 20800 h of "
    "history and the last fold about 36000 h. Contexts above 20800 h are only "
    "partly filled in the early folds (the model pads on the left)."
)


def read_run(directory):
    path = RESULTS / directory
    (predictions,) = path.glob("*_cv_predictions.parquet")
    metadata = list(path.glob("*_metadata.json"))  # absent for the oldest runs
    return pl.read_parquet(predictions), (
        json.loads(metadata[0].read_text()) if metadata else None
    )


def point_mae(df):
    return {
        h: float((df[f"pred_{h}h__q_0.5"] - df[f"{h}h"]).abs().mean()) for h in HORIZONS
    }


def interval(df):
    covered = [
        (
            (df[f"{h}h"] >= df[f"pred_{h}h__q_0.05"])
            & (df[f"{h}h"] <= df[f"pred_{h}h__q_0.95"])
        ).mean()
        for h in HORIZONS
    ]
    width = [
        (df[f"pred_{h}h__q_0.95"] - df[f"pred_{h}h__q_0.05"]).mean() for h in HORIZONS
    ]
    return float(np.mean(covered)), float(np.mean(width))


def mean_mae_loss(df):
    return np.mean([row_loss(df, "mae", h) for h in HORIZONS], axis=0)


def fmt_diff(summary):
    return f"{summary['mean']:+.1f} [{summary['low']:+.1f}, {summary['high']:+.1f}]"


parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, default=RESULTS / "context_sweep")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

runs = {key: read_run(d) for key, d in RUNS.items()}
refs = {label: read_run(d) for label, (d, _) in REFERENCES.items()}

stats = {}
for (size, ctx), (df, meta) in runs.items():
    mae = point_mae(df)
    coverage, width = interval(df)
    stats[(size, ctx)] = dict(
        mae=mae,
        avg=float(np.mean(list(mae.values()))),
        coverage=coverage,
        width=width,
        duration=meta["duration_s"],
    )
ref_stats = {label: point_mae(df) for label, (df, _) in refs.items()}

# ---- figure: MAE vs context per horizon + run time ----
fig = make_subplots(
    rows=1,
    cols=4,
    horizontal_spacing=0.06,
    subplot_titles=[f"MAE {h}h (MW)" for h in HORIZONS]
    + ["Run time of the full CV (s)"],
)
for col, h in enumerate(HORIZONS, start=1):
    for size in ("tiny", "base"):
        ctxs = sorted(c for (s, c) in runs if s == size)
        fig.add_trace(
            go.Scatter(
                x=ctxs,
                y=[stats[(size, c)]["mae"][h] for c in ctxs],
                mode="lines+markers",
                name=SIZE_LABEL[size],
                legendgroup=size,
                showlegend=col == 1,
                line=dict(color=COLOUR[size]),
                hovertemplate="%{x} h: %{y:.0f} MW<extra>"
                + SIZE_LABEL[size]
                + "</extra>",
            ),
            row=1,
            col=col,
        )
    for label, (_, colour) in REFERENCES.items():
        fig.add_trace(
            go.Scatter(
                x=[1024, 32768],
                y=[ref_stats[label][h]] * 2,
                mode="lines",
                name=label,
                legendgroup=label,
                showlegend=col == 1,
                line=dict(color=colour, dash="dot", width=1.5),
                hovertemplate=label + ": %{y:.0f} MW<extra></extra>",
            ),
            row=1,
            col=col,
        )
for size in ("tiny", "base"):
    ctxs = sorted(c for (s, c) in runs if s == size)
    fig.add_trace(
        go.Scatter(
            x=ctxs,
            y=[stats[(size, c)]["duration"] for c in ctxs],
            mode="lines+markers",
            name=SIZE_LABEL[size],
            legendgroup=size,
            showlegend=False,
            line=dict(color=COLOUR[size]),
            hovertemplate="%{x} h: %{y:.0f} s<extra>" + SIZE_LABEL[size] + "</extra>",
        ),
        row=1,
        col=4,
    )
for col in range(1, 5):
    fig.update_xaxes(
        type="log",
        title_text="context (hours, log scale)",
        tickvals=[1024, 4000, 8760, 16384, 32768],
        row=1,
        col=col,
    )
fig.update_yaxes(type="log", row=1, col=4)
fig.update_layout(height=500, width=1500, legend=dict(orientation="h", y=-0.3))

# ---- tables ----
rows = []
diff_rows = []
for size, ctx in sorted(runs, key=lambda k: (k[0] != "tiny", k[1])):
    s = stats[(size, ctx)]
    rows.append(
        f"<tr><td>{size}</td><td>{ctx}</td>"
        + "".join(f"<td>{s['mae'][h]:.1f}</td>" for h in HORIZONS)
        + f"<td><b>{s['avg']:.1f}</b></td><td>{s['coverage']:.3f}</td><td>{s['width']:.0f}</td>"
        f"<td>{s['duration']:.0f}</td><td><code>{html.escape(RUNS[(size, ctx)])}</code></td></tr>"
    )
    if ctx == REFERENCE_CONTEXT:
        continue
    df = runs[(size, ctx)][0]
    ref_df = runs[(size, REFERENCE_CONTEXT)][0]
    assert (df["prediction_time"] == ref_df["prediction_time"]).all()
    day, fold = row_index(df)
    cells = [
        paired_difference(row_loss(df, "mae", h), row_loss(ref_df, "mae", h), day, fold)
        for h in HORIZONS
    ]
    cells.append(paired_difference(mean_mae_loss(df), mean_mae_loss(ref_df), day, fold))
    diff_rows.append(
        f"<tr><td>{size}</td><td>{ctx}</td>"
        + "".join(f"<td>{fmt_diff(c)}</td>" for c in cells)
        + f"<td>{cells[-1]['n_lower']}/8</td></tr>"
    )

# base 16384 vs 8760 (is the longest step still worth it?)
b16, b8 = runs[("base", 16384)][0], runs[("base", 8760)][0]
day, fold = row_index(b16)
extra = paired_difference(mean_mae_loss(b16), mean_mae_loss(b8), day, fold)

# ---- provenance ----
meta_any = runs[("base", 16384)][1]
versions = {k: v for k, v in meta_any["versions"].items() if v}
sources = "".join(
    f"<li><code>{html.escape(str((RESULTS / d).resolve().relative_to(ROOT)))}</code> "
    f"(<code>{html.escape(runs[k][1]['command'])}</code>, run {runs[k][1]['date']}, "
    f"commit <code>{runs[k][1]['git_commit'][:7]}</code>"
    f"{' + uncommitted changes' if runs[k][1]['git_modified_files'] else ''})</li>"
    for k, d in RUNS.items()
)
ref_sources = "".join(
    f"<li>{html.escape(label)}: <code>{html.escape(str((RESULTS / d).resolve().relative_to(ROOT)))}</code></li>"
    for label, (d, _) in REFERENCES.items()
)
page = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Chronos-3 context-length sweep</title>
<style>body{{font-family:sans-serif;max-width:1500px;margin:1em auto;padding:0 1em}}
table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #bbb;padding:3px 7px;text-align:right}}
td:nth-child(1),td:nth-child(2),th:nth-child(1){{text-align:left}}.note{{color:#444;font-size:13px}}</style></head><body>
<h1>Chronos-3 context-length sweep</h1>
<p>Zero-shot Chronos-3 (tiny: <code>amazon/chronos-3-tiny</code>, base: <code>amazon/chronos-3-base</code>)
on the 8-fold walk-forward CV (17466 pooled rows, horizons 1/12/24 h, quantiles 5/50/95%), with
only the context length (hours of past load and covariates given to the model) changed. Everything
else is identical across runs: temperature of the 10 cities + calendar covariates, day1 weather
forecasts for the past and steps 1-18, day2 for steps 19-24, <code>batch_size=256</code>,
<code>cross_learning=False</code>, default Chronos-3 <code>predict</code> options. MAE uses the median forecast.
Dotted lines: other models, each run with a single context (their context was not varied).</p>
<p class="note">{HISTORY_NOTE} The model maximum is 32768 h. Chronos-3 forecasts histories of at most 1024
steps from a 4x upsampled context (package default <code>context_upsampling=True</code>, read in the package code, not
tested by switching it off), which probably explains why the 1024 h run is much better at 1 h and why it costs as
much as the 4000 h run. The sweep was run once per setting; the sizes and contexts were not tuned on separate data, so
the best context is selected on the test folds.</p>
{fig.to_html(full_html=False, include_plotlyjs="cdn")}
<h2>Results</h2>
<table><thead><tr><th>size</th><th>context (h)</th><th>MAE 1h</th><th>MAE 12h</th><th>MAE 24h</th><th>MAE avg</th>
<th>90% coverage</th><th>90% width (MW)</th><th>CV time (s)</th><th>run directory</th></tr></thead><tbody>
{"".join(rows)}</tbody></table>
<p class="note">MAE in MW, pooled over the 8 folds. Coverage and width: 5%-95% interval, averaged over horizons.
CV time: total duration of the run on one NVIDIA L4 (<code>gpu-2</code>), including about 250 s of data preparation.</p>
<h2>Paired difference vs the {REFERENCE_CONTEXT} h run of the same size</h2>
<p>MAE difference in MW (negative is better), with 95% moving-block bootstrap interval; last column: folds (of 8)
where the average MAE is lower.</p>
<table><thead><tr><th>size</th><th>context (h)</th><th>1h</th><th>12h</th><th>24h</th><th>average</th><th>folds better</th></tr></thead><tbody>
{"".join(diff_rows)}</tbody></table>
<p>Base, 16384 h vs 8760 h: average MAE {fmt_diff(extra)} MW, lower in {extra["n_lower"]}/8 folds.</p>
<p class="note">Intervals: 95% moving-block bootstrap ({BLOCK_DAYS}-day blocks over daily mean differences of the
pooled test rows; conditional on the fitted zero-shot models). The folds are not independent (adjacent test blocks,
8 seasons), so no t-interval across folds is shown.</p>
<h2>Provenance</h2>
<p>Page built {datetime.datetime.now().isoformat(timespec="seconds")} by
<code>scripts/model_comparison/build_context_sweep_report.py</code> from the following run directories (no model re-run).
All runs: <code>--weather forecast --device cuda</code> on <code>gpu-2</code> (NVIDIA L4), versions
{html.escape(", ".join(f"{k} {v}" for k, v in versions.items()))}.</p>
<ul>{sources}</ul>
<p>Reference models (single context):</p><ul>{ref_sources}</ul>
</body></html>
"""
(args.out / "index.html").write_text(page)
print("wrote", args.out / "index.html")
