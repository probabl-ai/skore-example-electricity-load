"""
Build an HTML report comparing hgb_mean, tabicl and chronos2 from the
`*_cv_predictions.parquet` files written by `cross_validate_models.py` (no
re-running any model): a metrics table (MAE, MAPE, pinball-d2, coverage/width,
from `compare_predictions.compute_scores`) and links to true-vs-predicted
plots.

Plots are written as separate standalone HTML files under `<dir>/plots/` (kept
out of the main page so it stays small and fast to load). There is one page per
horizon (`all_models_<horizon>h.html`) that stacks every model with tied axes,
instead of one page per model and horizon: the combined pages carry the same
series and avoid duplicating the embedded data. For models with quantiles, the
plot shows the true load, the median prediction as a line, and the outermost
quantile interval (e.g. 5%-95%) as a shaded band, rather than a separate line
per quantile. A separate `pareto.html` page compares average MAPE and average
pinball loss against total fit + predict time and against predict time only.

With `--operator`, the ENTSO-E day-ahead load forecast (the French TSO's
operational forecast) is added as an extra 24h-only reference: it appears in
the metrics table, the 24h true-vs-predicted page, the absolute-metric bars and
the paired-difference figure. It has no quantiles and no fit time, so it is not
shown in the pinball, coverage/width or Pareto figures.

    python scripts/model_comparison/build_cv_report.py results/model_comparison/my_study --operator

Writes `<dir>/report.html`, `<dir>/pareto.html` and
`<dir>/plots/all_models_<horizon>h.html`.
"""

import argparse
import datetime
import re
import subprocess
import sys
from html import escape
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from compare_predictions import (
    compare,
    compute_scores,
    horizons_of,
    quantile_levels_of,
    read_predictions,
    table_from_results,
)
from model_registry import canonical_order, model_colour
from plotly.subplots import make_subplots
from sklearn.metrics import mean_pinball_loss
from uncertainty import (
    INTERVAL_NOTE,
    average_row_loss,
    error_bar,
    paired_difference,
    row_index,
    row_loss,
)

from electricity_load_forecasting import data_dir
from electricity_load_forecasting.metrics import PINBALL_AVG_LEVELS, PINBALL_LEVELS

OPERATOR_HORIZON = 24
OPERATOR_NAME = "operator_day_ahead"
SHORT_LABELS = {
    "hgb_mean": "HGB mean",
    "hgb_mean_fast": "HGB mean fast",
    "hgb_quantile_q7": "HGB q7",
    "hgb_quantile_recal_q7": "HGB q7 recal",
    "hgb_quantile_conformal_q7": "HGB q7 conf",
    "tabicl_n8_full": "TabICL n8",
    "tabicl_recal_n8_full": "TabICL n8 recal",
    "tabicl_conformal_n8": "TabICL n8 conf",
    "tabicl_forecast_ctx1024_n4": "TabICLForecaster",
    "chronos2_ctx4000": "Chronos-2 4000h",
    "chronos2_ctx8192": "Chronos-2 8192h",
    "chronos3_ctx4000": "Chronos-3 base 4000h",
    "chronos3_ctx16384": "Chronos-3 base 16384h",
    "chronos3_ctx32768": "Chronos-3 base 32768h",
    "chronos3_tiny_ctx4000": "Chronos-3 tiny 4000h",
    "chronos3_tiny_ctx32768": "Chronos-3 tiny 32768h",
    "kumo_tabular": "Kumo-Tabular",
    "kumo_forecast": "KumoForecast",
    "t0_gamma": "t0-gamma",
}
SUMMARY_LABELS = {
    "hgb_mean": "HGB mean",
    "hgb_mean_fast": "HGB mean fast",
    "tabicl_n8_full": "TabICL",
    "tabicl_recal_n8_full": "TabICL recalibrated",
    "tabicl_forecast_ctx1024_n4": "TabICL forecast",
    "kumo_tabular": "Kumo-Tabular",
    "kumo_forecast": "KumoForecast",
    "chronos2_ctx4000": "Chronos-2 4000h",
    "chronos2_ctx8192": "Chronos-2 8192h",
    "chronos3_ctx4000": "Chronos-3 base 4000h",
    "chronos3_ctx16384": "Chronos-3 base 16384h",
    "chronos3_ctx32768": "Chronos-3 base 32768h",
    "chronos3_tiny_ctx4000": "Chronos-3 tiny 4000h",
    "chronos3_tiny_ctx32768": "Chronos-3 tiny 32768h",
    "hgb_quantile_q7": "HGB quantile",
    "hgb_quantile_recal_q7": "HGB quantile recalibrated",
    "t0_gamma": "t0-gamma",
}
LABELS = SHORT_LABELS


def short_label(name):
    return LABELS.get(name, name)


PRED_COLOR = "#1f77b4"

parser = argparse.ArgumentParser()
parser.add_argument("dir", type=Path)
parser.add_argument(
    "--operator",
    action="store_true",
    help="add the ENTSO-E day-ahead forecast as a 24h-only reference",
)
parser.add_argument(
    "--models",
    help="comma-separated model names to include (default: all in the directory)",
)
parser.add_argument(
    "--summary_labels",
    action="store_true",
    help="use the short labels for the publication summary",
)
parser.add_argument(
    "--pareto_only",
    type=Path,
    help="write only the Pareto page to this path and exit",
)
parser.add_argument("--figure_height", type=int, default=450)
parser.add_argument("--page_width", type=int, default=1100)
parser.add_argument(
    "--note",
    help="extra paragraph added under the report title (plain text)",
)
args = parser.parse_args()
LABELS = SUMMARY_LABELS if args.summary_labels else SHORT_LABELS
FIGURE_HEIGHT = args.figure_height
PAGE_WIDTH = args.page_width


paths = sorted(args.dir.glob("*_cv_predictions.parquet"))
if not paths:
    raise SystemExit(f"no *_cv_predictions.parquet found in {args.dir}")
if args.models:
    wanted = {name.strip() for name in args.models.split(",") if name.strip()}
    present = {p.stem.removesuffix("_cv_predictions") for p in paths}
    missing = sorted(wanted - present)
    if missing:
        raise SystemExit(f"unknown model(s) in --models: {', '.join(missing)}")
    paths = [p for p in paths if p.stem.removesuffix("_cv_predictions") in wanted]
frames = {
    p.stem.removesuffix("_cv_predictions"): read_predictions(p).sort("prediction_time")
    for p in paths
}
frames = {name: frames[name] for name in canonical_order(frames)}
MODEL_COLORS = {name: model_colour(name, i) for i, name in enumerate(frames)}
_first = next(iter(frames.values()))
for _name, _df in frames.items():
    if not _df.select("prediction_time", "split").equals(
        _first.select("prediction_time", "split")
    ):
        raise SystemExit(f"{_name} is not on the same rows (prediction_time, split)")
DAY, FOLD = row_index(_first)

results, table = compare(paths)


def load_operator_day_ahead(reference, horizon=OPERATOR_HORIZON):
    """ENTSO-E day-ahead forecast aligned to ``reference``'s rows.

    The CSV column is a forecast for the interval labelled by its timestamp,
    so it is matched to ``prediction_time + horizon`` (the target time), the
    same convention as the actual ``{horizon}h`` column. Rows are returned in
    ``reference`` order so row-level losses stay aligned with ``DAY``/``FOLD``.
    """
    files = sorted(data_dir().glob("Total Load - Day Ahead*.csv"))
    if not files:
        raise SystemExit(f"no day-ahead load CSVs in {data_dir()}")
    hourly = (
        pl.concat(pl.read_csv(path, null_values=["N/A", "-"]) for path in files)
        .select(
            pl.col("Time (UTC)")
            .str.split(by=" - ")
            .list.first()
            .str.to_datetime("%d.%m.%Y %H:%M", time_zone="UTC")
            .alias("time"),
            pl.col("Day-ahead Total Load Forecast [MW] - BZN|FR")
            .cast(pl.Float64)
            .alias("operator"),
        )
        .group_by(pl.col("time").dt.truncate("1h"))
        .agg(pl.col("operator").mean())
        .sort("time")
    )
    target = reference.select(
        "prediction_time",
        "split",
        pl.col(f"{horizon}h").alias("actual"),
        pl.col("prediction_time").add(pl.duration(hours=horizon)).alias("time"),
    )
    joined = target.join(hourly, on="time", how="left", maintain_order="left")
    if joined["operator"].null_count():
        raise SystemExit("operator forecast has missing values on the CV rows")
    return joined.select(
        "prediction_time",
        "split",
        pl.col("actual").alias(f"{horizon}h"),
        pl.col("operator").alias(f"pred_{horizon}h"),
    )


if args.operator:
    operator = load_operator_day_ahead(_first)
    frames[OPERATOR_NAME] = operator
    results[OPERATOR_NAME] = {
        key: value
        for key, value in compute_scores(operator).items()
        if not key.endswith("__average")
    }
    table = table_from_results(results)


def time_breakdown(path):
    """Fit, score and total time over all CV folds for one prediction file.

    Uses the per-fold timings in the sibling scores CSV when available, and
    falls back to the total printed in the run log for older runs (in which
    case the fit/score split is unknown).
    """
    source = path.resolve()
    stem = path.stem.removesuffix("_cv_predictions")
    candidates = []
    for directory in (path.parent, source.parent):
        candidates.append(directory / f"{stem}_scores.csv")
        candidates.extend(sorted(directory.glob("*_scores.csv")))
    for score_path in dict.fromkeys(candidates):
        if not score_path.exists():
            continue
        scores = pl.read_csv(score_path)
        if {"fit_time", "score_time"} <= set(scores.columns):
            fit = float(scores["fit_time"].sum())
            score = float(scores["score_time"].sum())
            return fit, score, fit + score
    for directory in (source.parent, path.parent):
        log_path = directory / "run.log"
        if log_path.exists():
            matches = re.findall(
                r":\s*([\d.]+)s total", log_path.read_text(errors="replace")
            )
            if matches:
                return None, None, float(matches[-1])
    return None, None, None


def average_pinball_loss(df, horizon=None):
    """Mean pinball loss (MW) over the 5% and 95% quantiles, one horizon or all."""
    hs = [horizon] if horizon is not None else horizons_of(df)
    levels = quantile_levels_of(df, hs[0])
    chosen = [
        q
        for q in levels
        if any(abs(q - target) < 1e-9 for target in PINBALL_AVG_LEVELS)
    ]
    if not chosen:
        return None
    losses = []
    for h in hs:
        y = df[f"{h}h"].to_numpy()
        for q in chosen:
            losses.append(
                mean_pinball_loss(y, df[f"pred_{h}h__q_{q}"].to_numpy(), alpha=q)
            )
    return float(np.mean(losses))


def pinball_row_loss(df, horizon):
    """Per-row pinball loss (MW) at one horizon, over the 5% and 95% quantiles."""
    levels = quantile_levels_of(df, horizon)
    chosen = [
        q
        for q in levels
        if any(abs(q - target) < 1e-9 for target in PINBALL_AVG_LEVELS)
    ]
    if not chosen:
        return None
    return np.mean([row_loss(df, "pinball", horizon, q) for q in chosen], axis=0)


fold_scores = {}
for name, df in frames.items():
    splits = sorted(df["split"].unique().to_list())
    per_fold = [compute_scores(df.filter(pl.col("split") == split)) for split in splits]
    fold_scores[name] = {
        key: np.array([fold[key] for fold in per_fold], dtype=float)
        for key in per_fold[0]
    }

fold_pinball = {}
for name, df in frames.items():
    splits = sorted(df["split"].unique().to_list())
    values = [
        average_pinball_loss(df.filter(pl.col("split") == split)) for split in splits
    ]
    fold_pinball[name] = (
        None if any(value is None for value in values) else np.array(values)
    )

BAR_METRICS = [
    ("mae__{h}h", "MAE (MW)", 1.0),
    ("mape__{h}h", "MAPE (%)", 100.0),
    ("d2_pinball_score__{h}h__q_0.5", "median pinball-d2", 1.0),
    ("d2_pinball_score__{h}h__q_0.05", "q0.05 pinball-d2", 1.0),
    ("d2_pinball_score__{h}h__q_0.95", "q0.95 pinball-d2", 1.0),
    ("coverage_90__{h}h", "90% coverage", 1.0),
    ("width_90__{h}h", "90% width (MW)", 1.0),
]
# (kind, quantile level, label) of the row-level losses shown in the paired
# difference plot; all are lower-is-better means over rows
DIFF_METRICS = [
    ("mae", None, "MAE (MW)"),
    ("mape", None, "MAPE (%)"),
    ("pinball", 0.5, "median pinball loss (MW)"),
    ("pinball", 0.05, "q0.05 pinball loss (MW)"),
    ("pinball", 0.95, "q0.95 pinball loss (MW)"),
    ("width", None, "90% width (MW)"),
]
HORIZON_COLORS = {1: "#1f77b4", 12: "#ff7f0e", 24: "#2ca02c"}


def baseline_name(template):
    if template.startswith(("mae__", "mape__")):
        candidates = [
            name
            for name in frames
            if name.startswith("hgb_mean") and "fast" not in name
        ]
    else:
        candidates = [
            name
            for name in frames
            if name.startswith("hgb_quantile_q7") and "recal" not in name
        ]
    if candidates:
        return sorted(candidates)[0]
    prefix = "hgb_mean" if template.startswith(("mae__", "mape__")) else "hgb_quantile"
    fallback = sorted(name for name in frames if name.startswith(prefix))
    return fallback[0] if fallback else None


def bars_figure(fold_scores):
    horizons = horizons_of(next(iter(frames.values())))
    n_rows = (len(BAR_METRICS) + 1) // 2
    fig = make_subplots(
        rows=n_rows,
        cols=2,
        subplot_titles=[label for _, label, _ in BAR_METRICS],
        horizontal_spacing=0.14,
        vertical_spacing=0.08,
    )
    for i, (template, label, scale) in enumerate(BAR_METRICS):
        row, col = divmod(i, 2)
        row, col = row + 1, col + 1
        data = {}
        for name in frames:
            values = {
                h: scale * float(np.mean(fold_scores[name][template.format(h=h)]))
                for h in horizons
                if template.format(h=h) in fold_scores[name]
            }
            if values:
                data[name] = values
        models = canonical_order(data)
        for h in horizons:
            fig.add_trace(
                go.Bar(
                    x=[data[name].get(h) for name in models],
                    y=models,
                    orientation="h",
                    marker_color=HORIZON_COLORS.get(h, PRED_COLOR),
                    name=f"{h}h",
                    showlegend=i == 0,
                    hovertemplate=(
                        "%{y}<br>" + f"{h}h " + label + ": %{x:.3g}<extra></extra>"
                    ),
                ),
                row=row,
                col=col,
            )
        if template.startswith("coverage_90__"):
            fig.add_vline(
                x=0.9,
                line={"color": "gray", "dash": "dash"},
                annotation_text="90%",
                annotation_position="top",
                row=row,
                col=col,
            )
        fig.update_yaxes(autorange="reversed", row=row, col=col)
        fig.update_xaxes(title_text=label, row=row, col=col)
    fig.update_layout(
        height=550 * n_rows,
        barmode="group",
        title="Absolute metrics by horizon (mean across folds)",
        margin={"t": 55, "b": 40, "l": 100, "r": 25},
    )
    return fig


def differences_figure():
    horizons = horizons_of(next(iter(frames.values())))
    n_rows = (len(DIFF_METRICS) + 1) // 2
    fig = make_subplots(
        rows=n_rows,
        cols=2,
        subplot_titles=[label for _, _, label in DIFF_METRICS],
        horizontal_spacing=0.14,
        vertical_spacing=0.08,
    )
    for i, (kind, q, label) in enumerate(DIFF_METRICS):
        row, col = divmod(i, 2)
        row, col = row + 1, col + 1
        baseline = baseline_name(
            "mae__{h}h" if kind in ("mae", "mape") else "d2_pinball_score__{h}h__q_0.5"
        )
        if baseline is None:
            continue
        data = {}
        for name in frames:
            if name == baseline:
                continue
            summaries = {}
            for h in horizons:
                if f"{h}h" not in frames[name].columns:
                    continue
                losses = row_loss(frames[name], kind, h, q)
                base = row_loss(frames[baseline], kind, h, q)
                if losses is None or base is None:
                    continue
                summaries[h] = paired_difference(losses, base, DAY, FOLD)
            if summaries:
                data[name] = summaries
        models = canonical_order(data)
        for j, h in enumerate(horizons):
            active = [name for name in models if h in data[name]]
            if not active:
                continue
            color = HORIZON_COLORS.get(h, PRED_COLOR)
            # models are on integer y positions; horizons and folds are offsets
            offset = (j - (len(horizons) - 1) / 2) * 0.27
            fold_x, fold_y, fold_text = [], [], []
            for k, name in enumerate(models):
                if h not in data[name]:
                    continue
                folds = data[name][h]["folds"]
                fold_x += list(folds)
                fold_y += [
                    k + offset + (f - len(folds) / 2) * 0.012 for f in range(len(folds))
                ]
                fold_text += [f"{name}, {h}h, fold {f}" for f in range(len(folds))]
            fig.add_trace(
                go.Scatter(
                    x=fold_x,
                    y=fold_y,
                    mode="markers",
                    marker={"size": 4, "color": color, "opacity": 0.55},
                    text=fold_text,
                    hovertemplate="%{text}: %{x:+.3g}<extra></extra>",
                    legendgroup=f"{h}h",
                    showlegend=False,
                ),
                row=row,
                col=col,
            )
            above, below = zip(*(error_bar(data[name][h]) for name in active))
            fig.add_trace(
                go.Scatter(
                    x=[data[name][h]["mean"] for name in active],
                    y=[models.index(name) + offset for name in active],
                    mode="markers",
                    marker={
                        "size": 9,
                        "color": color,
                        "symbol": "diamond",
                        "line": {"color": "#333333", "width": 1},
                    },
                    error_x={
                        "type": "data",
                        "symmetric": False,
                        "array": above,
                        "arrayminus": below,
                        "color": "#333333",
                        "thickness": 1.5,
                        "width": 3,
                    },
                    customdata=[
                        [
                            name,
                            data[name][h]["low"],
                            data[name][h]["high"],
                            data[name][h]["n_lower"],
                            len(data[name][h]["folds"]),
                        ]
                        for name in active
                    ],
                    hovertemplate=(
                        "%{customdata[0]}<br>"
                        + f"{h}h "
                        + label
                        + " difference: %{x:+.3g}<br>"
                        "95% block bootstrap: [%{customdata[1]:+.3g}, %{customdata[2]:+.3g}]<br>"
                        "lower than baseline in %{customdata[3]}/%{customdata[4]} folds"
                        "<extra></extra>"
                    ),
                    name=f"{h}h",
                    legendgroup=f"{h}h",
                    showlegend=i == 0,
                ),
                row=row,
                col=col,
            )
        fig.add_vline(
            x=0,
            line={"color": "gray", "dash": "dash"},
            row=row,
            col=col,
        )
        fig.update_yaxes(
            tickvals=list(range(len(models))),
            ticktext=models,
            autorange="reversed",
            row=row,
            col=col,
        )
        fig.update_xaxes(title_text=f"{label} difference", row=row, col=col)
    fig.update_layout(
        height=600 * n_rows,
        title="Paired difference vs baseline (mean, 95% block bootstrap interval, per-fold dots)",
        margin={"t": 55, "b": 40, "l": 100, "r": 25},
    )
    return fig


def coverage_width_figure(fold_scores):
    horizons = horizons_of(next(iter(frames.values())))
    data = {}
    all_coverage = []
    for h in horizons:
        points = []
        for name in frames:
            coverage = fold_scores[name].get(f"coverage_90__{h}h")
            width = fold_scores[name].get(f"width_90__{h}h")
            if coverage is None or width is None:
                continue
            x = float(np.mean(coverage))
            y = float(np.mean(width))
            points.append((name, x, y))
            all_coverage.append(x)
        data[h] = points

    fig = make_subplots(
        rows=len(horizons),
        cols=1,
        subplot_titles=[f"{h}h horizon" for h in horizons],
        vertical_spacing=0.09,
    )
    for row, h in enumerate(horizons, start=1):
        points = data[h]
        fig.add_trace(
            go.Scatter(
                x=[point[1] for point in points],
                y=[point[2] for point in points],
                mode="markers+text",
                text=[point[0] for point in points],
                textposition="top center",
                textfont={"size": 11},
                cliponaxis=False,
                marker={
                    "size": 10,
                    "color": [MODEL_COLORS[point[0]] for point in points],
                },
                customdata=[[point[0], h] for point in points],
                hovertemplate=(
                    "%{customdata[0]} (%{customdata[1]}h)"
                    "<br>coverage: %{x:.3f}"
                    "<br>width: %{y:,.0f} MW<extra></extra>"
                ),
                showlegend=False,
            ),
            row=row,
            col=1,
        )
        fig.add_vline(
            x=0.9,
            line={"color": "gray", "dash": "dash"},
            annotation_text="90%",
            annotation_position="top",
            row=row,
            col=1,
        )
    fig.update_xaxes(
        title_text="90% interval coverage",
        range=[min(all_coverage) - 0.02 if all_coverage else 0.7, 1.0],
    )
    fig.update_yaxes(title_text="90% interval width (MW)")
    fig.update_layout(
        height=1200,
        title="Coverage vs interval width (fold mean per horizon)",
        font={"size": 13},
        margin={"t": 60, "b": 65, "l": 80, "r": 40},
    )
    return fig


PARETO_HORIZONS = [("average", "avg")] + [
    (h, f"{h}h") for h in horizons_of(next(iter(frames.values())))
]


def pareto_value(record, metric, key):
    return record[metric] if key == "average" else record[f"{metric}_h"][key]


def pareto_rows(record, metric, key):
    return (
        record[f"{metric}_rows"]
        if key == "average"
        else record[f"{metric}_rows_h"][key]
    )


pareto_records = []
for path in paths:
    name = path.stem.removesuffix("_cv_predictions")
    df = frames[name]
    mape_values = 100 * fold_scores[name]["mape__average"]
    pinball_values = fold_pinball[name]
    fit_time, score_time, total_time = time_breakdown(path)
    splits = sorted(df["split"].unique().to_list())
    mape_h = {
        h: float(np.mean(100 * fold_scores[name][f"mape__{h}h"]))
        for h in horizons_of(df)
    }
    pinball_h = {}
    for h in horizons_of(df):
        values = [
            average_pinball_loss(df.filter(pl.col("split") == split), horizon=h)
            for split in splits
        ]
        pinball_h[h] = (
            None if any(v is None for v in values) else float(np.mean(values))
        )
    records = {
        "name": name,
        "fit_time": fit_time,
        "score_time": score_time,
        "time": total_time,
        "mape": float(np.mean(mape_values)),
        "mape_std": float(np.std(mape_values, ddof=1)),
        "pinball": (None if pinball_values is None else float(np.mean(pinball_values))),
        "pinball_std": (
            None if pinball_values is None else float(np.std(pinball_values, ddof=1))
        ),
        "mape_values": mape_values,
        "pinball_values": pinball_values,
        "mape_rows": average_row_loss(df, "mape"),
        "pinball_rows": average_row_loss(df, "pinball"),
        "mape_h": mape_h,
        "pinball_h": pinball_h,
        "mape_rows_h": {h: row_loss(df, "mape", h) for h in horizons_of(df)},
        "pinball_rows_h": {h: pinball_row_loss(df, h) for h in horizons_of(df)},
    }
    pareto_records.append(records)

missing_times = [r["name"] for r in pareto_records if r["time"] is None]
if missing_times:
    print("warning: no fit+predict time for", ", ".join(missing_times))


def pareto_frontier(records, value_key, x_field="time"):
    """Points not dominated on (lower x_field, lower value)."""
    frontier, best = [], float("inf")
    for record in sorted(records, key=lambda r: (r[x_field], r[value_key])):
        if record[value_key] < best:
            frontier.append(record)
            best = record[value_key]
    return frontier


def alternating_text_positions(data, x_field, value_key):
    """Alternate labels above/below points, ordered by cost then value."""
    positions = ["top center"] * len(data)
    order = sorted(
        range(len(data)), key=lambda i: (data[i][x_field], data[i][value_key])
    )
    for rank, i in enumerate(order):
        positions[i] = "top center" if rank % 2 == 0 else "bottom center"
    return positions


PARETO_HORIZON_LABELS = [label for _, label in PARETO_HORIZONS]


def _pareto_data(records, metric, key, x_field):
    """Resolved ``(name, cost, value)`` records for one metric/horizon."""
    data = []
    for r in records:
        value = pareto_value(r, metric, key)
        if r[x_field] is None or value is None:
            continue
        data.append({"name": r["name"], x_field: r[x_field], "value": value})
    return data


def pareto_grid_figure(records, x_field, x_title, metrics):
    """Absolute accuracy vs time, one column per metric, one row per horizon.

    ``metrics`` is a list of ``(metric, short_name, hover_format)``.
    """
    fig = make_subplots(
        rows=len(PARETO_HORIZONS),
        cols=len(metrics),
        subplot_titles=[
            f"{short} {label}"
            for label in PARETO_HORIZON_LABELS
            for _, short, _ in metrics
        ],
        vertical_spacing=0.05,
        horizontal_spacing=0.10,
    )
    for row, (key, _) in enumerate(PARETO_HORIZONS, 1):
        for col, (metric, _, hover_format) in enumerate(metrics, 1):
            data = _pareto_data(records, metric, key, x_field)
            fig.add_trace(
                go.Scatter(
                    x=[r[x_field] for r in data],
                    y=[r["value"] for r in data],
                    mode="markers+text",
                    text=[short_label(r["name"]) for r in data],
                    textposition=alternating_text_positions(data, x_field, "value"),
                    textfont={"size": 9},
                    cliponaxis=False,
                    marker={"size": 7, "color": "#1f77b4"},
                    customdata=[[r["name"]] for r in data],
                    hovertemplate=(
                        "%{customdata[0]}<br>cost: %{x:,.0f} s<br>"
                        + hover_format
                        + "<extra></extra>"
                    ),
                    showlegend=False,
                ),
                row=row,
                col=col,
            )
            frontier = pareto_frontier(data, "value", x_field)
            if len(frontier) > 1:
                fig.add_trace(
                    go.Scatter(
                        x=[r[x_field] for r in frontier],
                        y=[r["value"] for r in frontier],
                        mode="lines+markers",
                        line={"color": "#d62728", "dash": "dash"},
                        marker={"size": 5, "color": "#d62728"},
                        hoverinfo="skip",
                        showlegend=False,
                    ),
                    row=row,
                    col=col,
                )
    fig.update_xaxes(type="log")
    fig.update_xaxes(title_text=x_title, row=len(PARETO_HORIZONS))
    fig.update_layout(
        height=FIGURE_HEIGHT * len(PARETO_HORIZONS) + 60,
        margin={"t": 50, "b": 60, "l": 60, "r": 40},
    )
    return fig


def pareto_difference_grid_figure(records, x_field, x_title, metrics):
    """Paired differences vs time, one column per metric, one row per horizon.

    ``metrics`` is a list of ``(metric, short_name, metric_label, baseline)``.
    """
    fig = make_subplots(
        rows=len(PARETO_HORIZONS),
        cols=len(metrics),
        subplot_titles=[
            f"Δ {short} {label}"
            for label in PARETO_HORIZON_LABELS
            for _, short, _, _ in metrics
        ],
        vertical_spacing=0.05,
        horizontal_spacing=0.10,
    )
    has_data = False
    for row, (key, _) in enumerate(PARETO_HORIZONS, 1):
        for col, (metric, _, metric_label, baseline) in enumerate(metrics, 1):
            baseline_record = next((r for r in records if r["name"] == baseline), None)
            if baseline_record is None:
                continue
            baseline_rows = pareto_rows(baseline_record, metric, key)
            if baseline_rows is None:
                continue
            data = []
            for r in records:
                rows = pareto_rows(r, metric, key)
                if r[x_field] is None or rows is None:
                    continue
                data.append(
                    {
                        "name": r["name"],
                        x_field: r[x_field],
                        "baseline": r["name"] == baseline,
                        **paired_difference(rows, baseline_rows, DAY, FOLD),
                    }
                )
            if not data:
                continue
            has_data = True
            # one dot per fold, jittered horizontally (the time axis is logarithmic)
            fig.add_trace(
                go.Scatter(
                    x=[
                        r[x_field] * (1 + 0.015 * (f - 3.5))
                        for r in data
                        for f in range(len(r["folds"]))
                    ],
                    y=[v for r in data for v in r["folds"]],
                    mode="markers",
                    marker={"size": 3, "color": "#1f77b4", "opacity": 0.4},
                    text=[
                        f"{r['name']}, fold {f}"
                        for r in data
                        for f in range(len(r["folds"]))
                    ],
                    hovertemplate="%{text}: %{y:+.3g}<extra></extra>",
                    showlegend=False,
                ),
                row=row,
                col=col,
            )
            above, below = zip(*(error_bar(r) for r in data))
            fig.add_trace(
                go.Scatter(
                    x=[r[x_field] for r in data],
                    y=[r["mean"] for r in data],
                    mode="markers+text",
                    text=[
                        f"{short_label(r['name'])} (base)"
                        if r["baseline"]
                        else short_label(r["name"])
                        for r in data
                    ],
                    textposition=alternating_text_positions(data, x_field, "mean"),
                    textfont={"size": 9},
                    cliponaxis=False,
                    marker={
                        "size": [9 if r["baseline"] else 7 for r in data],
                        "color": [
                            "#777777" if r["baseline"] else "#1f77b4" for r in data
                        ],
                        "symbol": [
                            "diamond" if r["baseline"] else "circle" for r in data
                        ],
                        "line": {"color": "#333333", "width": 1},
                    },
                    customdata=[
                        [r["name"], r["low"], r["high"], r["n_lower"], len(r["folds"])]
                        for r in data
                    ],
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": above,
                        "arrayminus": below,
                        "color": "#333333",
                        "thickness": 1,
                        "width": 3,
                    },
                    hovertemplate=(
                        "%{customdata[0]}<br>cost: %{x:,.0f} s<br>"
                        + metric_label
                        + " difference: %{y:+.3g}<br>"
                        "95% block bootstrap: [%{customdata[1]:+.3g}, %{customdata[2]:+.3g}]<br>"
                        "lower than baseline in %{customdata[3]}/%{customdata[4]} folds"
                        "<extra></extra>"
                    ),
                    showlegend=False,
                ),
                row=row,
                col=col,
            )
            frontier = pareto_frontier(data, "mean", x_field)
            if len(frontier) > 1:
                fig.add_trace(
                    go.Scatter(
                        x=[r[x_field] for r in frontier],
                        y=[r["mean"] for r in frontier],
                        mode="lines+markers",
                        line={"color": "#d62728", "dash": "dash"},
                        marker={"size": 5, "color": "#d62728"},
                        hoverinfo="skip",
                        showlegend=False,
                    ),
                    row=row,
                    col=col,
                )
    if not has_data:
        return None
    fig.update_xaxes(type="log")
    fig.update_xaxes(title_text=x_title, row=len(PARETO_HORIZONS))
    fig.update_layout(
        height=FIGURE_HEIGHT * len(PARETO_HORIZONS) + 60,
        margin={"t": 50, "b": 60, "l": 60, "r": 40},
    )
    return fig


def write_pareto_page(path, records):
    mape_baseline = baseline_name("mae__{h}h")
    pinball_baseline = baseline_name("d2_pinball_score__{h}h__q_0.5")

    absolute_metrics = [
        ("mape", "MAPE", "MAPE: %{y:.3f}%"),
        ("pinball", "pinball", "pinball loss: %{y:.2f} MW"),
    ]
    difference_metrics = [
        ("mape", "MAPE", "MAPE (%)", mape_baseline),
        ("pinball", "pinball", "pinball loss (MW)", pinball_baseline),
    ]
    fit_x_title = "Fit + predict time (s, log scale)<br>(sum over all folds)"
    predict_x_title = "Predict time only (s, log scale)<br>(sum over all folds)"

    sections = [
        (
            "Paired differences vs baseline (fit + predict time)",
            f"MAPE is relative to <code>{escape(short_label(mape_baseline))}</code>; "
            f"pinball loss is relative to <code>{escape(short_label(pinball_baseline))}</code>. "
            f"The baseline is shown at zero difference. {INTERVAL_NOTE} Dashed red "
            "lines mark the Pareto frontiers. One column per metric (MAPE | pinball), "
            "one row per horizon (avg | 1h | 12h | 24h).",
            pareto_difference_grid_figure(
                records, "time", fit_x_title, difference_metrics
            ),
        ),
        (
            "Paired differences vs baseline (predict time only)",
            "Same paired differences, with the horizontal axis showing predict/score "
            "time only. Models whose scores CSV has no timing split are omitted. "
            f"{INTERVAL_NOTE} Dashed red lines mark the Pareto frontiers.",
            pareto_difference_grid_figure(
                records, "score_time", predict_x_title, difference_metrics
            ),
        ),
        (
            "Absolute accuracy vs fit + predict time",
            "Means across the 8 CV folds, shown without error bars. One column per "
            "metric (MAPE | pinball), one row per horizon (avg | 1h | 12h | 24h). "
            "Dashed red lines mark the Pareto frontiers.",
            pareto_grid_figure(records, "time", fit_x_title, absolute_metrics),
        ),
        (
            "Absolute accuracy vs predict time only",
            "Same metrics, using predict/score time only. Models whose scores CSV "
            "has no timing split are omitted. Dashed red lines mark the Pareto frontiers.",
            pareto_grid_figure(
                records, "score_time", predict_x_title, absolute_metrics
            ),
        ),
    ]

    figure_parts = []
    first = True
    for heading, note, fig in sections:
        if fig is None:
            continue
        html = fig.to_html(
            full_html=False,
            include_plotlyjs=first,
            config={"responsive": True, "displaylogo": False},
        )
        first = False
        figure_parts.append(
            f'<h2>{heading}</h2>\n<p class="note">{note}</p>\n'
            f'<div class="chart">{html}</div>'
        )
    figures_html = "\n".join(figure_parts)

    def fmt_time(value):
        return "-" if value is None else f"{value:,.0f}"

    table_rows = "".join(
        "<tr>"
        f"<td>{escape(short_label(r['name']))}</td>"
        f"<td>{fmt_time(r['fit_time'])}</td>"
        f"<td>{fmt_time(r['score_time'])}</td>"
        f"<td>{fmt_time(r['time'])}</td>"
        f"<td>{r['mape']:.3f}</td>"
        f"<td>{r['pinball']:.2f}</td>"
        "</tr>"
        if r["pinball"] is not None
        else (
            "<tr>"
            f"<td>{escape(short_label(r['name']))}</td>"
            f"<td>{fmt_time(r['fit_time'])}</td>"
            f"<td>{fmt_time(r['score_time'])}</td>"
            f"<td>{fmt_time(r['time'])}</td>"
            f"<td>{r['mape']:.3f}</td>"
            "<td>-</td>"
            "</tr>"
        )
        for r in sorted(
            (r for r in records if r["time"] is not None),
            key=lambda r: r["time"],
        )
    )
    page = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Pareto plots: accuracy vs total and predict time</title>
<style>
body {{ font-family: sans-serif; margin: 2em auto; padding: 0 1em; width: 96%; }}
table {{ border-collapse: collapse; margin-bottom: 1.5em; }}
th, td {{ border-bottom: 1px solid #ddd; padding: 0.4em 0.8em; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
.chart {{ width: 100%; margin-bottom: 1.2em; }}
.note {{ color: #555; font-size: 0.9em; }}
</style>
</head>
<body>
<h1>Pareto plots: accuracy vs total and predict time</h1>
<p class="note">Times are summed over the 8 CV folds. The first set of plots uses
fit + predict (total run cost); the second uses predict/score only (the
deployment/inference view). They come from per-fold timings in the scores CSV
when available, otherwise from the run log. Hardware and parallel load differ
across runs (CPU vs GPU), so times are indicative rather than a controlled
benchmark. The horizontal axis is log-scaled. MAPE uses the median prediction.
Pinball loss is averaged over the 5% and 95% quantiles (the tails; the 50% level is
captured by MAPE); models without
quantiles are omitted from the pinball columns. Each section is a grid with one
column per metric (MAPE | pinball loss) and one row per horizon
(avg | 1h | 12h | 24h). Lower is better on both axes. Table values are means
across the 8 folds.</p>
<table>
<thead><tr><th>model</th><th>fit (s)</th><th>predict (s)</th><th>total (s)</th><th>MAPE (%)</th><th>pinball loss (MW)</th></tr></thead>
<tbody>{table_rows}</tbody>
</table>
{figures_html}
</body>
</html>
"""
    path.write_text(page, "utf-8")


def keep_metric(metric):
    """Only show the pinball scores at the 5/50/95% levels and the 90% interval."""
    if "__q_" in metric:
        return float(metric.rsplit("__q_", 1)[1]) in PINBALL_LEVELS
    if metric.startswith(("coverage_", "width_")):
        return metric.startswith(("coverage_90__", "width_90__"))
    return True


metric_order = [m for m in table["metric"].to_list() if keep_metric(m)]

table_rows = "\n".join(
    "<tr><td>{}</td>{}</tr>".format(
        metric,
        "".join(
            (
                f'<td data-col="{i}">{results[name].get(metric):.4g}</td>'
                if results[name].get(metric) is not None
                else f'<td data-col="{i}">-</td>'
            )
            for i, name in enumerate(frames)
        ),
    )
    for metric in metric_order
)
table_controls = (
    '<div class="controls" id="table-controls">'
    + "".join(
        f'<label><input type="checkbox" data-col="{i}" checked> {escape(name)}</label>'
        for i, name in enumerate(frames)
    )
    + "</div>"
)
table_html = f"""
<table border="1" cellpadding="4" cellspacing="0">
<thead><tr><th>metric</th>{"".join(f'<th data-col="{i}">{escape(n)}</th>' for i, n in enumerate(frames))}</tr></thead>
<tbody>
{table_rows}
</tbody>
</table>
"""


def add_model_traces(
    fig, df, name, h, *, row=None, col=None, showlegend=True, color=None
):
    """Add true load plus the model prediction (median line and shaded interval
    between the outermost quantiles, if any) to ``fig``."""
    target_time = (df["prediction_time"] + datetime.timedelta(hours=h)).to_list()
    hover = "%{x|%Y-%m-%d} (%{x|%A}): %{y}<extra></extra>"

    def add(trace):
        if row is None:
            fig.add_trace(trace)
        else:
            fig.add_trace(trace, row=row, col=col)

    add(
        go.Scatter(
            x=target_time,
            y=df[f"{h}h"],
            mode="lines",
            line={"dash": "dash", "color": "gray"},
            name="true_load_mw",
            hovertemplate=hover,
            showlegend=showlegend,
        )
    )
    levels = quantile_levels_of(df, h)
    if levels:
        low, high = min(levels), max(levels)
        median = min(levels, key=lambda q: abs(q - 0.5))
        if high > low:
            add(
                go.Scatter(
                    x=target_time,
                    y=df[f"pred_{h}h__q_{high}"],
                    mode="lines",
                    line={"width": 0},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            add(
                go.Scatter(
                    x=target_time,
                    y=df[f"pred_{h}h__q_{low}"],
                    mode="lines",
                    line={"width": 0},
                    fill="tonexty",
                    fillcolor="rgba(0, 100, 250, 0.2)",
                    name=f"{round(low * 100)}% - {round(high * 100)}% interval",
                    hoverinfo="skip",
                    showlegend=showlegend,
                )
            )
        add(
            go.Scatter(
                x=target_time,
                y=df[f"pred_{h}h__q_{median}"],
                mode="lines",
                line={"color": color or PRED_COLOR},
                name="pred_load_mw (median)",
                hovertemplate=hover,
                showlegend=showlegend,
            )
        )
    else:
        add(
            go.Scatter(
                x=target_time,
                y=df[f"pred_{h}h"],
                mode="lines",
                line={"color": color or PRED_COLOR},
                name="pred_load_mw",
                hovertemplate=hover,
                showlegend=showlegend,
            )
        )


def make_figure(df, name, h):
    """True vs predicted for one model/horizon."""
    fig = go.Figure()
    add_model_traces(fig, df, name, h)
    fig.update_layout(height=600, title=f"{name} -- {h}h horizon: true vs predicted")
    return fig


def write_combined_page(path, h):
    """One page per horizon with each model in its own stacked chart.

    The charts share the same initial x/y ranges and their zoom/pan is kept in
    sync with a small relayout listener. Checkboxes hide individual models.
    """
    visible = [
        (name, df)
        for name, df in frames.items()
        if f"{h}h" in df.columns
        and any(column.startswith(f"pred_{h}h") for column in df.columns)
    ]
    names = [name for name, _ in visible]
    xs, ys = [], []
    for _, df in visible:
        target_time = df["prediction_time"] + datetime.timedelta(hours=h)
        xs.extend([target_time.min(), target_time.max()])
        columns = [f"{h}h"] + [c for c in df.columns if c.startswith(f"pred_{h}h")]
        for c in columns:
            ys.extend([df[c].min(), df[c].max()])
    x0, x1 = min(xs).isoformat(), max(xs).isoformat()
    y0, y1 = float(min(ys)), float(max(ys))
    pad = 0.02 * (y1 - y0)
    y0, y1 = y0 - pad, y1 + pad

    parts = []
    for i, (name, df) in enumerate(visible):
        fig = make_figure(df, name, h)
        fig.update_layout(
            height=330,
            margin=dict(t=45, b=30, l=60, r=20),
            showlegend=False,
            title_font_size=14,
        )
        fig.update_xaxes(range=[x0, x1])
        fig.update_yaxes(range=[y0, y1])
        fig_html = fig.to_html(
            full_html=False,
            include_plotlyjs=i == 0,
            div_id=f"plot-{i}",
            config={"responsive": True, "displaylogo": False},
        )
        parts.append(
            f'<div class="model" data-model="{i}">'
            f'<div class="model-label">{escape(name)}</div>{fig_html}</div>'
        )

    boxes = "".join(
        f'<label><input type="checkbox" data-model="{i}" checked> {escape(name)}</label>'
        for i, name in enumerate(names)
    )
    js = """
<script>
const plots = Array.from({length: %d}, (_, i) => document.getElementById('plot-' + i));
let syncing = false;
function syncFrom(src, ev) {
  if (syncing) return;
  const upd = {};
  let has = false;
  for (const ax of ['xaxis', 'yaxis']) {
    const r0 = ev[ax + '.range[0]'];
    const r1 = ev[ax + '.range[1]'];
    if (r0 !== undefined && r1 !== undefined) {
      upd[ax + '.range'] = [r0, r1];
      has = true;
    } else if (ev[ax + '.autorange']) {
      upd[ax + '.autorange'] = true;
      has = true;
    }
  }
  if (!has) return;
  syncing = true;
  Promise.all(
    plots.filter(p => p && p !== src).map(p => Plotly.relayout(p, upd))
  ).finally(() => { syncing = false; });
}
plots.forEach(p => { if (p) p.on('plotly_relayout', ev => syncFrom(p, ev)); });
document.querySelectorAll('.controls input').forEach(cb => {
  cb.addEventListener('change', () => {
    const el = document.querySelector('.model[data-model="' + cb.dataset.model + '"]');
    el.style.display = cb.checked ? '' : 'none';
  });
});
</script>
""" % len(names)
    page = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>All models -- {h}h horizon</title>
<style>
body {{ font-family: sans-serif; margin: 1em 2em; }}
.controls {{ margin-bottom: 0.8em; }}
.controls label {{ margin-right: 1em; white-space: nowrap; }}
.model-label {{ font-weight: bold; margin-top: 0.6em; }}
.legend {{ margin-bottom: 0.8em; font-size: 0.9em; }}
.legend .swatch {{ display: inline-block; width: 1.5em; height: 0.9em; margin: 0 0.3em 0 1.2em; vertical-align: middle; }}
.legend .swatch.true {{ border-top: 2px dashed #888; height: 0; }}
.legend .swatch.pred {{ border-top: 2px solid #1f77b4; height: 0; }}
.legend .swatch.band {{ background: rgba(0, 100, 250, 0.2); }}
</style>
</head>
<body>
<h1>All models -- {h}h horizon: true vs predicted</h1>
<p>Zoom or pan any chart to apply the same range to all charts. Uncheck a
model to hide it.</p>
<div class="controls">{boxes}</div>
<div class="legend">
<span class="swatch true"></span>true load
<span class="swatch pred"></span>predicted median
<span class="swatch band"></span>5&ndash;95% interval
</div>
{"".join(parts)}
{js}
</body>
</html>
"""
    path.write_text(page, "utf-8")


if args.pareto_only is not None:
    args.pareto_only.parent.mkdir(parents=True, exist_ok=True)
    write_pareto_page(args.pareto_only, pareto_records)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", ""
    provenance = f"""# Summary Pareto page

Generated by `scripts/model_comparison/build_cv_report.py` in
`--pareto_only` mode.

- command: `python {" ".join(sys.argv)}` (run from the repository root)
- date: {datetime.datetime.now().isoformat(timespec="seconds")}
- git commit: `{commit}` ({"clean" if not dirty else "dirty (see git status)"})
- input directory: `{args.dir.resolve()}`
- weather: safe-lead forecast (this directory), oracle not used
- models: {", ".join(sorted(r["name"] for r in pareto_records))}
- summary labels: {args.summary_labels}
- figure height: {args.figure_height}px; page width: {args.page_width}px
- metrics: MAPE and pinball (mean over q0.05/q0.95 and horizons) vs
  fit+predict and predict-only time; paired differences vs the HGB baseline
- no model was re-run; derived from `*_cv_predictions.parquet`
"""
    (args.pareto_only.parent / "pareto.md").write_text(provenance, "utf-8")
    raise SystemExit(0)

plots_dir = args.dir / "plots"
plots_dir.mkdir(exist_ok=True)

combined_links = []
for h in horizons_of(next(iter(frames.values()))):
    out_name = f"all_models_{h}h.html"
    write_combined_page(plots_dir / out_name, h)
    combined_links.append(f'<li><a href="plots/{out_name}">{h}h horizon</a></li>')
combined_section = (
    "<h2>All models per horizon</h2>\n<ul>\n" + "\n".join(combined_links) + "\n</ul>"
)

calibration_link = (
    '<p><a href="calibration.html">Reliability / calibration diagrams</a></p>'
    if (args.dir / "calibration.html").exists()
    else ""
)

pareto_path = args.dir / "pareto.html"
write_pareto_page(pareto_path, pareto_records)
pareto_link = (
    '<p><a href="pareto.html">Pareto plots: average MAPE and pinball loss vs '
    "total and predict time</a></p>"
)

table_js = """<script>
document.querySelectorAll('#table-controls input').forEach(cb => {
  cb.addEventListener('change', () => {
    const i = cb.dataset.col;
    document.querySelectorAll('th[data-col="' + i + '"], td[data-col="' + i + '"]').forEach(el => {
      el.style.display = cb.checked ? '' : 'none';
    });
  });
});
</script>"""

differences_html = differences_figure().to_html(
    full_html=False,
    include_plotlyjs="cdn",
    config={"responsive": True, "displaylogo": False},
)
bars_html = bars_figure(fold_scores).to_html(
    full_html=False,
    include_plotlyjs=False,
    config={"responsive": True, "displaylogo": False},
)
coverage_width_html = coverage_width_figure(fold_scores).to_html(
    full_html=False,
    include_plotlyjs=False,
    config={"responsive": True, "displaylogo": False},
)
point_baseline = baseline_name("mae__{h}h")
distribution_baseline = baseline_name("d2_pinball_score__{h}h__q_0.5")
baseline_note = (
    f"MAE/MAPE are relative to <code>{escape(str(point_baseline))}</code>; "
    "pinball/width are relative to "
    f"<code>{escape(str(distribution_baseline))}</code>."
)
operator_note = (
    "<p><code>operator_day_ahead</code> is the ENTSO-E day-ahead load forecast "
    "for France (issued by RTE), shown for the 24h horizon only: its forecast "
    "for target time <code>t</code> is compared with the actual load at "
    "<code>t</code>. It has no quantiles or fit time, so it is absent from the "
    "pinball, coverage/width and Pareto figures.</p>"
    if args.operator
    else ""
)
note = f"<p>{escape(args.note)}</p>" if args.note else ""

page = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Walk-forward CV model comparison</title>
<style>
body {{ font-family: sans-serif; margin: 2em; }}
table {{ border-collapse: collapse; margin-bottom: 2em; }}
th, td {{ padding: 4px 10px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
tbody tr:hover {{ background-color: #eef3ff; }}
.controls {{ margin-bottom: 0.8em; }}
.controls label {{ margin-right: 1em; white-space: nowrap; }}
</style>
</head>
<body>
<h1>Walk-forward CV comparison</h1>
<p>MAE / MAPE use the median (point) prediction; pinball-d2 uses the 5%, 50% and
95% quantiles and coverage / width the 5%-95% interval, for every model whatever
other quantile levels it predicts ("-" = model has no quantiles).
All rows across the 8 CV folds are pooled.</p>
{operator_note}
{note}
{table_controls}
{table_html}
<h1>Plots</h1>
<p>True vs predicted load per horizon (separate pages, linked below to keep this
page small). For quantile models the plot shows the median as a line and the
5%-95% interval as a shaded band. Each page stacks all models with tied axes:
zooming one chart zooms the others, and models can be hidden.</p>
{combined_section}
{calibration_link}
{pareto_link}
<h1>Paired differences vs baseline</h1>
<p class="note">Each row is a model, with one lane per horizon. {baseline_note}
{INTERVAL_NOTE} The dashed zero line means no difference; lower is better for
every panel (losses and width). A model whose interval excludes zero and whose
dots are all on one side is consistently different from the baseline; dots on
both sides of zero mean the sign depends on the period.</p>
<details>
<summary>How the uncertainty intervals are computed</summary>
<ol>
<li><b>Per-row difference.</b> For every CV test row, compute the row-level loss
for the model and its baseline (MAPE difference in percentage points; pinball or
interval width in MW), then <code>diff = model &minus; baseline</code>.</li>
<li><b>Pooled estimate.</b> The large marker is <code>mean(diff)</code> over all
test rows.</li>
<li><b>95% interval (moving-block bootstrap).</b> Collapse <code>diff</code> to
daily means, then resample 2000 times by drawing contiguous 14-day blocks of
daily means and take the mean of each resample. The 2.5th and 97.5th percentiles
of those 2000 means form the interval, shifted to be centred on the pooled row
mean. The 14-day blocks preserve autocorrelation in the load errors (they are
correlated over consecutive hours and days), so the interval is not artificially
narrow the way an IID resample of rows would be.</li>
<li><b>Per-fold dots.</b> The small dots are the mean difference within each of
the 8 CV folds.</li>
</ol>
<p>The interval is conditional on the fitted models (it ignores training
randomness) and only covers the test range. The folds are not independent
(nested training sets, adjacent test blocks), so no t-interval across folds is
shown.</p>
</details>
{differences_html}
<h1>Coverage vs interval width</h1>
<p class="note">Each point is one model/horizon, using the mean coverage and
mean interval width across the 8 folds. The vertical dashed line is the nominal
90% coverage. Points close to the line are well calibrated; lower is sharper.</p>
{coverage_width_html}
<h1>Absolute metrics by horizon</h1>
<p class="note">Horizontal bars show the mean across the 8 CV folds, grouped by
horizon (1h, 12h, 24h), without error bars. The table above pools all rows
across folds, so its values can differ slightly, especially for the nonlinear
pinball-d2 metrics.</p>
{bars_html}
{table_js}
</body>
</html>
"""

out = args.dir / "report.html"
out.write_text(page, "utf-8")
print("wrote", out)
print("wrote", pareto_path)
