import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import gradio as gr
from gradio.themes.base import Base
from gradio.themes.utils import colors, fonts

from inference import (
    BASE_MODELS,
    REFINEMENT_STAGES,
    SEQ_OPTIONS,
    TARGET_META,
    load_custom_dataset,
    predict_grid_step,
)

PLOT_FONT = dict(family="Open Sans, Segoe UI, Arial, sans-serif", size=14, color="#111827")

MONTH_MAP = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

REF_DISPLAY_TO_KEY = {
    stage.replace(" Hybrid", ""): stage for stage in REFINEMENT_STAGES
}
REF_DISPLAY_CHOICES = list(REF_DISPLAY_TO_KEY.keys())


def build_grid_cells(df: pd.DataFrame) -> tuple[dict[str, tuple[int, float, float]], str]:
    """Builds an exact coordinate lookup for all ERA5 grid cells (ordered North-to-South, West-to-East)."""
    unique_grid = df[["latitude", "longitude"]].drop_duplicates().reset_index(drop=True)
    unique_grid["grid_idx"] = unique_grid.index
    sorted_grid = unique_grid.sort_values(by=["latitude", "longitude"], ascending=[False, True])

    grid_cells = {
        f"{row.latitude:.2f}°N, {row.longitude:.2f}°E": (
            int(str(row.grid_idx)),
            float(str(row.latitude)),
            float(str(row.longitude)),
        )
        for row in sorted_grid.itertuples(index=False)
    }
    default_cell = "13.00°N, 74.75°E" if "13.00°N, 74.75°E" in grid_cells else next(iter(grid_cells))
    return grid_cells, default_cell


def apply_dataset_slice(csv_file, start_year: float | None, end_year: float | None):
    """Loads a user-uploaded ERA5 CSV, optionally filtered to [start_year, end_year], and populates Tabs 1 & 2."""
    if csv_file is None:
        raise gr.Error("Please upload an ERA5 CSV file first.")

    s_yr = int(start_year) if start_year and int(start_year) > 0 else None
    e_yr = int(end_year) if end_year and int(end_year) > 0 else None
    if s_yr is not None and e_yr is not None and s_yr > e_yr:
        raise gr.Error("Start Year must be less than or equal to End Year.")

    try:
        df, years, ts_list, g_shape = load_custom_dataset(csv_file.name, s_yr, e_yr)
    except Exception as exc:
        raise gr.Error(str(exc))

    grid_cells, default_cell = build_grid_cells(df)
    valid_ts = ts_list[8:] if len(ts_list) > 8 else ts_list
    default_t = valid_ts[len(valid_ts) // 2]

    bundle = {
        "df": df,
        "years": years,
        "timestamps": ts_list,
        "grid_shape": g_shape,
        "grid_cells": grid_cells,
    }
    status = (
        f"**Active Dataset:** {len(df):,} rows | Years: {years[0]}–{years[-1]} | "
        f"Grid: {g_shape[0]}×{g_shape[1]} | Timestamps: {len(ts_list):,}"
    )

    return (
        bundle,
        status,
        gr.Dropdown(choices=valid_ts, value=default_t),
        gr.Dropdown(choices=list(grid_cells.keys()), value=default_cell),
        gr.Dropdown(choices=years, value=years[-1]),
    )


def compute_acc(y_true: np.ndarray, y_pred: np.ndarray, clim_mean: float) -> float:
    """Computes Anomaly Correlation Coefficient (ACC) relative to seasonal grid-cell climatology."""
    anom_obs = y_true - clim_mean
    anom_pred = y_pred - clim_mean
    anom_obs_c = anom_obs - np.mean(anom_obs)
    anom_pred_c = anom_pred - np.mean(anom_pred)
    denom = float(np.sqrt(np.sum(anom_obs_c**2) * np.sum(anom_pred_c**2)))
    if denom < 1e-12:
        return float("nan")
    return float(np.sum(anom_obs_c * anom_pred_c) / denom)


def compute_gaussian_crps(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray | None) -> float:
    """
    Computes mean Continuous Ranked Probability Score (CRPS).
    Uses closed-form Gaussian CRPS for probabilistic U-Net outputs; reduces to MAE for deterministic baselines.
    """
    if sigma is None:
        return float(np.mean(np.abs(y_true - mu)))

    sig = np.maximum(sigma, 1e-6)
    z = (y_true - mu) / sig
    erf_vec = np.frompyfunc(lambda v: math.erf(v / math.sqrt(2.0)), 1, 1)
    phi_cdf = 0.5 * (1.0 + np.asarray(erf_vec(z), dtype=float))
    phi_pdf = np.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi)
    crps = sig * (z * (2.0 * phi_cdf - 1.0) + 2.0 * phi_pdf - 1.0 / math.sqrt(math.pi))
    return float(np.mean(crps))


# --- TAB 1: Spatial Forecast, Error & Uncertainty Map ---
def plot_spatial_forecast(
    active_data: dict | None,
    target_label: str,
    base_model: str,
    refinement: str,
    seq_label: str,
    timestamp_str: str | None,
):
    if active_data is None:
        raise gr.Error("Upload an ERA5 CSV and click 'Load & Filter Dataset' first.")
    if not timestamp_str:
        raise gr.Error("Please select a valid target timestamp.")

    df = active_data["df"]
    grid_shape = active_data["grid_shape"]

    meta = TARGET_META[target_label]
    target_key, unit = meta["key"], meta["unit"]
    cmap = "YlGnBu" if target_key == "tp" else meta["cmap"]
    seq_len = SEQ_OPTIONS[seq_label]

    target_ts = pd.to_datetime(timestamp_str)
    snap = df[df["timestamp"] == target_ts].copy()
    if snap.empty:
        raise gr.Error(f"No data found for timestamp {timestamp_str}.")

    y_true = np.asarray(snap[target_key].to_numpy(), dtype=float)
    ref_key = REF_DISPLAY_TO_KEY.get(refinement, refinement)

    y_pred, y_std = predict_grid_step(
        df, target_ts, target_label, base_model, ref_key, seq_len, grid_shape
    )
    residual = y_pred - y_true

    clim_mean = float(df[df["timestamp"].dt.month == target_ts.month][target_key].mean())
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    acc = compute_acc(y_true, y_pred, clim_mean)
    crps = compute_gaussian_crps(y_true, y_pred, y_std)

    has_uncertainty = y_std is not None
    ci_95 = 1.96 * y_std if has_uncertainty else None
    n_cols = 4 if has_uncertainty else 3
    titles = [
        f"ERA5 Ground Truth ({unit})",
        f"Predicted Mean μ ({unit})",
        f"Error: Pred − True ({unit})",
    ] + ([f"95% CI Half-Width 1.96σ ({unit})"] if has_uncertainty else [])

    fig = make_subplots(
        rows=1,
        cols=n_cols,
        subplot_titles=tuple(titles),
        specs=[[{"type": "scattermap"} for _ in range(n_cols)]],
        horizontal_spacing=0.045,
    )

    vmin = float(min(np.min(y_true), np.min(y_pred)))
    vmax = float(max(np.max(y_true), np.max(y_pred)))
    err_bound = max(float(np.max(np.abs(residual))), 1e-4)

    hover_texts = [
        (
            f"<b>({la:.2f}°N, {lo:.2f}°E)</b><br>"
            f"ERA5 True: {yt:.4f} {unit}<br>"
            f"Pred Mean: {yp:.4f} {unit}<br>"
            f"Error: {err:+.4f} {unit}"
            + (f"<br>95% CI: ±{1.96 * ys:.4f} {unit}" if has_uncertainty and y_std is not None else "")
        )
        for la, lo, yt, yp, err, ys in zip(
            snap["latitude"],
            snap["longitude"],
            y_true,
            y_pred,
            residual,
            y_std if has_uncertainty and y_std is not None else np.zeros_like(y_true),
        )
    ]

    panels = [
        (y_true, cmap, vmin, vmax, "", False, 0.0),
        (y_pred, cmap, vmin, vmax, "μ", True, 0.483 if has_uncertainty else 0.656),
        (residual, "RdBu_r", -err_bound, err_bound, "Δ", True, 0.744 if has_uncertainty else 1.005),
    ]
    if has_uncertainty and ci_95 is not None:
        panels.append((ci_95, "Purples", 0.0, max(float(np.max(ci_95)), 1e-4), "", True, 1.005))

    for col_idx, (vals, cscale, cmin, cmax, bar_title, show_bar, bar_x) in enumerate(panels, start=1):
        fig.add_trace(
            go.Scattermap(
                lat=snap["latitude"],
                lon=snap["longitude"],
                mode="markers",
                marker=dict(
                    size=8 if has_uncertainty else 9,
                    color="rgba(30, 41, 59, 0.40)",
                ),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=col_idx,
        )

        fig.add_trace(
            go.Scattermap(
                lat=snap["latitude"],
                lon=snap["longitude"],
                mode="markers",
                marker=dict(
                    size=6.5 if has_uncertainty else 7.5,
                    opacity=0.95,
                    color=vals,
                    colorscale=cscale,
                    cmin=cmin,
                    cmax=cmax,
                    showscale=show_bar,
                    colorbar=dict(title=bar_title, x=bar_x, len=0.80, thickness=10),
                ),
                text=hover_texts,
                hoverinfo="text",
                showlegend=False,
            ),
            row=1,
            col=col_idx,
        )

    center_lat = float(snap["latitude"].mean())
    center_lon = float(snap["longitude"].mean())
    lat_span = max(float(snap["latitude"].max() - snap["latitude"].min()), 0.5)
    lon_span = max(float(snap["longitude"].max() - snap["longitude"].min()), 0.5)
    auto_zoom = float(np.clip(8.1 - np.log2(max(lat_span, lon_span)), 2.5, 9.0))

    map_cfg = dict(
        style="carto-voyager",
        center=dict(lat=center_lat, lon=center_lon),
        zoom=auto_zoom,
    )
    layout_maps = {f"map{'' if i == 1 else i}": map_cfg for i in range(1, n_cols + 1)}

    if has_uncertainty:
        metrics_str = f"RMSE: {rmse:.4f}, MAE: {mae:.4f}, ACC: {acc:.4f}, CRPS: {crps:.4f}"
    else:
        metrics_str = f"RMSE: {rmse:.4f}, MAE: {mae:.4f}, ACC: {acc:.4f}"

    model_title = (
        f"{base_model} (Baseline, {seq_len}S)"
        if refinement == "Baseline"
        else f"{base_model} + {refinement} Hybrid ({seq_len}S)"
    )
    fig.update_layout(
        dict1=layout_maps,
        font=PLOT_FONT,
        height=665,
        margin=dict(l=10, r=25, t=95, b=10),
        title=dict(
            text=(
                f"{model_title}  |  {target_label} on {timestamp_str} UTC"
                f"<br><span style='font-size: 17px; color: #1e293b;'><b>{metrics_str}</b></span>"
            ),
            x=0.5,
            xanchor="center",
            y=0.96,
        ),
    )
    return fig


def step_timestamp(active_data: dict | None, current_ts: str | None, step: int) -> str | None:
    if active_data is None:
        raise gr.Error("Upload an ERA5 CSV and click 'Load & Filter Dataset' first.")
    ts_list = active_data["timestamps"]
    valid_stamps = ts_list[8:] if len(ts_list) > 8 else ts_list
    if current_ts not in valid_stamps:
        return valid_stamps[0]
    idx = valid_stamps.index(current_ts)
    new_idx = max(0, min(idx + step, len(valid_stamps) - 1))
    return valid_stamps[new_idx]


# --- TAB 2: Multi-Model Location Time-Series Comparison ---
MARKER_SYMBOLS = [
    "square",
    "diamond",
    "triangle-up",
    "cross",
    "x",
    "triangle-down",
    "pentagon",
    "star",
    "hexagon",
    "diamond-tall",
]


def _build_trajectory_figure(
    df: pd.DataFrame,
    eval_df: pd.DataFrame,
    eval_stamps: list[pd.Timestamp],
    clim_mean: float,
    target_label: str,
    target_key: str,
    unit: str,
    grid_idx: int,
    grid_shape: tuple[int, int],
    selected_configs: list[str],
    seq_len: int,
    title: str,
    xaxis_title: str,
    tick_format: str,
    dtick: str,
    table_title: str,
):
    y_true = eval_df[eval_df["timestamp"].isin(eval_stamps)][target_key].to_numpy(dtype=float)

    n_rows_table = len(selected_configs)
    header_h = 36
    cell_h = 30
    raw_table_px = header_h + (n_rows_table * cell_h) + 20
    plot_px = 420
    gap_px = 95
    margin_t = 60
    margin_b = 25

    available_px = plot_px + gap_px + raw_table_px
    total_height = available_px + margin_t + margin_b
    v_spacing = gap_px / available_px
    row2_frac = raw_table_px / (plot_px + raw_table_px)

    fig = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=v_spacing,
        row_heights=[1.0 - row2_frac, row2_frac],
        specs=[[{"type": "xy"}], [{"type": "table"}]],
        subplot_titles=("", table_title),
    )

    fig.add_trace(
        go.Scatter(
            x=eval_stamps,
            y=y_true,
            mode="lines+markers",
            name="ERA5 Ground Truth",
            line=dict(color="#111827", width=2.5),
            marker=dict(symbol="circle", size=6),
        ),
        row=1,
        col=1,
    )

    metrics_rows = []
    for idx, cfg in enumerate(selected_configs):
        if cfg.endswith(" (Baseline)"):
            base_m = cfg.replace(" (Baseline)", "")
            ref_stage = "Baseline"
        else:
            base_m, ref_stage = cfg.split(" + ")

        preds_list, stds_list = [], []
        has_std = False
        for ts in eval_stamps:
            p_grid, s_grid = predict_grid_step(df, ts, target_label, base_m, ref_stage, seq_len, grid_shape)
            preds_list.append(float(p_grid[grid_idx]))
            if s_grid is not None:
                has_std = True
                stds_list.append(float(s_grid[grid_idx]))

        y_pred = np.array(preds_list)
        y_sigma = np.array(stds_list) if has_std else None

        rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
        acc = compute_acc(y_true, y_pred, clim_mean)
        crps = compute_gaussian_crps(y_true, y_pred, y_sigma)

        metrics_rows.append({
            "Configuration": f"{cfg} ({seq_len}S)",
            "RMSE": round(rmse, 4),
            "ACC": "N/A" if math.isnan(acc) else round(acc, 4),
            "CRPS": round(crps, 4),
        })

        fig.add_trace(
            go.Scatter(
                x=eval_stamps,
                y=y_pred,
                mode="lines+markers",
                name=f"{cfg} (RMSE: {rmse:.4f})",
                line=dict(width=2.0, dash="dash" if ref_stage == "Baseline" else "solid"),
                marker=dict(symbol=MARKER_SYMBOLS[idx % len(MARKER_SYMBOLS)], size=7),
            ),
            row=1,
            col=1,
        )

    df_metrics = pd.DataFrame(metrics_rows)
    row_colors = ["#ffffff" if i % 2 == 0 else "#fafcff" for i in range(len(df_metrics))]
    acc_strs = [v if isinstance(v, str) else f"{v:.4f}" for v in df_metrics["ACC"]]

    fig.add_trace(
        go.Table(
            columnwidth=[2.4, 1.0, 1.0, 1.0],
            header=dict(
                values=["<b>Configuration</b>", "<b>RMSE</b>", "<b>ACC</b>", "<b>CRPS</b>"],
                fill_color="#f8fafc",
                line_color="#000000",
                line_width=1.2,
                align="center",
                font=dict(size=16, color="#0f172a"),   # was 14
                height=header_h,
            ),
            cells=dict(
                values=[
                    df_metrics["Configuration"].tolist(),
                    [f"{v:.4f}" for v in df_metrics["RMSE"]],
                    acc_strs,
                    [f"{v:.4f}" for v in df_metrics["CRPS"]],
                ],
                fill_color=[row_colors],
                line_color="#000000",
                line_width=1.2,
                align="center",
                font=dict(size=15.5, color="#0f172a"), # was 13.5
                height=cell_h,
            ),
        ),
        row=2,
        col=1,
    )

    fig.update_xaxes(title_text=xaxis_title, tickformat=tick_format, dtick=dtick, row=1, col=1)
    fig.update_yaxes(title_text=f"{target_label} ({unit})", row=1, col=1)

    annotations = fig.layout.to_plotly_json().get("annotations", [])
    if annotations:
        annotations[-1].update(
            y=annotations[-1]["y"] + 0.015,
            font=dict(size=15, color="#0f172a"),
        )
        fig.update_layout(annotations=annotations)

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        font=PLOT_FONT,
        height=total_height,
        hovermode="x unified",
        template="plotly_white",
        margin=dict(l=55, r=25, t=margin_t, b=margin_b),
    )
    return fig


def plot_location_comparison(
    active_data: dict | None,
    grid_label: str | None,
    target_label: str,
    test_year: int | None,
    month_name: str,
    seq_label: str,
    cfg_en: list[str],
    cfg_nn: list[str],
    cfg_gru: list[str],
    cfg_lstm: list[str],
):
    if active_data is None:
        raise gr.Error("Upload an ERA5 CSV and click 'Load & Filter Dataset' first.")
    if not grid_label or test_year is None:
        raise gr.Error("Please select grid coordinates and a test year.")

    selected_configs = (cfg_en or []) + (cfg_nn or []) + (cfg_gru or []) + (cfg_lstm or [])
    if not selected_configs:
        raise gr.Error("Select at least one model configuration to compare.")

    df = active_data["df"]
    grid_cells = active_data["grid_cells"]
    grid_shape = active_data["grid_shape"]

    meta = TARGET_META[target_label]
    target_key, unit = meta["key"], meta["unit"]
    seq_len = SEQ_OPTIONS[seq_label]
    grid_idx, cell_lat, cell_lon = grid_cells[grid_label]
    target_month = MONTH_MAP[month_name]

    station_all_years = df[(df["latitude"] == cell_lat) & (df["longitude"] == cell_lon)]

    # Monthly trajectory
    station_month_all_years = station_all_years[station_all_years["timestamp"].dt.month == target_month]
    clim_month = float(station_month_all_years[target_key].mean())
    month_df = station_month_all_years[station_month_all_years["year"] == int(test_year)].sort_values("timestamp")
    month_stamps = month_df["timestamp"].tolist()[::4]

    fig_month = _build_trajectory_figure(
        df,
        month_df,
        month_stamps,
        clim_month,
        target_label,
        target_key,
        unit,
        grid_idx,
        grid_shape,
        selected_configs,
        seq_len,
        title=f"Monthly Forecast Trajectory at ({cell_lat:.2f}°N, {cell_lon:.2f}°E) — [{seq_len}-Step Sequence]",
        xaxis_title=f"Timestamp - {month_name} {test_year} (UTC)",
        tick_format="%d",
        dtick="D1",
        table_title="Monthly Forecast Performance Summary (RMSE, ACC & CRPS)",
    )

    # Full-year trajectory (1 point per month -> 12 points total, short month labels Jan, Feb, ...)
    clim_year = float(station_all_years[target_key].mean())
    year_df = station_all_years[station_all_years["year"] == int(test_year)].sort_values("timestamp")
    year_stamps = (
        year_df.groupby(year_df["timestamp"].dt.month)["timestamp"]
        .first()
        .sort_index()
        .tolist()
    )

    fig_year = _build_trajectory_figure(
        df,
        year_df,
        year_stamps,
        clim_year,
        target_label,
        target_key,
        unit,
        grid_idx,
        grid_shape,
        selected_configs,
        seq_len,
        title=f"Annual Forecast Trajectory at ({cell_lat:.2f}°N, {cell_lon:.2f}°E) — [{seq_len}-Step Sequence]",
        xaxis_title=f"Timestamp - {test_year} (UTC)",
        tick_format="%b",
        dtick="M1",
        table_title="Annual Forecast Performance Summary (RMSE, ACC & CRPS)",
    )

    return fig_month, fig_year


# --- Building the Gradio Interface ---
weather_theme = Base(
    primary_hue=colors.sky,
    secondary_hue=colors.teal,
    neutral_hue=colors.slate,
    font=[fonts.GoogleFont("Open Sans"), "Segoe UI", "system-ui", "sans-serif"],
    font_mono=[fonts.GoogleFont("IBM Plex Mono"), "Cascadia Code", "ui-monospace", "monospace"],
)

MODEL_ROWS = {
    base_m: [
        f"{base_m} (Baseline)" if ref_stage == "Baseline" else f"{base_m} + {ref_stage}"
        for ref_stage in REFINEMENT_STAGES
    ]
    for base_m in BASE_MODELS
}

with gr.Blocks(title="Hybrid Weather Forecasting App") as demo:
    active_data = gr.State(None)

    gr.Markdown(
        """
        # Hybrid Weather Forecasting App
        ### Two-Stage Deterministic + Probabilistic Hybrid Model Trained on Konkan-Canara Coast ERA5 Reanalysis Data
        Two-stage spatio-temporal forecasting across **ERA5 reanalysis data** pairing Stage-1 deterministic baselines (`ElasticNet`, `NeuralNet`, `GRU`, `LSTM`) with Stage-2 probabilistic U-Net refinements (`Standard`, `Residual`, `Attention`, `CBAM`) across **4-step (24h)** and **8-step (48h)** lookback windows.
        """
    )

    with gr.Accordion("Dataset Source & Test Year Slice", open=True):
        with gr.Row():
            ds_file = gr.File(label="Upload ERA5 CSV", file_types=[".csv"])
            ds_start = gr.Number(value=None, precision=0, label="Start Year (0 = all)")
            ds_end = gr.Number(value=None, precision=0, label="End Year (0 = all)")
            ds_apply_btn = gr.Button("Load & Filter Dataset", variant="primary")
        ds_status = gr.Markdown("**Active Dataset:** No dataset loaded — upload an ERA5 CSV above and click **Load & Filter Dataset**.")

    with gr.Tabs():
        # TAB 1
        with gr.Tab("1. Spatial Forecast & Uncertainty Map"):
            with gr.Row():
                t1_target = gr.Dropdown(list(TARGET_META.keys()), value="Total Precipitation (tp)", label="Target Variable")
                t1_base = gr.Dropdown(BASE_MODELS, value="LSTM", label="Stage-1 Deterministic Model")
                t1_ref = gr.Dropdown(
                    REF_DISPLAY_CHOICES,
                    value="CBAM U-Net",
                    label="Stage-2 Probabilistic Model",
                )
                t1_seq = gr.Dropdown(list(SEQ_OPTIONS.keys()), value="8 Steps (48h — 8S)", label="Sequence Length")
                t1_time = gr.Dropdown(choices=[], value=None, label="Target Timestamp (UTC)")
            with gr.Row():
                t1_prev_btn = gr.Button("← Previous 6h", size="sm", scale=1)
                t1_btn = gr.Button("Generate Spatial Forecast, Error & Uncertainty Maps", variant="primary", scale=4)
                t1_next_btn = gr.Button("Next 6h →", size="sm", scale=1)
            t1_plot = gr.Plot()
            gr.Markdown(
                "<div style='text-align: center; font-size: 12px; color: #64748b; margin-top: 4px;'>"
                "Basemap data © <a href='https://www.openstreetmap.org/copyright' target='_blank'>OpenStreetMap</a> contributors © "
                "<a href='https://carto.com/attributions' target='_blank'>CARTO</a>"
                "</div>"
            )

            t1_btn.click(
                plot_spatial_forecast,
                inputs=[active_data, t1_target, t1_base, t1_ref, t1_seq, t1_time],
                outputs=t1_plot,
            )
            t1_prev_btn.click(
                lambda data, ts: step_timestamp(data, ts, -1),
                inputs=[active_data, t1_time],
                outputs=t1_time,
            ).then(
                plot_spatial_forecast,
                inputs=[active_data, t1_target, t1_base, t1_ref, t1_seq, t1_time],
                outputs=t1_plot,
            )
            t1_next_btn.click(
                lambda data, ts: step_timestamp(data, ts, 1),
                inputs=[active_data, t1_time],
                outputs=t1_time,
            ).then(
                plot_spatial_forecast,
                inputs=[active_data, t1_target, t1_base, t1_ref, t1_seq, t1_time],
                outputs=t1_plot,
            )

        # TAB 2
        with gr.Tab("2. Grid-Point Time-Series Benchmark"):
            with gr.Row():
                t2_station = gr.Dropdown(
                    choices=[],
                    value=None,
                    label="Grid Coordinates (Lat, Lon)",
                )
                t2_target = gr.Dropdown(list(TARGET_META.keys()), value="2m Temperature (t2m)", label="Target Variable")
                t2_year = gr.Dropdown(choices=[], value=None, label="Test Year")
                t2_season = gr.Dropdown(
                    list(MONTH_MAP.keys()),
                    value="July",
                    label="Month",
                )
                t2_seq = gr.Dropdown(list(SEQ_OPTIONS.keys()), value="8 Steps (48h — 8S)", label="Sequence Length")

            with gr.Group():
                t2_cfg_en = gr.CheckboxGroup(
                    MODEL_ROWS["ElasticNet"],
                    value=[],
                    label="Select Forecast Models (Baseline & Hybrid)",
                )
                t2_cfg_nn = gr.CheckboxGroup(
                    MODEL_ROWS["NeuralNet"],
                    value=[],
                    show_label=False,
                )
                t2_cfg_gru = gr.CheckboxGroup(
                    MODEL_ROWS["GRU"],
                    value=[],
                    show_label=False,
                )
                t2_cfg_lstm = gr.CheckboxGroup(
                    MODEL_ROWS["LSTM"],
                    value=["LSTM (Baseline)", "LSTM + CBAM U-Net Hybrid"],
                    show_label=False,
                )

            t2_btn = gr.Button("Compare Forecast Trajectories", variant="primary")
            t2_plot = gr.Plot()
            t2_year_plot = gr.Plot()

            t2_btn.click(
                plot_location_comparison,
                inputs=[
                    active_data,
                    t2_station,
                    t2_target,
                    t2_year,
                    t2_season,
                    t2_seq,
                    t2_cfg_en,
                    t2_cfg_nn,
                    t2_cfg_gru,
                    t2_cfg_lstm,
                ],
                outputs=[t2_plot, t2_year_plot],
            )

    ds_apply_btn.click(
        apply_dataset_slice,
        inputs=[ds_file, ds_start, ds_end],
        outputs=[active_data, ds_status, t1_time, t2_station, t2_year],
    )

custom_css = """
body,
gradio-app {
    background: linear-gradient(180deg, #f0f7ff 0%, #f8fafc 45%, #f1f5f9 100%) !important;
}

:root,
.gradio-container {
    font-family: "Open Sans", "Segoe UI", system-ui, sans-serif !important;
    letter-spacing: 0.012em !important;
    line-height: 1.5 !important;

    /* Bump Gradio's component font sizes */
    --text-xs: 12px !important;
    --text-sm: 14px !important;
    --text-md: 15px !important;
    --text-lg: 17px !important;
    --block-title-text-size: 14.5px !important;
    --block-label-text-size: 14px !important;
    --checkbox-label-text-size: 14.5px !important;
    --button-large-text-size: 15.5px !important;
    --button-small-text-size: 14px !important;
    --input-text-size: 15px !important;
}

.gradio-container {
    background: transparent !important;
    max-width: 96% !important;
    width: 96% !important;
    margin: 0 auto !important;
    padding-left: 12px !important;
    padding-right: 12px !important;
}

.gradio-container h1 {
    font-size: 28px !important;
    line-height: 1.3 !important;
}

.gradio-container h3 {
    font-size: 17px !important;
    font-weight: 500 !important;
    color: #475569 !important;
    margin-top: 2px !important;
    margin-bottom: 10px !important;
}

.gradio-container .prose p,
.gradio-container .md p {
    font-size: 15.5px !important;
}

.gradio-container button[role="tab"] {
    font-size: 15.5px !important;
    padding: 8px 16px !important;
}

.gradio-container .label-wrap span {
    font-size: 15px !important;
    font-weight: 600 !important;
}

.maplibregl-ctrl-attrib,
.maplibregl-ctrl-attrib-button {
    display: none !important;
}
"""

if __name__ == "__main__":
    demo.launch(
        theme=weather_theme,
        css=custom_css,
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        pwa=True,
    )
