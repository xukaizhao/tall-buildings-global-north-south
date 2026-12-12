from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb, to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "results"

FITS = INPUT / "transitions/Figure4_selected_city_curve_fits.csv"
FIG_DIR = OUT / "figures"
TABLE_DIR = OUT / "tables"
FIG_STEMS = {
    "gdp": "GDP_total_transition_and_north_IQR_20261019",
    "population": "Population_total_transition_and_north_IQR_20261019",
    "urbanization": "Urbanization_total_transition_and_north_IQR_20261019",
}
GROUP_AUDIT = OUT / "city_groups.csv"
CITY_CSV = TABLE_DIR / "Total_x50_transition_city_metrics_20261019.csv"
SUMMARY_CSV = TABLE_DIR / "Total_x50_transition_summary_20261019.csv"

NORTH = "Global North"
SOUTH = "Global South"
GROUPS = (NORTH, SOUTH)
GROUP_COLOR = {NORTH: "#3476A8", SOUTH: "#C9474D"}
PRED_ORDER = ("gdp", "population", "urbanization")
DISPLAY_ALIAS = {"Cixi": "Ningbo"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def fitted_stock(row: dict[str, str], z: np.ndarray) -> np.ndarray:
    """Use the Figure 4 model equation on its normalized [0, 1] coordinate."""
    p = np.asarray(json.loads(row["params_json"]), dtype=float)
    y0 = float(row["first_observed_stock"])
    model = row["selected_model"]
    if model == "exponential":
        return y0 + p[0] * (np.exp(np.clip(p[1] * z, -20.0, 20.0)) - 1.0)
    y = y0 + p[0] * (sigmoid(p[1] * (z - p[2])) - sigmoid(-p[1] * p[2]))
    if model == "double_logistic":
        y += p[3] * (sigmoid(p[4] * (z - p[5])) - sigmoid(-p[4] * p[5]))
    elif model != "logistic":
        raise ValueError(f"Unknown selected model: {model}")
    return y


def get_x_metrics(
    row: dict[str, str], z_grid: np.ndarray
) -> tuple[float, float, float]:
    y = np.clip(fitted_stock(row, z_grid), 0.0, None)
    gain = float(y[-1] - y[0])
    if not np.isfinite(gain) or gain <= 1e-9:
        raise ValueError(
            f"Non-positive fitted gain for {row['city']} / {row['predictor']}"
        )
    xmin = float(row["xmin_transformed"])
    xmax = float(row["xmax_transformed"])
    values = []
    for q in (0.25, 0.50, 0.75):
        target = y[0] + q * gain
        zq = float(np.interp(target, y, z_grid))
        transformed = xmin + zq * (xmax - xmin)
        values.append(
            math.exp(transformed) if row["predictor"] == "gdp" else transformed
        )
    return tuple(values)


def calc_summary(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for pred in PRED_ORDER:
        group_values = {
            group: np.asarray(
                [
                    r["x50"]
                    for r in rows
                    if r["predictor"] == pred and r["global_group"] == group
                ]
            )
            for group in GROUPS
        }
        north_q = np.quantile(group_values[NORTH], [0.25, 0.50, 0.75])
        south_q = np.quantile(group_values[SOUTH], [0.25, 0.50, 0.75])
        south_is_left = south_q[1] <= north_q[1]
        if south_is_left:
            facing_a, facing_b = south_q[2], north_q[0]
        else:
            facing_a, facing_b = north_q[2], south_q[0]
        lo, hi = float(min(facing_a, facing_b)), float(max(facing_a, facing_b))
        bridge_type = "overlap" if facing_a >= facing_b else "gap"
        if bridge_type == "overlap":
            lo, hi = (
                float(max(north_q[0], south_q[0])),
                float(min(north_q[2], south_q[2])),
            )
        target_rows = [r for r in rows if r["predictor"] == pred]
        bridge = [r for r in target_rows if lo <= r["x50"] <= hi]
        pairs = [(n, s) for n in group_values[NORTH] for s in group_values[SOUTH]]
        north_wins = np.mean([float(n > s) + 0.5 * float(n == s) for n, s in pairs])
        separation = max(float(north_wins), 1.0 - float(north_wins))
        summary = {
            "predictor": pred,
            "n_north": int(len(group_values[NORTH])),
            "n_south": int(len(group_values[SOUTH])),
            "north_q25": float(north_q[0]),
            "north_median": float(north_q[1]),
            "north_q75": float(north_q[2]),
            "south_q25": float(south_q[0]),
            "south_median": float(south_q[1]),
            "south_q75": float(south_q[2]),
            "transition_low": lo,
            "transition_high": hi,
            "transition_type": bridge_type,
            "transition_n": len(bridge),
            "transition_north": sum(r["global_group"] == NORTH for r in bridge),
            "transition_south": sum(r["global_group"] == SOUTH for r in bridge),
            "separation_auc": separation,
            "r2_below_0_8": sum(r["r2"] < 0.8 for r in target_rows),
            "r2_unavailable": sum(not np.isfinite(r["r2"]) for r in target_rows),
            "south_in_north_iqr": sum(
                r["global_group"] == SOUTH and north_q[0] <= r["x50"] <= north_q[2]
                for r in target_rows
            ),
            "north_in_south_iqr": sum(
                r["global_group"] == NORTH and south_q[0] <= r["x50"] <= south_q[2]
                for r in target_rows
            ),
        }
        out[pred] = summary
        for r in target_rows:
            r["in_transition_band"] = lo <= r["x50"] <= hi
            r["south_in_north_iqr"] = (
                r["global_group"] == SOUTH and north_q[0] <= r["x50"] <= north_q[2]
            )
            r["north_in_south_iqr"] = (
                r["global_group"] == NORTH and south_q[0] <= r["x50"] <= south_q[2]
            )
    return out


def display_value(pred: str, value: float, digits: int = 1) -> str:
    if pred == "gdp":
        return f"US${value / 1000:,.{digits}f}k"
    if pred == "population":
        return f"{value / 100:,.{digits}f} million"
    return f"{value * 100:.{digits}f}%"


def plot_value(pred: str, value: float) -> float:
    return (
        value / 1000.0
        if pred == "gdp"
        else value / 100.0
        if pred == "population"
        else value * 100.0
    )


def mix_with_white(color: str, white_fraction: float) -> str:
    rgb = np.asarray(to_rgb(color))
    mixed = rgb * (1.0 - white_fraction) + np.ones(3) * white_fraction
    return to_hex(mixed)


def save_data(rows: list[dict], summaries: dict[str, dict]) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    city_fields = [
        "predictor",
        "city",
        "city_display",
        "country",
        "global_group",
        "selected_model",
        "first_year",
        "last_year",
        "n_points",
        "r2",
        "x25",
        "x50",
        "x75",
        "x50_display",
        "in_transition_band",
        "transition_edge_distance",
        "south_in_north_iqr",
        "north_in_south_iqr",
    ]
    with CITY_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=city_fields)
        writer.writeheader()
        for r in sorted(
            rows,
            key=lambda v: (
                PRED_ORDER.index(v["predictor"]),
                v["global_group"],
                v["x50"],
            ),
        ):
            writer.writerow({k: r[k] for k in city_fields})
    summary_fields = list(next(iter(summaries.values())).keys())
    with SUMMARY_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        for pred in PRED_ORDER:
            writer.writerow(summaries[pred])


def make_transition_figure(
    pred: str, rows: list[dict], summary: dict[str, dict], source: list[dict[str, str]]
) -> None:
    """Draw x50, the exact Figure 4 Total fits, and city-level transition intervals."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    metric_rows = [r for r in rows if r["predictor"] == pred]
    s = summary[pred]
    north_q = (s["north_q25"], s["north_median"], s["north_q75"])
    south_q = (s["south_q25"], s["south_median"], s["south_q75"])
    transition_lo, transition_hi = (
        plot_value(pred, s["transition_low"]),
        plot_value(pred, s["transition_high"]),
    )
    south_lo, south_hi = (
        plot_value(pred, s["south_q25"]),
        plot_value(pred, s["south_q75"]),
    )
    north_lo, north_hi = (
        plot_value(pred, s["north_q25"]),
        plot_value(pred, s["north_q75"]),
    )

    # In the detail panel, show every transition-band city once, then cross-IQR cities outside that band.
    bridge = sorted(
        [r for r in metric_rows if r["in_transition_band"]], key=lambda r: r["x50"]
    )
    cross_iqr = sorted(
        [
            r
            for r in metric_rows
            if (r["south_in_north_iqr"] or r["north_in_south_iqr"])
            and not r["in_transition_band"]
        ],
        key=lambda r: r["x50"],
    )
    detail = bridge + cross_iqr
    if not detail:
        raise ValueError(f"No transition or cross-IQR cities for {pred}")
    fit_by_city = {
        r["city"]: r
        for r in source
        if r["function"] == "total"
        and r["predictor"] == pred
        and r["analysis_window"] == "city_specific"
    }
    if set(fit_by_city) != {r["city"] for r in metric_rows}:
        raise ValueError(
            f"Figure 4 {pred} fit rows do not match the x50 analysis sample"
        )

    if pred == "gdp":
        x_a, x_b, x_c = (0, 125), (0, 180), (0, 70)
        ticks_a = [0, 20, 40, 60, 80, 100, 120]
        ticks_b, ticks_c = list(range(0, 181, 20)), list(range(0, 71, 10))
        xlabel_a = "Mid-growth GDP (US$ thousands)"
        xlabel_fit = "GDP per capita (US$ thousands)"
    elif pred == "population":
        x_a = x_b = x_c = (0, 30)
        ticks_a = ticks_b = ticks_c = list(range(0, 31, 5))
        xlabel_a = "Mid-growth urban population (millions)"
        xlabel_fit = "Urban population (millions)"
    else:
        x_a = x_b = x_c = (20, 100)
        ticks_a = ticks_b = ticks_c = [20, 40, 60, 80, 100]
        xlabel_a = "Mid-growth national urbanization rate (%)"
        xlabel_fit = "National urbanization rate (%)"

    fig_height = max(7.8, 6.6 + max(0, len(detail) - 24) * 0.055)
    fig = plt.figure(figsize=(10.8, fig_height))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=(1.00, 1.18),
        height_ratios=(0.92, 1.15),
        left=0.105,
        right=0.985,
        top=0.95,
        bottom=0.15,
        wspace=0.18,
        hspace=0.20,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[:, 1])

    def shade_x_ranges(ax) -> None:
        ax.axvspan(south_lo, south_hi, color=GROUP_COLOR[SOUTH], alpha=0.065, zorder=0)
        ax.axvspan(transition_lo, transition_hi, color="#AEB7BE", alpha=0.16, zorder=0)
        ax.axvspan(north_lo, north_hi, color=GROUP_COLOR[NORTH], alpha=0.075, zorder=0)

    # Panel a: all-city x50 positions with group IQRs.
    shade_x_ranges(ax_a)
    y_base = {NORTH: 1.0, SOUTH: 0.0}
    rng = np.random.default_rng(20261018)
    for group, q in ((NORTH, north_q), (SOUTH, south_q)):
        y0 = y_base[group]
        q25, median, q75 = q
        ax_a.plot(
            [plot_value(pred, q25), plot_value(pred, q75)],
            [y0, y0],
            color=GROUP_COLOR[group],
            alpha=0.48,
            lw=4.6,
            solid_capstyle="round",
            zorder=2,
        )
        ax_a.plot(
            [plot_value(pred, median), plot_value(pred, median)],
            [y0 - 0.15, y0 + 0.15],
            color=GROUP_COLOR[group],
            lw=1.45,
            zorder=3,
        )
        group_rows = [r for r in metric_rows if r["global_group"] == group]
        jitter = rng.uniform(-0.12, 0.12, len(group_rows))
        for r, dy in zip(group_rows, jitter):
            x = plot_value(pred, r["x50"])
            in_band = bool(r["in_transition_band"])
            if in_band:
                distance = min(float(r["transition_edge_distance"]), 1.0)
                face = mix_with_white(GROUP_COLOR[group], 0.44 - 0.20 * distance)
            else:
                face = mix_with_white(GROUP_COLOR[group], 0.30)
            marker = "o" if group == NORTH else "^"
            ax_a.scatter(
                x,
                y0 + dy,
                s=24,
                marker=marker,
                color=face,
                edgecolors="white",
                linewidth=0.35,
                zorder=5,
            )
    ax_a.set_xlim(*x_a)
    ax_a.set_xticks(ticks_a)
    ax_a.set_ylim(-0.28, 1.30)
    ax_a.set_yticks([1, 0], ["North", "South"])
    ax_a.set_xlabel(xlabel_a, labelpad=5, fontsize=8.5)
    ax_a.grid(axis="x", color="#E2E6E9", lw=0.55, zorder=0)
    ax_a.spines[["top", "right", "left"]].set_visible(False)
    ax_a.tick_params(axis="y", length=0, pad=4, labelsize=8)
    ax_a.tick_params(axis="x", length=2.5, labelsize=7.6)
    ax_a.text(
        -0.12,
        1.08,
        "a",
        transform=ax_a.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
    )

    # Panel b: exact Figure 4 Total curves (same fits, x transformation, and log-stock y scale).
    shade_x_ranges(ax_b)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    z_grid = np.linspace(0, 1, 240)
    line_cache = {}
    max_y = 0.0
    for r in metric_rows:
        fit = fit_by_city[r["city"]]
        xmin = float(fit["xmin_transformed"])
        xmax = float(fit["xmax_transformed"])
        transformed_x = xmin + z_grid * (xmax - xmin)
        if pred == "gdp":
            x = np.exp(transformed_x) / 1000.0
        elif pred == "population":
            x = transformed_x / 100.0
        else:
            x = transformed_x * 100.0
        stock = np.clip(fitted_stock(fit, z_grid), 0, None)
        y = np.log10(stock + 1.0)
        line_cache[r["city"]] = (x, y)
        max_y = max(max_y, float(np.nanmax(y)))
        base = mix_with_white(GROUP_COLOR[r["global_group"]], 0.55)
        ax_b.plot(x, y, color=base, alpha=0.42, lw=0.58, zorder=1)
    for r in metric_rows:
        if not (
            r["in_transition_band"]
            or r["south_in_north_iqr"]
            or r["north_in_south_iqr"]
        ):
            continue
        x, y = line_cache[r["city"]]
        if r["in_transition_band"]:
            distance = min(float(r["transition_edge_distance"]), 1.0)
            white = 0.50 - 0.27 * distance
            alpha = 0.38 + 0.25 * distance
            width = 0.66
        else:
            white, alpha, width = 0.35, 0.56, 0.70
        color = mix_with_white(GROUP_COLOR[r["global_group"]], white)
        ax_b.plot(x, y, color=color, alpha=alpha, lw=width, zorder=3)
    ax_b.set_xlim(*x_b)
    ax_b.set_xticks(ticks_b)
    ax_b.set_ylim(0, max_y * 1.08)
    if pred == "gdp":
        ax_b.set_yticks(np.arange(0, max_y * 1.001, 1.0))
    else:
        ax_b.yaxis.set_major_locator(MaxNLocator(5))
    ax_b.set_xlabel(xlabel_fit, labelpad=5, fontsize=8.5)
    ax_b.set_ylabel(r"Cumulative stock, $\log_{10}(S_t+1)$", labelpad=5, fontsize=8.5)
    ax_b.grid(axis="x", color="#E2E6E9", lw=0.55, zorder=0)
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.tick_params(axis="both", labelsize=7.6, pad=2.5, length=2.5)
    ax_b.text(
        -0.12,
        1.08,
        "b",
        transform=ax_b.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
    )

    # Panel c: city-specific x25–x75 intervals and x50 positions.
    shade_x_ranges(ax_c)
    y_positions = list(range(len(detail) - 1, -1, -1))
    detail_labels = [
        r["city_display"] + ("†" if r["n_points"] == 9 else "") for r in detail
    ]
    for r, y in zip(detail, y_positions):
        color = GROUP_COLOR[r["global_group"]]
        ax_c.plot(
            [plot_value(pred, r["x25"]), plot_value(pred, r["x75"])],
            [y, y],
            color=color,
            alpha=0.82,
            lw=1.0,
            solid_capstyle="round",
            zorder=2,
        )
        marker = "o" if r["global_group"] == NORTH else "^"
        ax_c.scatter(
            plot_value(pred, r["x50"]),
            y,
            s=20,
            marker=marker,
            color=color,
            edgecolors="white",
            linewidth=0.35,
            zorder=4,
        )
    if bridge and cross_iqr:
        ax_c.axhline(
            len(detail) - len(bridge) - 0.5,
            color="#9FA7AC",
            lw=0.6,
            ls=(0, (2, 2)),
            zorder=1,
        )
    ax_c.set_xlim(*x_c)
    ax_c.set_xticks(ticks_c)
    ax_c.set_ylim(-0.7, len(detail) - 0.3)
    ax_c.set_yticks(y_positions, detail_labels)
    for label, r in zip(ax_c.get_yticklabels(), detail):
        label.set_color(GROUP_COLOR[r["global_group"]])
    ax_c.set_xlabel(xlabel_fit, labelpad=5, fontsize=8.5)
    ax_c.grid(axis="x", color="#E2E6E9", lw=0.55, zorder=0)
    ax_c.spines[["top", "right", "left"]].set_visible(False)
    detail_font = 6.3 if len(detail) > 40 else (6.8 if len(detail) > 25 else 7.2)
    ax_c.tick_params(axis="y", length=0, pad=4, labelsize=detail_font)
    ax_c.tick_params(axis="x", length=2.5, labelsize=7.5)
    ax_c.text(
        -0.10,
        1.025,
        "c",
        transform=ax_c.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=GROUP_COLOR[NORTH],
            markeredgecolor="white",
            markersize=4.7,
            label="North",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor=GROUP_COLOR[SOUTH],
            markeredgecolor="white",
            markersize=4.9,
            label="South",
        ),
        Patch(facecolor="#B6BEC4", alpha=0.28, edgecolor="none", label="Transition"),
        Patch(
            facecolor=GROUP_COLOR[NORTH],
            alpha=0.13,
            edgecolor="none",
            label="North IQR",
        ),
        Patch(
            facecolor=GROUP_COLOR[SOUTH],
            alpha=0.13,
            edgecolor="none",
            label="South IQR",
        ),
        Line2D([0], [0], color="none", label="† 9 source years"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.055),
        ncol=len(legend_handles),
        frameon=False,
        fontsize=9.2,
        handletextpad=0.35,
        columnspacing=0.9,
        handlelength=1.0,
        borderaxespad=0.0,
        alignment="right",
    )
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"{FIG_STEMS[pred]}.{ext}", dpi=450, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    z_grid = np.linspace(0.0, 1.0, 4001)
    source = read_csv(FITS)
    audit_rows = read_csv(GROUP_AUDIT)
    group_by_city = {r["city"]: r["global_group"] for r in audit_rows}
    if len(group_by_city) != len(audit_rows) or set(group_by_city.values()) != set(GROUPS):
        raise ValueError("Expected unique city assignments covering both groups.")
    fit_cities = {
        r["city"]
        for r in source
        if r["function"] == "total"
        and r["analysis_window"] == "city_specific"
        and r["predictor"] in PRED_ORDER
    }
    missing_groups = sorted(fit_cities - set(group_by_city))
    if missing_groups:
        raise ValueError(
            f"Cities missing from the city classification: {missing_groups}"
        )
    for src in source:
        if src["city"] in group_by_city:
            src["global_group"] = group_by_city[src["city"]]
    rows = []
    for src in source:
        if (
            src["function"] != "total"
            or src["analysis_window"] != "city_specific"
            or src["predictor"] not in PRED_ORDER
        ):
            continue
        if src["global_group"] not in GROUPS:
            raise ValueError(
                f"Unexpected group for {src['city']}: {src['global_group']}"
            )
        x25, x50, x75 = get_x_metrics(src, z_grid)
        pred = src["predictor"]
        rows.append(
            {
                "predictor": pred,
                "city": src["city"],
                "city_display": DISPLAY_ALIAS.get(src["city"], src["city"]),
                "country": src["country_std"],
                "global_group": src["global_group"],
                "selected_model": src["selected_model"],
                "first_year": int(float(src["first_year"])),
                "last_year": int(float(src["last_year"])),
                "n_points": int(float(src["n_points"])),
                "r2": float(src["r2"]) if src["r2"].strip() else float("nan"),
                "x25": x25,
                "x50": x50,
                "x75": x75,
                "x50_display": display_value(pred, x50),
                "plot_x50": plot_value(pred, x50),
                "plot_transition_low": 0.0,
                "plot_transition_high": 1.0,
            }
        )
    fit_keys = {(r["predictor"], r["city"]) for r in rows}
    if len(fit_keys) != len(rows):
        raise ValueError("Expected at most one selected fit per predictor and city.")
    if {(r["predictor"], r["global_group"]) for r in rows} != {
        (pred, group) for pred in PRED_ORDER for group in GROUPS
    }:
        raise ValueError("Expected selected total-stock fits for both groups in every predictor.")
    summaries = calc_summary(rows)
    for pred, s in summaries.items():
        lo = plot_value(pred, s["transition_low"])
        hi = plot_value(pred, s["transition_high"])
        # GDP panel is logarithmic, so its visual midpoint is the geometric midpoint.
        if pred == "gdp":
            center = math.sqrt(lo * hi)
        else:
            center = (lo + hi) / 2.0
        for r in rows:
            if r["predictor"] == pred:
                r["plot_transition_low"] = lo
                r["plot_transition_high"] = hi
                r["plot_transition_center"] = center
                r["transition_edge_distance"] = (
                    abs(r["plot_x50"] - center) / max(abs(hi - lo) / 2, 1e-12)
                    if r["in_transition_band"]
                    else ""
                )
    save_data(rows, summaries)
    for pred in PRED_ORDER:
        make_transition_figure(pred, rows, summaries, source)
    for pred in PRED_ORDER:
        s = summaries[pred]
        print(
            f"{pred}: n={s['n_north'] + s['n_south']} (N={s['n_north']}, S={s['n_south']}), "
            f"{s['transition_type']} [{s['transition_low']:.4g}, {s['transition_high']:.4g}], "
            f"bridge={s['transition_n']} (N={s['transition_north']}, S={s['transition_south']}), "
            f"AUC={s['separation_auc']:.3f}"
        )


if __name__ == "__main__":
    main()
