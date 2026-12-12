"""Continental distributions of first completions, stocks and spatial configurations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "results"

ORDER = ["Asia", "North America", "South America", "Europe", "Oceania", "Africa"]
COLORS = {
    "Asia": "#D46B3D",
    "North America": "#3D79B5",
    "South America": "#B29437",
    "Europe": "#886AB3",
    "Oceania": "#31998E",
    "Africa": "#756751",
}
N, S = "Global North", "Global South"
SCORE = "inner_outer_mean_score_20"
DISPLAY = {"Mexico": "Mexico City", "Panama": "Panama City", "Cixi": "Ningbo"}
FONT = 12.4
TICK_FONT = 19.5
AXIS_FONT = 25.5
PANEL_FONT = 25.5
LEGEND_FONT = 16.0
ARROW_MIN = 10.0  # screen pixels at the fixed 100 dpi layout canvas
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#90979C",
        "text.color": "#26323A",
        "axes.labelcolor": "#26323A",
        "xtick.color": "#4B5257",
        "ytick.color": "#4B5257",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def box_distance(point, boxes):
    dx = np.maximum(np.maximum(boxes[:, 0] - point[0], point[0] - boxes[:, 2]), 0)
    dy = np.maximum(np.maximum(boxes[:, 1] - point[1], point[1] - boxes[:, 3]), 0)
    return np.hypot(dx, dy)


def segment_crossings(a, b, c, d):
    """Strict segment crossings, broadcasting candidate and existing leaders."""
    if len(c) == 0:
        return np.zeros(len(a), dtype=int)
    av, bv, cv, dv = a[:, None, :], b[:, None, :], c[None, :, :], d[None, :, :]
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    return (
        (cross(bv - av, cv - av) * cross(bv - av, dv - av) < -1e-7)
        & (cross(dv - cv, av - cv) * cross(dv - cv, bv - cv) < -1e-7)
    ).sum(axis=1)


def label_candidates(point, width, height, bounds, cloud):
    px, py = point
    positions = []
    for gap in [4, 7, 11, 17, 25, 36, 50, 68, 90, 120]:
        positions.extend(
            [
                (px + gap, py - height / 2),
                (px - gap - width, py - height / 2),
                (px - width / 2, py + gap),
                (px - width / 2, py - gap - height),
                (px + gap, py + gap),
                (px - gap - width, py + gap),
                (px + gap, py - gap - height),
                (px - gap - width, py - gap - height),
            ]
        )
    pos = np.array(positions, dtype=float)
    pos[:, 0] = np.clip(pos[:, 0], bounds.x0 + 5, bounds.x1 - width - 5)
    pos[:, 1] = np.clip(pos[:, 1], bounds.y0 + 5, bounds.y1 - height - 5)
    boxes = np.column_stack([pos, pos + np.array([width, height])])
    boxes = np.unique(np.round(boxes, 6), axis=0)
    edge = box_distance(point, boxes)
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    covered = (
        (cloud[None, :, 0] >= boxes[:, None, 0] - 4)
        & (cloud[None, :, 0] <= boxes[:, None, 2] + 4)
        & (cloud[None, :, 1] >= boxes[:, None, 1] - 4)
        & (cloud[None, :, 1] <= boxes[:, None, 3] + 4)
    ).sum(1)
    endpoints = np.maximum(boxes[:, :2], np.minimum(point, boxes[:, 2:]))
    # A tiny center penalty resolves ties without punishing long city names.
    cost = edge**2 + 0.002 * np.sum((center - point) ** 2, axis=1) + covered * 200000
    return dict(boxes=boxes, edge=edge, endpoints=endpoints, covered=covered, cost=cost)


def measure_text(ax, label, size=FONT, bold=False):
    probe = ax.text(0, 0, label, fontsize=size, fontweight="bold" if bold else "normal")
    bbox = probe.get_window_extent(ax.figure.canvas.get_renderer())
    probe.remove()
    return bbox.width + 2, bbox.height + 2


def optimize_labels(
    ax,
    rows,
    *,
    fixed_boxes=(),
    restarts=24,
    font_size=FONT,
    bold=False,
    extra_cloud=None,
):
    """Multi-start local label assignment with edge-length and crossing costs."""
    ax.figure.canvas.draw()
    points = ax.transData.transform(rows[["plot_x", "plot_y"]].to_numpy())
    bounds = ax.get_window_extent()
    labels = [DISPLAY.get(city, city) for city in rows.city]
    cloud = (
        points
        if extra_cloud is None
        else np.vstack([points, ax.transData.transform(extra_cloud)])
    )
    candidates = [
        label_candidates(
            point, *measure_text(ax, label, font_size, bold), bounds, cloud
        )
        for point, label in zip(points, labels)
    ]
    # Start in the dense neighborhoods, where early choices matter most.
    scaled = (points[:, None, :] - points[None, :, :]) / np.array([85, 32])
    density = np.exp(-0.5 * np.sum(scaled**2, axis=2)).sum(1)
    rng = np.random.default_rng(20261015)
    best = None
    fixed = np.array(fixed_boxes, dtype=float).reshape(-1, 4)

    def one_pass(order, initial=None):
        chosen = {} if initial is None else dict(initial)
        for i in order:
            box_list = [fixed] if len(fixed) else []
            other_ids = [j for j in chosen if j != i]
            if other_ids:
                box_list.append(
                    np.array([candidates[j]["boxes"][chosen[j]] for j in other_ids])
                )
            other = np.vstack(box_list) if box_list else np.empty((0, 4))
            q = candidates[i]
            boxes = q["boxes"]
            if len(other):
                hit = (
                    (boxes[:, None, 0] - 2 < other[None, :, 2] + 2)
                    & (boxes[:, None, 2] + 2 > other[None, :, 0] - 2)
                    & (boxes[:, None, 1] - 2 < other[None, :, 3] + 2)
                    & (boxes[:, None, 3] + 2 > other[None, :, 1] - 2)
                )
                collisions = hit.sum(1)
            else:
                collisions = np.zeros(len(boxes), dtype=int)
            lines = [
                j for j in other_ids if candidates[j]["edge"][chosen[j]] > ARROW_MIN
            ]
            starts = np.array([points[j] for j in lines]).reshape(-1, 2)
            ends = np.array(
                [candidates[j]["endpoints"][chosen[j]] for j in lines]
            ).reshape(-1, 2)
            crossing = segment_crossings(
                np.repeat(points[i][None, :], len(boxes), axis=0),
                q["endpoints"],
                starts,
                ends,
            )
            crossing = np.where(q["edge"] > ARROW_MIN, crossing, 0)
            cost = (
                q["cost"]
                + collisions * 10000000
                + crossing * 300
                + np.where(q["edge"] > ARROW_MIN, 55, 0)
            )
            chosen[i] = int(np.argmin(cost))
        return chosen

    def evaluate(chosen):
        boxes = np.array([candidates[i]["boxes"][chosen[i]] for i in range(len(rows))])
        edge = np.array([candidates[i]["edge"][chosen[i]] for i in range(len(rows))])
        collisions = (
            (boxes[:, None, 0] - 1 < boxes[None, :, 2] + 1)
            & (boxes[:, None, 2] + 1 > boxes[None, :, 0] - 1)
            & (boxes[:, None, 1] - 1 < boxes[None, :, 3] + 1)
            & (boxes[:, None, 3] + 1 > boxes[None, :, 1] - 1)
        )
        overlap = int(np.triu(collisions, 1).sum())
        covered = int(
            sum(candidates[i]["covered"][chosen[i]] for i in range(len(rows)))
        )
        arrow_ids = np.flatnonzero(edge > ARROW_MIN)
        starts = points[arrow_ids]
        ends = np.array(
            [candidates[i]["endpoints"][chosen[i]] for i in arrow_ids]
        ).reshape(-1, 2)
        crossing = int(segment_crossings(starts, ends, starts, ends).sum() // 2)
        score = (
            overlap * 10000000
            + covered * 200000
            + crossing * 300
            + float(np.sum(edge**2))
            + len(arrow_ids) * 55
            + float(edge.max() ** 2) * 2
        )
        return (
            score,
            dict(
                overlap_pairs=overlap,
                points_under_labels=covered,
                leader_n=len(arrow_ids),
                leader_crossings=crossing,
                max_edge_distance_px=float(edge.max()),
                mean_edge_distance_px=float(edge.mean()),
                p95_edge_distance_px=float(np.quantile(edge, 0.95)),
            ),
            boxes,
            edge,
        )

    for attempt in range(restarts):
        order = np.argsort(-(density + rng.normal(0, 0.4 if attempt else 0, len(rows))))
        chosen = one_pass(order)
        for _ in range(2):
            _, _, _, edge = evaluate(chosen)
            chosen = one_pass(np.argsort(-edge), chosen)
        score, metrics, boxes, edge = evaluate(chosen)
        if best is None or score < best[0]:
            best = (score, chosen, metrics, boxes, edge)
    _, chosen, metrics, boxes, edge = best
    audit = []
    for i, row in enumerate(rows.itertuples()):
        box = boxes[i]
        anchor = points[i]
        endpoint = candidates[i]["endpoints"][chosen[i]]
        if edge[i] > ARROW_MIN:
            direction = (endpoint - anchor) / edge[i]
            start = anchor + direction * 5
            end = endpoint - direction * 2
            xx, yy = ax.transData.inverted().transform(np.vstack([start, end])).T
            ax.plot(xx, yy, c="#AEB5BA", lw=0.45, alpha=0.72, zorder=4)
        tx, ty = ax.transData.inverted().transform(box[:2] + 1)
        ax.text(
            tx,
            ty,
            labels[i],
            fontsize=font_size,
            fontweight="bold" if bold else "normal",
            color=COLORS[row.continent],
            ha="left",
            va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.62, pad=0.25),
            zorder=5,
        )
        audit.append(
            dict(
                city=row.city,
                label=labels[i],
                continent=row.continent,
                global_group=row.global_group,
                point_x=row.plot_x,
                point_y=row.plot_y,
                label_x=float(tx),
                label_y=float(ty),
                leader=bool(edge[i] > ARROW_MIN),
                edge_distance_px=float(edge[i]),
            )
        )
    return pd.DataFrame(audit), metrics


def ellipse(group):
    coords = group[["plot_x", "transform_y"]].to_numpy()
    center = coords.mean(0)
    if len(coords) < 3:
        return center, None, dict(n=len(coords), kind="singleton_ring")
    covariance = np.cov(coords, rowvar=False)
    if np.linalg.matrix_rank(covariance) < 2:
        return center, None, dict(n=len(coords), kind="insufficient_rank")
    z = coords - center
    d2 = np.sum(z * np.linalg.solve(covariance, z.T).T, axis=1)
    radius = float(np.sort(d2)[int(np.ceil(0.75 * len(coords))) - 1] * (1 + 1e-10))
    v, w = np.linalg.eigh(covariance)
    theta = np.linspace(0, 2 * np.pi, 721)
    boundary = center[:, None] + w @ np.diag(np.sqrt(v * radius)) @ np.array(
        [np.cos(theta), np.sin(theta)]
    )
    check = boundary.T - center
    np.testing.assert_allclose(
        np.sum(check * np.linalg.solve(covariance, check.T).T, axis=1),
        radius,
        rtol=1e-9,
    )
    return (
        center,
        boundary,
        dict(
            n=len(coords),
            kind="data_ellipse",
            center_x=float(center[0]),
            center_transformed_y=float(center[1]),
            covariance=covariance.tolist(),
            radius_squared=radius,
            enclosed_n=int((d2 <= radius).sum()),
            realized_coverage=float((d2 <= radius).mean()),
        ),
    )


def make_axes(kind):
    fig, ax = plt.subplots(figsize=(26, 16), dpi=100)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.12, top=0.965)
    if kind == "Fig1b":
        ax.set_yscale("log")
        ax.set(
            xlim=(1885, 2020),
            ylim=(15, 2200),
            xlabel="First recorded 100 m completion year",
            ylabel="Completed 100 m building stock in 2025",
        )
        ax.set_xticks(np.arange(1890, 2021, 10))
        ax.set_yticks(
            [20, 50, 100, 200, 500, 1000, 2000],
            ["20", "50", "100", "200", "500", "1,000", "2,000"],
        )
        ax.tick_params(which="minor", left=False)
    else:
        ax.set(
            xlim=(-1, 47),
            ylim=(-0.015, 1.035),
            xlabel="D90 from municipal reference point (km)",
            ylabel="Inner / outer mean radial density score, S20",
        )
        ax.set_xticks(np.arange(0, 46, 5))
        ax.set_yticks(np.arange(0, 1.01, 0.1))
    ax.tick_params(labelsize=TICK_FONT, pad=7)
    ax.xaxis.label.set_size(AXIS_FONT)
    ax.yaxis.label.set_size(AXIS_FONT)
    ax.xaxis.labelpad = 13
    ax.yaxis.labelpad = 16
    ax.grid(which="major", color="#EDF0F2", lw=0.65)
    return fig, ax


def draw(data, kind, with_ellipses):
    if kind == "Fig2":
        return draw_fig2_details(data, with_ellipses)
    fig, ax = make_axes(kind)
    xcut = float(data.plot_x.median())
    ycut = 81 if kind == "Fig1b" else 0.5
    ax.axvline(xcut, color="#A2A8AD", ls=(0, (4, 3)), lw=0.85, zorder=0.8)
    ax.axhline(ycut, color="#A2A8AD", ls=(0, (4, 3)), lw=0.85, zorder=0.8)
    params = []
    if with_ellipses:
        for continent in ORDER:
            group = data[data.continent.eq(continent)]
            center, boundary, meta = ellipse(group)
            color = COLORS[continent]
            meta["continent"] = continent
            params.append(meta)
            cy = 10 ** center[1] if kind == "Fig1b" else center[1]
            if boundary is None:
                ax.scatter(
                    center[0],
                    cy,
                    s=340,
                    facecolors="none",
                    edgecolors=color,
                    lw=1.5,
                    zorder=4,
                )
            else:
                yy = 10 ** boundary[1] if kind == "Fig1b" else boundary[1]
                ax.fill(boundary[0], yy, facecolor=color, alpha=0.05, lw=0, zorder=1)
                ax.plot(boundary[0], yy, color=color, lw=1.5, alpha=0.85, zorder=2)
                ax.scatter(
                    center[0], cy, c=color, marker="+", s=80, linewidths=1.5, zorder=4
                )
    for co in ORDER:
        for group, marker in [(N, "o"), (S, "^")]:
            q = data[data.continent.eq(co) & data.global_group.eq(group)]
            ax.scatter(
                q.plot_x,
                q.plot_y,
                c=COLORS[co],
                marker=marker,
                s=67 if marker == "^" else 62,
                edgecolors="white",
                lw=0.45,
                alpha=0.92,
                zorder=3,
            )
    handles = [
        Line2D(
            [], [], ls="", marker="o", c="#4D5358", markersize=7, label="Global North"
        ),
        Line2D(
            [], [], ls="", marker="^", c="#4D5358", markersize=8, label="Global South"
        ),
    ]
    handles.extend(
        [
            Line2D([], [], ls="", marker="o", c=COLORS[co], markersize=7, label=co)
            for co in ORDER
        ]
    )
    if with_ellipses:
        handles.append(
            Line2D([], [], color="#6B767E", lw=1.5, label="Distribution ellipse")
        )
    legend = fig.legend(
        handles=handles,
        frameon=False,
        ncol=len(handles),
        loc="lower right",
        bbox_to_anchor=(0.985, 0.035),
        fontsize=LEGEND_FONT,
        columnspacing=1.25,
        handletextpad=0.6,
        markerfirst=False,
        alignment="right",
    )
    fixed = []
    if kind == "Fig1b":
        centers = []
        for co in ORDER:
            center, _, _ = ellipse(data[data.continent.eq(co)])
            centers.append(
                dict(
                    city=co,
                    continent=co,
                    global_group=N,
                    plot_x=center[0],
                    plot_y=10 ** center[1],
                )
            )
        group_audit, group_metrics = optimize_labels(
            ax,
            pd.DataFrame(centers),
            restarts=6,
            font_size=15,
            bold=True,
            extra_cloud=data[["plot_x", "plot_y"]].to_numpy(),
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for artist in ax.texts:
            bb = artist.get_window_extent(renderer)
            fixed.append([bb.x0, bb.y0, bb.x1, bb.y1])
    audit, metrics = optimize_labels(ax, data, fixed_boxes=fixed, restarts=24)
    stem = "FigureS2"
    for legend in fig.legends:
        legend.set_bbox_to_anchor((0.985, -0.012))
    for ext in ("png", "pdf", "svg"):
        fig.savefig(
            OUT / f"{stem}.{ext}",
            dpi=220,
            bbox_inches="tight",
            pad_inches=0.1,
            facecolor="white",
        )
    plt.close(fig)


def draw_fig2_details(data, with_ellipses):
    fig = plt.figure(figsize=(28, 21), dpi=100)
    main = fig.add_axes([0.065, 0.605, 0.92, 0.35])
    upper = fig.add_axes([0.065, 0.115, 0.42, 0.38])
    lower = fig.add_axes([0.565, 0.115, 0.42, 0.38])
    main.set(
        xlim=(-1, 47),
        ylim=(-0.015, 1.035),
        xlabel="D90 from municipal reference point (km)",
        ylabel="Inner / outer mean radial density score, S20",
    )
    main.set_xticks(np.arange(0, 46, 5))
    main.set_yticks(np.arange(0, 1.01, 0.1))
    main.set_title(
        f"a  All {len(data)} cities", loc="left", fontweight="bold", fontsize=PANEL_FONT, pad=14
    )
    bmask = data.plot_x.lt(7) & data.plot_y.between(0.35, 0.70)
    cmask = data.plot_x.ge(7) & data.plot_x.lt(14) & data.plot_y.between(0.35, 0.70)
    outside = ~(bmask | cmask)
    selections = [data[outside], data[bmask], data[cmask]]
    params = []
    for ax, subset in [(main, data), (upper, data[bmask]), (lower, data[cmask])]:
        ax.grid(which="major", color="#EDF0F2", lw=0.65)
        ax.axvline(
            float(data.plot_x.median()),
            color="#A2A8AD",
            ls=(0, (4, 3)),
            lw=0.85,
            zorder=0.8,
        )
        ax.axhline(0.5, color="#A2A8AD", ls=(0, (4, 3)), lw=0.85, zorder=0.8)
        for co in ORDER:
            for group, marker in [(N, "o"), (S, "^")]:
                q = subset[subset.continent.eq(co) & subset.global_group.eq(group)]
                ax.scatter(
                    q.plot_x,
                    q.plot_y,
                    c=COLORS[co],
                    marker=marker,
                    s=62 if ax == main else 58,
                    edgecolors="white",
                    lw=0.45,
                    alpha=0.92,
                    zorder=3,
                )
        ax.tick_params(labelsize=TICK_FONT, pad=7)
        ax.xaxis.label.set_size(AXIS_FONT)
        ax.yaxis.label.set_size(AXIS_FONT)
        ax.xaxis.labelpad = 13
        ax.yaxis.labelpad = 16
    for ax, lo, hi, label in [(upper, 0, 7, "b"), (lower, 7, 14, "c")]:
        ax.set(
            xlim=(lo - 0.15, hi + 0.15),
            ylim=(0.34, 0.71),
            xlabel="D90 (km)",
            ylabel="S20",
        )
        ax.set_xticks(np.arange(lo, hi + 0.1, 1))
        ax.set_yticks(np.arange(0.35, 0.701, 0.05))
        ax.set_title(
            f"{label}  Detail: {lo}-{hi} km",
            loc="left",
            fontweight="bold",
            fontsize=PANEL_FONT,
            pad=14,
        )
        main.add_patch(
            Rectangle(
                (lo, 0.35),
                hi - lo,
                0.35,
                facecolor="none",
                edgecolor="#59636C",
                lw=0.9,
                ls=(0, (5, 4)),
                zorder=4,
            )
        )
        main.text(
            lo + 0.3,
            0.705,
            label,
            fontweight="bold",
            fontsize=21,
            color="#59636C",
            va="bottom",
        )
    if with_ellipses:
        for co in ORDER:
            center, boundary, meta = ellipse(data[data.continent.eq(co)])
            meta["continent"] = co
            params.append(meta)
            if boundary is None:
                main.scatter(
                    center[0],
                    center[1],
                    s=310,
                    facecolors="none",
                    edgecolors=COLORS[co],
                    lw=1.5,
                    zorder=4,
                )
            else:
                main.fill(
                    boundary[0],
                    boundary[1],
                    facecolor=COLORS[co],
                    alpha=0.05,
                    lw=0,
                    zorder=1,
                )
                main.plot(
                    boundary[0],
                    boundary[1],
                    color=COLORS[co],
                    lw=1.5,
                    alpha=0.85,
                    zorder=2,
                )
                main.scatter(
                    center[0],
                    center[1],
                    c=COLORS[co],
                    marker="+",
                    s=75,
                    linewidths=1.5,
                    zorder=4,
                )
    handles = [
        Line2D(
            [], [], ls="", marker="o", c="#4D5358", markersize=7, label="Global North"
        ),
        Line2D(
            [], [], ls="", marker="^", c="#4D5358", markersize=8, label="Global South"
        ),
    ]
    handles.extend(
        [
            Line2D([], [], ls="", marker="o", c=COLORS[co], markersize=7, label=co)
            for co in ORDER
        ]
    )
    if with_ellipses:
        handles.append(
            Line2D([], [], color="#6B767E", lw=1.5, label="Distribution ellipse")
        )
    fig.legend(
        handles=handles,
        frameon=False,
        ncol=len(handles),
        loc="lower right",
        bbox_to_anchor=(0.985, 0.035),
        fontsize=LEGEND_FONT,
        columnspacing=1.25,
        handletextpad=0.6,
        markerfirst=False,
        alignment="right",
    )
    audits = []
    panel_metrics = []
    for label, ax, subset in zip(["a", "b", "c"], [main, upper, lower], selections):
        audit, metrics = optimize_labels(
            ax,
            subset,
            restarts=24,
            extra_cloud=data[["plot_x", "plot_y"]].to_numpy() if label == "a" else None,
        )
        audit["panel"] = label
        audits.append(audit)
        panel_metrics.append(dict(panel=label, n=len(subset), **metrics))
    audit = pd.concat(audits, ignore_index=True)
    assert (
        len(audit) == len(data) and audit.city.is_unique and set(audit.city) == set(data.city)
    )
    assert sum(m["overlap_pairs"] for m in panel_metrics) == 0
    for ext in ("png", "pdf", "svg"):
        fig.savefig(
            OUT / f"FigureS3.{ext}",
            dpi=220,
            bbox_inches="tight",
            pad_inches=0.1,
            facecolor="white",
        )
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    first = pd.read_csv(INPUT / "Fig1b_all_cities.csv")
    second = pd.read_csv(OUT / "spatial/Figure2_S20_city_classification.csv")
    audit = pd.read_csv(OUT / "city_groups.csv")
    group_map = audit.set_index("city").global_group
    for frame in (first, second):
        mapped = frame.city.map(group_map)
        if mapped.isna().any():
            raise ValueError(
                f"Unmapped cities in scatter data: {frame.loc[mapped.isna(), 'city'].tolist()}"
            )
        frame["global_group"] = mapped
    first["plot_x"] = first.first_building_year
    first["plot_y"] = first.current_stock_2025
    first["transform_y"] = np.log10(first.plot_y)
    second["plot_x"] = second.D90_km
    second["plot_y"] = second[SCORE]
    second["transform_y"] = second.plot_y
    assert first.city.is_unique and second.city.is_unique
    assert set(second.city).issubset(first.city)
    draw(first, "Fig1b", True)
    draw_fig2_details(second, True)
