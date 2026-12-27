"""Helpers for the reproduction notebooks: crops, channels, PCA and tiles.

A notebook cell calls one function here. Every function takes an open `io.Run`.
A file from an older karak that lacks a group raises `io.MissingInput` naming it.
"""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from . import constants as C
from . import render
from .io import Run

Window = tuple[int, int, int, int]   # row0, col0, height, width in working (2x) pixels

CHANNEL_STYLE: dict[str, object] = {"panel_w": 3.0, "panel_h": 3.0, "cols": 4, "cmap": "viridis",
                                    "tick_pt": 6, "title_pt": 8}
BEFORE_AFTER_STYLE: dict[str, object] = {"panel_w": 3.2, "panel_h": 3.2, "cmap": "viridis",
                                         "diff_cmap": "coolwarm", "title_pt": 8}
TILES_STYLE: dict[str, object] = {"fig_w": 6.5, "max_px": 1200, "line_color": "white",
                                  "label_pt": 6, "title_pt": 8}
TILE_STYLE: dict[str, object] = {"panel_w": 3.0, "panel_h": 3.0, "prob_cmap": "magma",
                                 "noise_color": "black", "title_pt": 8}


def crop(run: Run, window: Window | str | None) -> tuple[slice, slice]:
    """Row and column slices of a window, clipped to the image.

    A name is looked up in `constants.WINDOWS`. None gives the whole image.
    """
    h, w = run.geometry.shape_2x
    if window is None:
        return slice(0, h), slice(0, w)
    if isinstance(window, str):
        if window not in C.WINDOWS:
            raise ValueError(f"unknown window '{window}'; known windows: {', '.join(sorted(C.WINDOWS))}")
        window = C.WINDOWS[window]
    r0, c0, dh, dw = (int(x) for x in window)
    rs = slice(max(r0, 0), min(r0 + dh, h))
    cs = slice(max(c0, 0), min(c0 + dw, w))
    if rs.stop <= rs.start or cs.stop <= cs.start:
        raise ValueError(f"window {tuple(window)} is empty inside the {h} x {w} image")
    return rs, cs


def channel_stats(run: Run, stage: str) -> dict[str, dict]:
    """Mean, std and the 1st and 99th percentile of every channel over the mineral pixels.

    One channel is in memory at a time.
    """
    names = run.element_order
    out: dict[str, dict] = {}
    for el in names:
        v = run.cube(stage, None, [el])[:, :, 0][run.mask]
        p01, p99 = np.percentile(v, [1, 99])
        out[el] = {"mean": float(v.mean(dtype=np.float64)), "std": float(v.std(dtype=np.float64)),
                   "p01": float(p01), "p99": float(p99)}
    return out


def _ticks(ax, pt):
    ax.tick_params(labelsize=pt)


def show_channels(run: Run, elements: list[str], window: Window | str | None = None,
                  stage: str = "raw", **style) -> Figure:
    """One panel per element for a stage, cropped to a window."""
    s = render.style(CHANNEL_STYLE, style)
    rs, cs = crop(run, window)
    cube = run.cube(stage, (rs, cs), list(elements))
    n = len(elements)
    cols = min(int(s.cols), n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(s.panel_w * cols, s.panel_h * rows), squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        if i >= n:
            ax.axis("off")
            continue
        ch = cube[:, :, i]
        lo, hi = np.nanpercentile(ch, [1, 99])
        ax.imshow(ch, cmap=s.cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(f"{elements[i]} ({stage})", fontsize=s.title_pt)
        _ticks(ax, s.tick_pt)
    fig.tight_layout()
    return fig


def show_before_after(before: np.ndarray, after: np.ndarray, titles: tuple[str, str], **style) -> Figure:
    """Two images side by side and their difference (after minus before)."""
    s = render.style(BEFORE_AFTER_STYLE, style)
    before, after = np.asarray(before, float), np.asarray(after, float)
    diff = after - before
    lim = float(np.nanmax(np.abs(diff))) or 1.0
    both = np.concatenate([before.ravel(), after.ravel()])
    lo, hi = np.nanpercentile(both, [1, 99])
    fig, axes = plt.subplots(1, 3, figsize=(3 * s.panel_w, s.panel_h), squeeze=False)
    for ax, img, title in zip(axes[0], (before, after), titles):
        ax.imshow(img, cmap=s.cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(title, fontsize=s.title_pt)
    axes[0, 2].imshow(diff, cmap=s.diff_cmap, vmin=-lim, vmax=lim, interpolation="nearest")
    axes[0, 2].set_title(f"{titles[1]} minus {titles[0]}", fontsize=s.title_pt)
    fig.tight_layout()
    return fig


@dataclass
class PCAResult:
    variance_ratio: np.ndarray   # (C,)
    loadings: np.ndarray         # (C, C), one component per row
    scores: np.ndarray           # (N, k) float32, the first k = n_used components
    n_used: int
    elements: list[str]


def pca_scores(run: Run) -> PCAResult:
    """Full-rank PCA of the normalized mineral pixels, fitted the way karak fits it.

    The cube is read once and released before the function returns.
    """
    from karak.clustering.pca import fit_pca
    from karak.core_params import PCAConfig

    n_used = int(run.attr("clusters", "n_pca_components_used"))
    cube = run.cube("normalized")
    cfg = PCAConfig(n_components=None, subsample_fraction=None,
                    random_state=int(run.flow_param("pca", "random_state")))
    model, feats, _ = fit_pca(cube, run.mask, cfg)
    del cube
    return PCAResult(variance_ratio=np.asarray(model.explained_variance_ratio_, np.float64),
                     loadings=np.asarray(model.components_, np.float64),
                     scores=np.ascontiguousarray(feats[:, :n_used], np.float32),
                     n_used=n_used, elements=list(run.element_order))


def score_map(run: Run, pca: PCAResult, component: int) -> np.ndarray:
    """One PCA score as a 2-D image, NaN outside the mask."""
    if not 0 <= component < pca.n_used:
        raise ValueError(f"component {component} is outside 0 to {pca.n_used - 1}")
    img = np.full(run.geometry.shape_2x, np.nan, np.float32)
    img[run.mineral_indices[:, 0], run.mineral_indices[:, 1]] = pca.scores[:, component]
    return img


def tile_summary(run: Run) -> list[dict]:
    """One record per tile: grid geometry from karak joined to the stored tile counts."""
    from karak.clustering.tiling import compute_tile_grid

    from .io import resolve_min_tile_pixels

    run._need_group("clusters/tiled")
    hdb = {n["id"]: n["params"] for n in run.flow["nodes"]}["hdb"]
    grid = compute_tile_grid(run.mineral_indices, run.geometry.shape_2x, int(hdb["tile_size"]),
                             resolve_min_tile_pixels(hdb), log=False)
    t = run.node("clusters/tiled")
    ids = t["tile_ids"][:]
    cols = {k: t[f"tile_{k}"][:] for k in ("n_clusters", "n_noise", "n_new_phases", "deferred")}
    where = {int(i): j for j, i in enumerate(ids)}
    out = []
    for g in grid:
        j = where.get(g.tile_id)
        rec = {"id": int(g.tile_id), "row0": int(g.row_start), "col0": int(g.col_start),
               "height": int(g.row_end - g.row_start), "width": int(g.col_end - g.col_start),
               "n_pixels": int(len(g.pixel_indices))}
        rec.update({k: (v[j].item() if j is not None else None) for k, v in cols.items()})
        out.append(rec)
    return out


def show_tiles(run: Run, **style) -> Figure:
    """The cleaned label map with the tile grid and tile ids."""
    s = render.style(TILES_STYLE, style)
    tiles = tile_summary(run)
    h, w = run.geometry.shape_2x
    step = max(1, max(h, w) // int(s.max_px))
    img = render.colorize(run.labels[::step, ::step], run.keys)
    fig, ax = plt.subplots(figsize=(s.fig_w, s.fig_w * h / w))
    ax.imshow(img, interpolation="nearest", extent=(0, w, h, 0))
    for t in tiles:
        ax.add_patch(plt.Rectangle((t["col0"], t["row0"]), t["width"], t["height"], fill=False,
                                   edgecolor=s.line_color, linewidth=0.5))
        ax.text(t["col0"] + 4, t["row0"] + 4, str(t["id"]), color=s.line_color, fontsize=s.label_pt,
                va="top", ha="left")
    ax.set_title(f"{len(tiles)} tiles", fontsize=s.title_pt)
    fig.tight_layout()
    return fig


def show_tile(run: Run, tile_id: int, **style) -> Figure:
    """Raw labels, cleaned labels and probability of one tile."""
    s = render.style(TILE_STYLE, style)
    tiles = {t["id"]: t for t in tile_summary(run)}
    if tile_id not in tiles:
        raise ValueError(f"no tile {tile_id}; tile ids: {min(tiles)} to {max(tiles)}")
    t = tiles[tile_id]
    sl = (slice(t["row0"], t["row0"] + t["height"]), slice(t["col0"], t["col0"] + t["width"]))
    raw = run.raw_labels[sl]
    cmap = plt.get_cmap("tab20")
    raw_rgb = np.ones(raw.shape + (3,))
    raw_rgb[raw == -1] = plt.matplotlib.colors.to_rgb(s.noise_color)
    for lab in np.unique(raw[raw >= 0]):
        raw_rgb[raw == lab] = cmap(int(lab) % 20)[:3]
    fig, axes = plt.subplots(1, 3, figsize=(3 * s.panel_w, s.panel_h), squeeze=False)
    axes[0, 0].imshow(raw_rgb, interpolation="nearest")
    axes[0, 0].set_title(f"tile {tile_id}: raw labels", fontsize=s.title_pt)
    axes[0, 1].imshow(render.colorize(run.labels[sl], run.keys), interpolation="nearest")
    axes[0, 1].set_title("cleaned labels", fontsize=s.title_pt)
    im = axes[0, 2].imshow(run.probabilities[sl], cmap=s.prob_cmap, vmin=0, vmax=1, interpolation="nearest")
    axes[0, 2].set_title("probability", fontsize=s.title_pt)
    fig.colorbar(im, ax=axes[0, 2], fraction=0.046)
    fig.tight_layout()
    return fig
