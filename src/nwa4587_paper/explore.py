"""Helpers for the reproduction notebooks: crops, channels, PCA and tiles.

A notebook cell calls one function here. Every function takes an open `io.Run`.
A file from an older karak that lacks a group raises `io.MissingInput` naming it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from . import constants as C
from . import render
from .io import DataPaths, MissingInput, Run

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
    return _clip(run.geometry.shape_2x, window)


def _clip(shape: tuple[int, int], window: Window | str | None) -> tuple[slice, slice]:
    h, w = shape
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

    cube = run.cube("normalized")
    n_used = int(run.attr("clusters", "n_pca_components_used"))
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
    t = run.node("clusters/tiled")
    min_px = resolve_min_tile_pixels(int(run.flow_param("hdb", "min_tile_pixels")),
                                     int(run.flow_param("hdb", "min_cluster_size")))
    grid = compute_tile_grid(run.mineral_indices, run.geometry.shape_2x,
                             int(run.flow_param("hdb", "tile_size")), min_px, log=False)
    ids = run.node("clusters/tiled/tile_ids")[:]
    cols = {k: run.node(f"clusters/tiled/tile_{k}")[:] for k in ("n_clusters", "n_noise", "n_new_phases")}
    if "tile_deferred" in t:     # karak before 2026-10-07 did not store it
        cols["deferred"] = t["tile_deferred"][:]
    where = {int(i): j for j, i in enumerate(ids)}
    out = []
    for g in grid:
        j = where.get(g.tile_id)
        rec = {"id": int(g.tile_id), "row0": int(g.row_start), "col0": int(g.col_start),
               "height": int(g.row_end - g.row_start), "width": int(g.col_end - g.col_start),
               "n_pixels": int(len(g.pixel_indices))}
        rec.update({k: (cols[k][j].item() if k in cols and j is not None else None)
                    for k in ("n_clusters", "n_noise", "n_new_phases", "deferred")})
        out.append(rec)
    return out


def noise_share(run: Run) -> dict:
    """Noise pixels and their share of the mineral pixels, before and after the cleanup.

    The raw HDBSCAN labels mark noise as -1 and the cleaned labels mark it as -1 too. Both
    maps are read inside the mask, where -2 (outside the mask) does not occur.
    """
    n = int(run.mask.sum())
    raw = int((run.raw_labels[run.mask] == -1).sum())
    clean = int((run.labels[run.mask] == -1).sum())
    return {"noise pixels, raw labels": raw, "noise pixels, cleaned labels": clean,
            "raw share (%)": 100.0 * raw / n if n else 0.0,
            "cleaned share (%)": 100.0 * clean / n if n else 0.0}


def normalization_table(run: Run) -> dict[str, dict]:
    """Per channel: denoised mean and std, the means and stds karak stored, and the normalized mean and std."""
    dn = channel_stats(run, "denoised")
    norm = channel_stats(run, "normalized")
    means, stds = run.node("normalized/means")[:], run.node("normalized/stds")[:]
    return {el: {"denoised mean": dn[el]["mean"], "stored mean": float(means[k]),
                 "denoised std": dn[el]["std"], "stored std": float(stds[k]),
                 "normalized mean": norm[el]["mean"], "normalized std": norm[el]["std"]}
            for k, el in enumerate(run.element_order)}


def show_tiles(run: Run, **style) -> Figure:
    """The cleaned label map with the tile grid and tile ids."""
    s = render.style(TILES_STYLE, style)
    tiles = tile_summary(run)
    h, w = run.geometry.shape_2x
    view, _ = _thin(run.labels, int(s.max_px))
    img = render.colorize(view, run.keys)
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
    raw_rgb[raw == -1] = to_rgb(s.noise_color)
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


# ----- splits -----
SPLIT_STYLE: dict[str, object] = {"panel_w": 3.2, "panel_h": 3.2, "bins": 60, "line_color": "crimson",
                                  "hist_color": "0.45", "title_pt": 8, "tick_pt": 6}
PHASE_STYLE: dict[str, object] = {"panel_w": 3.6, "panel_h": 3.2, "bar_color": "0.45", "err_color": "black",
                                  "title_pt": 8, "tick_pt": 6, "xlabel_rotation": 60}
N_REGIONS = 5


@dataclass
class SplitView:
    node_id: str
    kind: str                      # split_threshold | split_gmm | split_hires
    params: dict
    record: dict
    before: np.ndarray             # working-resolution labels before the split
    after: np.ndarray              # working-resolution labels after the split
    moved: np.ndarray              # bool, pixels whose label changed
    features: dict[str, np.ndarray] = field(default_factory=dict)   # values at the parent pixels
    keys: dict[int, str] = field(default_factory=dict)              # phase keys for before and after


def _split_params(run: Run, node_id: str) -> dict:
    for node in run.flow["nodes"]:
        if node["id"] == node_id:
            return dict(node["params"])
    return {}


def _feature_tokens(kind: str, params: dict) -> list[str]:
    from karak.stages.params_text import parse_csv, parse_rule

    if kind == "split_threshold":
        seen: list[str] = []
        for channel, _, _ in parse_rule(params["rule"], "rule"):
            if channel not in seen:
                seen.append(channel)
        return seen
    if kind == "split_gmm":
        return parse_csv(params["features"])
    return [params["feature"].strip()]


def _need_element(run: Run, name: str) -> None:
    if name not in run.element_order:
        raise MissingInput(f"channel '{name}' is not in the denoised cube of {run.f.filename}; "
                           f"channels: {', '.join(run.element_order)}")


def _feature_at(run: Run, token: str, where: np.ndarray) -> np.ndarray:
    """One split feature (channel, BSE or A/(A+B)) of the denoised cube at the pixels of `where`."""
    from karak.clustering.features import parse_feature

    kind, args = parse_feature(token)
    rr, cc = np.nonzero(where)
    if rr.size == 0:
        return np.empty(0, np.float32)
    rs = slice(int(rr.min()), int(rr.max()) + 1)

    def channel(name: str) -> np.ndarray:
        _need_element(run, name)
        return run.cube("denoised", (rs, slice(None)), [name])[rr - rs.start, cc, 0].astype(np.float64)

    if kind == "bse":
        return run.bse[rr, cc].astype(np.float32)
    if kind == "channel":
        return channel(args[0]).astype(np.float32)
    a, b = channel(args[0]), channel(args[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a / (a + b)).astype(np.float32)


def _hires_features(run: Run, token: str, parent2x: np.ndarray, data: DataPaths) -> np.ndarray:
    """The hires feature at the 1x pixels inside the parent region, read from the raw PNGs."""
    from karak.clustering.features import parse_feature

    from .io import load_channel_1x

    kind, args = parse_feature(token)
    trim = run.geometry.header_trim_px
    r = run.geometry.ratio
    chans = [load_channel_1x(data.eds_dir, e, trim) for e in args]
    h, w = chans[0].shape
    up = np.repeat(np.repeat(parent2x, r, 0), r, 1)
    hh, ww = min(h, up.shape[0]), min(w, up.shape[1])
    sel = up[:hh, :ww]
    vals = [c[:hh, :ww][sel].astype(np.float64) for c in chans]
    if kind == "ratio":
        with np.errstate(divide="ignore", invalid="ignore"):
            return (vals[0] / (vals[0] + vals[1])).astype(np.float32)
    return vals[0].astype(np.float32)


def split_view(run: Run, node_id: str, data: DataPaths | None = None) -> SplitView:
    """Before and after label maps of one split node and the feature values it used.

    The features are read at the parent phase's pixels, one channel at a time. A
    split_hires node has features only when the raw PNGs are present in `data`.
    """
    rec = run.split_record(node_id)
    kind = rec["stage"]
    params = _split_params(run, node_id)
    ids = run.split_node_ids
    i = ids.index(node_id)
    before = run.labels_before(node_id)
    after = run.labels if i == len(ids) - 1 else run.labels_before(ids[i + 1])
    parents = [int(p) for p in rec.get("parents", [rec["parent"]])]
    where = np.isin(before, parents)
    features: dict[str, np.ndarray] = {}
    if params:
        for token in _feature_tokens(kind, params):
            if kind == "split_hires":
                if data is not None and data.eds_dir is not None and Path(data.eds_dir).is_dir():
                    features[token] = _hires_features(run, token, where, data)
            else:
                features[token] = _feature_at(run, token, where)
    return SplitView(node_id=node_id, kind=kind, params=params, record=rec, before=before, after=after,
                     moved=before != after, features=features, keys=run.keys_before(node_id))


def _marks(view: SplitView, token: str) -> list[float]:
    """The recorded threshold values or component means to draw on one feature histogram."""
    if view.kind == "split_threshold":
        from karak.stages.params_text import parse_rule

        return [v for ch, _, v in parse_rule(view.params["rule"], "rule") if ch == token]
    means = view.record.get("component_means", {})
    return [float(m[token]) for m in means.values() if token in m]


def show_split(view: SplitView, window: Window | str | None = None, **style) -> Figure:
    """Before and after maps of a split and a histogram per feature with the recorded marks."""
    s = render.style(SPLIT_STYLE, style)
    rs, cs = _clip(view.before.shape, window)
    feats = list(view.features.items())
    n = 2 + len(feats)
    fig, axes = plt.subplots(1, n, figsize=(s.panel_w * n, s.panel_h), squeeze=False)
    for ax, img, title in ((axes[0, 0], view.before, "before"), (axes[0, 1], view.after, "after")):
        ax.imshow(render.colorize(img[rs, cs], view.keys), interpolation="nearest")
        ax.set_title(f"{view.node_id}: {title}", fontsize=s.title_pt)
        ax.tick_params(labelsize=s.tick_pt)
    for ax, (token, vals) in zip(axes[0, 2:], feats):
        v = vals[np.isfinite(vals)]
        if v.size:
            ax.hist(v, bins=int(s.bins), color=s.hist_color)
        for x in _marks(view, token):
            ax.axvline(x, color=s.line_color, linewidth=1)
        ax.set_title(token, fontsize=s.title_pt)
        ax.tick_params(labelsize=s.tick_pt)
    fig.tight_layout()
    return fig


# ----- phases -----
def phase_summary(run: Run, key: str) -> dict:
    """Pixels, share of the mineral pixels, mean and std per element and the largest regions of one phase.

    Regions are 4-connected. Each is (row0, col0, height, width, n_pixels). A phase with no
    pixels gives a count of 0 and empty mean, std and regions.
    """
    from scipy import ndimage

    label = run.phase(key)
    n = int(run.counts.get(label, 0))
    out = {"label": label, "name": run.names[label], "n_pixels": n,
           "pct_of_mineral": 0.0, "mean": {}, "std": {}, "regions": []}
    if n == 0:
        return out
    out["pct_of_mineral"] = 100.0 * n / run.n_mineral_pixels
    where = run.labels == label
    rr, cc = np.nonzero(where)
    rs = slice(int(rr.min()), int(rr.max()) + 1)
    run._need_group("denoised")
    px = run.node("denoised/cube")[rs, :, :][rr - rs.start, cc, :]   # one read decompresses each chunk once
    for i, el in enumerate(run.element_order):
        out["mean"][el] = float(px[:, i].mean(dtype=np.float64))
        out["std"][el] = float(px[:, i].std(dtype=np.float64))
    del px
    lab, count = ndimage.label(where)
    sizes = np.bincount(lab.ravel(), minlength=count + 1)[1:]
    boxes = ndimage.find_objects(lab)
    order = sorted(range(count), key=lambda i: (-int(sizes[i]), boxes[i][0].start, boxes[i][1].start))
    for i in order[:N_REGIONS]:
        r, c = boxes[i]
        out["regions"].append((int(r.start), int(c.start), int(r.stop - r.start), int(c.stop - c.start),
                               int(sizes[i])))
    return out


def show_phase(run: Run, key: str, window: Window | str | None = None, **style) -> Figure:
    """The phase in its colour over the BSE image and its mean spectrum."""
    s = render.style(PHASE_STYLE, style)
    summ = phase_summary(run, key)
    rs, cs = crop(run, window)
    img = render.bse_gray(run.bse[rs, cs])
    hit = run.labels[rs, cs] == summ["label"]
    img[hit] = to_rgb(C.PALETTE.get(key, C.PALETTE_FALLBACK_COLOR))
    fig, axes = plt.subplots(1, 2, figsize=(2 * s.panel_w, s.panel_h), squeeze=False)
    axes[0, 0].imshow(img, interpolation="nearest")
    axes[0, 0].set_title(f"{key} ({summ['n_pixels']} px)", fontsize=s.title_pt)
    axes[0, 0].tick_params(labelsize=s.tick_pt)
    ax = axes[0, 1]
    if summ["mean"]:
        els = list(summ["mean"])
        ax.bar(range(len(els)), [summ["mean"][e] for e in els], yerr=[summ["std"][e] for e in els],
               color=s.bar_color, ecolor=s.err_color)
        ax.set_xticks(range(len(els)))
        ax.set_xticklabels(els, rotation=s.xlabel_rotation, ha="right")
    else:
        ax.text(0.5, 0.5, "no pixels", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("mean spectrum", fontsize=s.title_pt)
    ax.tick_params(labelsize=s.tick_pt)
    fig.tight_layout()
    return fig


def abundance_table(run: Run) -> list[dict]:
    """Table 2 rows: phases with pixels, largest first."""
    from . import tables

    return tables.table2_rows(run)


# ----- crop reruns -----
def rerun_denoise(run: Run, window: Window | str, **params) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw crop, stored denoised crop and the crop denoised again with the flow's `dn` settings.

    `params` replaces any DenoiseConfig field. The filter sees only the crop, so pixels near
    the crop edge can differ from the stored full-image result.
    """
    import dataclasses

    from karak.core_params import DenoiseConfig
    from karak.preprocessing.denoise import denoise_cube

    fields = [f.name for f in dataclasses.fields(DenoiseConfig)]
    bad = [k for k in params if k not in fields]
    if bad:
        raise TypeError(f"unknown denoise parameter '{bad[0]}'; valid parameters: {', '.join(fields)}")
    cfg = DenoiseConfig(**{**{k: run.flow_param("dn", k) for k in fields if k not in params}, **params})
    rs, cs = crop(run, window)
    order = list(run.element_order)
    raw = run.cube("raw", (rs, cs), order)
    stored = run.cube("denoised", (rs, cs))
    new = np.asarray(denoise_cube(raw, run.mask[rs, cs], cfg, workers=1), np.float32)
    return raw, stored, new


def rerun_split(run: Run, node_id: str, window: Window | str, **params) -> tuple[np.ndarray, np.ndarray]:
    """Stored after-map crop and the crop split again by the flow's threshold rule.

    `params` may replace `rule` or `target_phase`. karak numbers the new label from the crop
    maximum, so it is mapped to the child label in the split record before the comparison.
    """
    from karak.clustering.refinement import threshold_split
    from karak.stages.params_text import parse_rule

    rec = run.split_record(node_id)
    if rec["stage"] != "split_threshold":
        raise ValueError(f"node '{node_id}' is a {rec['stage']} node; only split_threshold nodes can be rerun")
    bad = [k for k in params if k not in ("rule", "target_phase")]
    if bad:
        raise TypeError(f"unknown split parameter '{bad[0]}'; valid parameters: rule, target_phase")
    flow = _split_params(run, node_id)
    rule = params.get("rule", flow["rule"])
    target = int(params.get("target_phase", flow["target_phase"]))
    rs, cs = crop(run, window)
    ids = run.split_node_ids
    i = ids.index(node_id)
    before = run.labels_before(node_id)[rs, cs]
    stored = (run.labels if i == len(ids) - 1 else run.labels_before(ids[i + 1]))[rs, cs]
    rr, cc = np.nonzero(run.mask[rs, cs])
    cube = run.cube("denoised", (rs, cs))
    flat, new_label, _ = threshold_split(before[rr, cc].astype(np.int32), cube, np.stack([rr, cc], 1),
                                         list(run.element_order), target, parse_rule(rule, "rule"))
    new = before.copy()
    if new_label >= 0:
        child = int(rec["new_labels"][0])
        new[rr[flat == new_label], cc[flat == new_label]] = child
    return stored, new


# ----- maps, scree, loadings and the phase map -----
MAPS_STYLE: dict[str, object] = {"panel_w": 4.0, "panel_h": 4.0, "cols": 3, "cmap": "viridis", "max_px": 1500,
                                 "colorbar": True, "title_pt": 8, "tick_pt": 6}
SCREE_STYLE: dict[str, object] = {"fig_w": 5.0, "fig_h": 3.0, "bar_color": "0.55", "used_color": "0.25",
                                  "line_color": "crimson", "title_pt": 8, "tick_pt": 6}
LOADINGS_STYLE: dict[str, object] = {"fig_w": 6.5, "row_h": 0.35, "cmap": "coolwarm", "title_pt": 8,
                                     "tick_pt": 6}
PHASE_MAP_STYLE: dict[str, object] = {"fig_w": 6.5, "max_px": 1500, "legend_pt": 6, "legend_ncol": 1,
                                      "title_pt": 8, "tick_pt": 6}


def _thin(img: np.ndarray, max_px: int) -> tuple[np.ndarray, int]:
    """Every n-th row and column so that no side exceeds max_px; n is returned too."""
    step = max(1, -(-max(img.shape[:2]) // int(max_px)))
    return img[::step, ::step], step


def show_maps(maps: dict[str, np.ndarray], window: Window | str | None = None, **style) -> Figure:
    """One panel per 2-D map (BSE, a mask, a score or probability map), cropped and thinned.

    A string window needs the working (2x) image size, so it applies to maps of that size.
    Colour limits are the 1st and 99th percentile of each thinned panel; a bool map is drawn 0 to 1.
    """
    s = render.style(MAPS_STYLE, style)
    n = len(maps)
    cols = min(int(s.cols), n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(s.panel_w * cols, s.panel_h * rows), squeeze=False)
    items = list(maps.items())
    for i, ax in enumerate(axes.ravel()):
        if i >= n:
            ax.axis("off")
            continue
        title, img = items[i]
        rs, cs = _clip(img.shape[:2], window)
        view, step = _thin(np.asarray(img)[rs, cs], int(s.max_px))
        if view.dtype == bool:
            lo, hi, view = 0.0, 1.0, view.astype(np.float32)
        else:
            lo, hi = (np.nanpercentile(view, [1, 99]) if np.isfinite(view).any() else (0.0, 1.0))
        im = ax.imshow(view, cmap=s.cmap, vmin=lo, vmax=hi, interpolation="nearest",
                       extent=(cs.start, cs.stop, rs.stop, rs.start))
        ax.set_title(title, fontsize=s.title_pt)
        _ticks(ax, s.tick_pt)
        if s.colorbar:
            fig.colorbar(im, ax=ax, fraction=0.046).ax.tick_params(labelsize=s.tick_pt)
    fig.tight_layout()
    return fig


def show_scree(pca: PCAResult, **style) -> Figure:
    """Explained variance per component and its running sum; darker bars are the components used."""
    s = render.style(SCREE_STYLE, style)
    v = pca.variance_ratio
    x = np.arange(1, v.size + 1)
    fig, ax = plt.subplots(figsize=(s.fig_w, s.fig_h))
    ax.bar(x, v, color=[s.used_color if i < pca.n_used else s.bar_color for i in range(v.size)])
    ax.plot(x, np.cumsum(v), color=s.line_color, marker="o", markersize=2, linewidth=1)
    ax.axvline(pca.n_used + 0.5, color=s.line_color, linestyle="--", linewidth=0.8)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel("component", fontsize=s.tick_pt)
    ax.set_ylabel("explained variance ratio", fontsize=s.tick_pt)
    ax.set_title(f"first {pca.n_used} components used ({100 * np.sum(v[:pca.n_used]):.1f}% of the variance)",
                 fontsize=s.title_pt)
    _ticks(ax, s.tick_pt)
    fig.tight_layout()
    return fig


def show_loadings(pca: PCAResult, **style) -> Figure:
    """Loadings of the components used: one row per component, one column per element."""
    s = render.style(LOADINGS_STYLE, style)
    load = pca.loadings[:pca.n_used]
    lim = float(np.max(np.abs(load))) or 1.0
    fig, ax = plt.subplots(figsize=(s.fig_w, 1.2 + s.row_h * pca.n_used))
    im = ax.imshow(load, cmap=s.cmap, vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(pca.elements)))
    ax.set_xticklabels(pca.elements, rotation=90)
    ax.set_yticks(range(pca.n_used))
    ax.set_yticklabels([f"PC{i + 1}" for i in range(pca.n_used)])
    ax.set_title("PCA loadings", fontsize=s.title_pt)
    _ticks(ax, s.tick_pt)
    fig.colorbar(im, ax=ax, fraction=0.046).ax.tick_params(labelsize=s.tick_pt)
    fig.tight_layout()
    return fig


def show_phase_map(run: Run, window: Window | str | None = None, scale: str = "2x", **style) -> Figure:
    """The named phase map in the canonical palette with a legend of the phases in view.

    scale "2x" draws the cleaned working labels; "1x" draws `Run.labels_1x` (the hires pyroxene
    labels on top, epoxy as unassigned). The window is in working (2x) pixels either way.
    """
    from matplotlib.patches import Patch

    from .io import phase_key

    s = render.style(PHASE_MAP_STYLE, style)
    rs, cs = crop(run, window)
    if scale == "2x":
        labels, keys = run.labels[rs, cs], dict(run.keys)
    elif scale == "1x":
        r = run.geometry.ratio
        full = run.labels_1x
        rs1 = slice(rs.start * r, min(rs.stop * r, full.shape[0]))
        cs1 = slice(cs.start * r, min(cs.stop * r, full.shape[1]))
        labels = full[rs1, cs1]
        keys = {**run.keys, **{k: phase_key(v) for k, v in run.hires_names.items()}}
        rs, cs = rs1, cs1
    else:
        raise ValueError(f"unknown scale '{scale}'; use 2x or 1x")
    view, _ = _thin(labels, int(s.max_px))
    n = np.bincount(labels.ravel().astype(np.int64) + 1)     # legend from every pixel, not the thinned view
    order = [int(v) - 1 for v in sorted(np.flatnonzero(n), key=lambda v: (-n[v], v))]
    fig, ax = plt.subplots(figsize=(s.fig_w, s.fig_w * labels.shape[0] / labels.shape[1]))
    ax.imshow(render.colorize(view, keys), interpolation="nearest", extent=(cs.start, cs.stop, rs.stop, rs.start))
    handles = []
    for lab in order:
        if lab == -1:
            handles.append(Patch(facecolor=to_rgb(C.UNASSIGNED_COLOR), edgecolor="0.5", label="unassigned"))
            continue
        key = keys.get(lab, str(lab))
        handles.append(Patch(facecolor=to_rgb(C.PALETTE.get(key, C.PALETTE_FALLBACK_COLOR)),
                             label=C.DISPLAY_NAMES.get(key, key)))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=s.legend_pt,
              ncol=int(s.legend_ncol), frameon=False)
    ax.set_title(f"phase map ({scale})", fontsize=s.title_pt)
    _ticks(ax, s.tick_pt)
    fig.tight_layout()
    return fig
