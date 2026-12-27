"""Fig 7 and the section 3.4 numbers: the 1x refinement of the pyroxene split."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from . import constants as C  # noqa: E402
from . import numbers as N  # noqa: E402
from . import render  # noqa: E402
from .io import DataPaths, Run, load_bse_1x, load_channel_1x, require  # noqa: E402

N.register({
    "pyroxene.n_pixels_2x": N.Spec("int"),
    "pyroxene.pct_of_mineral_2x": N.Spec("float", tol=0.005, fmt="{:.1f}"),
    "pyroxene.n_pixels_1x.*": N.Spec("int"),
    "pyroxene.pct_1x.*": N.Spec("float", tol=0.05, fmt="{:.1f}"),
    "pyroxene.gmm_mean.*": N.Spec("float", tol=0.0005, fmt="{:.2f}"),
    "pyroxene.ratio_mean.*": N.Spec("float", tol=0.002, fmt="{:.2f}"),
    "pyroxene.n_undefined_1x": N.Spec("int"),
})

SPLIT_NODE = "pyx"
HIGH_KEY = C.FIG5_KARAK_HIGH_KEY      # Augite
LOW_KEY = C.FIG5_KARAK_LOW_KEY        # Pigeonite
CA_ELEMENT, MG_ELEMENT = "Ca", "Mg"
FIG_NAME = "fig7_pyroxene_refinement"

GRID_KW = dict(hspace=0.28, wspace=0.32, top=0.95, bottom=0.08, left=0.08, right=0.97)
UNDIFF_BLEND = (0.5, 0.5)             # weights of (grey, undifferentiated colour) in panel (a)
UNDIFF_LABEL = "Pyroxene (undiff.)"
TITLE_A, TITLE_B = "2x downsample", "1x native resolution"
ALL_LABEL, ALL_COLOR = "All pyroxene", "black"
HIST_BINS = (0.10, 0.75, 110)
HIST_ALPHA, ALL_LINEWIDTH = 0.5, 0.7
KDE_BW = 0.06
KDE_GRID_N = 150
KDE_MG_RANGE, KDE_CA_RANGE = (0.06, 0.36), (0.04, 0.42)
KDE_LEVELS_FRAC = (0.05, 0.95, 5)
KDE_ALPHAS = (0.08, 0.40, 5)
KDE_LINEWIDTH = 0.7
PANEL_LABEL_XY = (-0.06, 1.04)
STYLE: dict[str, object] = {
    "fig_w": 6.693, "fig_h": 5.689,         # inches
    "title_pt": 8, "panel_label_pt": 9, "tick_pt": 6, "label_pt": 7,
}
SAVE_KW: dict = {"bbox_inches": "tight"}
SAVE_RC: dict = {}                  # rc params while saving; this figure needs none


@dataclass(frozen=True, eq=False)
class Result:
    numbers: dict
    bse_2x: np.ndarray              # panel (a): the 2x crop, BSE and labels before the split
    pre_2x: np.ndarray
    parent: int                     # the undifferentiated pyroxene label before the split
    bse_1x: np.ndarray              # panel (b): the 1x crop, BSE, final labels, pyroxene mask
    labels_1x: np.ndarray
    pyx_1x: np.ndarray
    keys: dict[int, str]            # label -> phase key
    ratio_aug: np.ndarray           # panel (c): Ca/(Ca+Mg) per pixel
    ratio_pig: np.ndarray
    ratio_all: np.ndarray
    mg_aug: np.ndarray              # panel (d): the subsampled Mg and Ca intensities
    ca_aug: np.ndarray
    mg_pig: np.ndarray
    ca_pig: np.ndarray


def _ratio(ca: np.ndarray, mg: np.ndarray) -> np.ndarray:
    tot = ca + mg
    return np.divide(ca, tot, out=np.full(ca.shape, np.nan, np.float32), where=tot > 0)


def load_1x(run: Run, data: DataPaths) -> dict:
    """Labels, BSE, Ca and Mg at 1x on a common shape, the class masks, ratios and subsamples."""
    eds = require(data.eds_dir, "elemental PNG directory", "data --from PATH")
    trim = run.geometry.header_trim_px
    labels = run.labels_1x
    bse = load_bse_1x(eds, trim)
    ca = load_channel_1x(eds, CA_ELEMENT, trim)
    mg = load_channel_1x(eds, MG_ELEMENT, trim)
    h = min(a.shape[0] for a in (labels, bse, ca, mg))
    w = min(a.shape[1] for a in (labels, bse, ca, mg))
    labels, bse, ca, mg = (a[:h, :w] for a in (labels, bse, ca, mg))
    aug_mask = labels == run.phase(HIGH_KEY)
    pig_mask = labels == run.phase(LOW_KEY)
    ratio = _ratio(ca, mg)
    ratio_aug = ratio[aug_mask & np.isfinite(ratio)]
    ratio_pig = ratio[pig_mask & np.isfinite(ratio)]
    rng = np.random.default_rng(C.FIG7_SUBSAMPLE_SEED)
    out = {"labels": labels, "bse": bse, "ca": ca, "mg": mg, "aug_mask": aug_mask, "pig_mask": pig_mask,
           "ratio_aug": ratio_aug, "ratio_pig": ratio_pig,
           "ratio_all": np.concatenate([ratio_aug, ratio_pig])}
    for tag, mask in (("aug", aug_mask), ("pig", pig_mask)):    # augite drawn first
        c, m = ca[mask], mg[mask]
        idx = rng.choice(c.size, size=min(C.FIG7_SUBSAMPLE_N, c.size), replace=False)
        out[f"ca_{tag}"], out[f"mg_{tag}"] = c[idx], m[idx]
    return out


def _crops(run: Run, d: dict, crops: tuple[int, int, int, int] | None = None,
           ) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """(1x crop, 2x crop). crops=None uses C.FIG7_CROP_1X clipped to the map, and the pyroxene
    bounding box when that window is empty. An explicit crops window is clipped to the map;
    one that is empty after clipping raises ValueError."""
    h, w = d["labels"].shape
    r0, r1, c0, c1 = C.FIG7_CROP_1X if crops is None else crops
    r0, r1, c0, c1 = max(0, min(r0, h)), max(0, min(r1, h)), max(0, min(c0, w)), max(0, min(c1, w))
    if r1 <= r0 or c1 <= c0:
        if crops is not None:
            raise ValueError(f"crops window {tuple(crops)} is empty on a {h} x {w} map")
        rows, cols = np.nonzero(d["aug_mask"] | d["pig_mask"])
        r0, r1, c0, c1 = int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1
    f = run.geometry.factor
    h2, w2 = run.geometry.shape_2x
    a0, a1, b0, b1 = r0 // f, min(max(r1 // f, r0 // f + 1), h2), c0 // f, min(max(c1 // f, c0 // f + 1), w2)
    return (r0, r1, c0, c1), (a0, a1, b0, b1)


def _kde_contours(ax, mg: np.ndarray, ca: np.ndarray, color) -> None:
    gx = np.linspace(*KDE_MG_RANGE, KDE_GRID_N)
    gy = np.linspace(*KDE_CA_RANGE, KDE_GRID_N)
    xx, yy = np.meshgrid(gx, gy)
    try:
        z = gaussian_kde(np.vstack([mg, ca]), bw_method=KDE_BW)(np.vstack([xx.ravel(), yy.ravel()]))
    except np.linalg.LinAlgError:            # a degenerate (constant) class has no density
        z = None
    if z is not None and z.max() > 0:
        z = z.reshape(xx.shape)
        levels = z.max() * np.linspace(*KDE_LEVELS_FRAC)
        alphas = np.linspace(*KDE_ALPHAS)
        for lo, hi, a in zip(levels, list(levels[1:]) + [z.max() * (1 + 1e-9)], alphas):
            ax.contourf(xx, yy, z, levels=[lo, hi], colors=[color], alpha=a)
        ax.contour(xx, yy, z, levels=levels[1::2], colors=[color], linewidths=KDE_LINEWIDTH)
    ax.plot(mg.mean(), ca.mean(), "+", color="white", markersize=9, markeredgewidth=2.2)
    ax.plot(mg.mean(), ca.mean(), "+", color=color, markersize=8, markeredgewidth=1.2)


def figure_refinement(result: Result, **style):
    """Fig 7 as a Figure; style overrides any key of STYLE."""
    s = render.style(STYLE, style)
    r = result
    col = {HIGH_KEY: to_rgb(C.PALETTE[HIGH_KEY]), LOW_KEY: to_rgb(C.PALETTE[LOW_KEY])}
    fig, axes = plt.subplots(2, 2, figsize=(s.fig_w, s.fig_h), gridspec_kw=GRID_KW)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) the 2x label image before the pyroxene split
    img = render.bse_gray(r.bse_2x)
    m = r.pre_2x == r.parent
    wg, wc = UNDIFF_BLEND
    img[m] = wg * img[m] + wc * np.array(to_rgb(C.PYROXENE_UNDIFF_COLOR))
    ax_a.imshow(img, interpolation="nearest")
    ax_a.set_title(TITLE_A, fontsize=s.title_pt, fontweight="bold")
    ax_a.legend(handles=[Patch(color=C.PYROXENE_UNDIFF_COLOR, label=UNDIFF_LABEL)],
                fontsize=s.tick_pt, loc="lower right", framealpha=0.9)

    # (b) the 1x crop with Augite and Pigeonite
    img = render.bse_gray(r.bse_1x)
    m = r.pyx_1x
    img[m] = (1 - C.OVERLAY_ALPHA) * img[m] + C.OVERLAY_ALPHA * render.colorize(r.labels_1x, r.keys)[m]
    ax_b.imshow(img, interpolation="nearest")
    ax_b.set_title(TITLE_B, fontsize=s.title_pt, fontweight="bold")
    ax_b.legend(handles=[Patch(color=col[k], label=C.DISPLAY_NAMES[k]) for k in (HIGH_KEY, LOW_KEY)],
                fontsize=s.tick_pt, loc="lower right", framealpha=0.9)
    for ax in (ax_a, ax_b):
        ax.set_xticks([])
        ax.set_yticks([])

    # (c) per-pixel Ca/(Ca+Mg)
    bins = np.linspace(*HIST_BINS)
    for k, ratio in ((LOW_KEY, r.ratio_pig), (HIGH_KEY, r.ratio_aug)):
        ax_c.hist(ratio, bins=bins, density=True, color=col[k], alpha=HIST_ALPHA, label=C.DISPLAY_NAMES[k])
    ax_c.hist(r.ratio_all, bins=bins, density=True, histtype="step", color=ALL_COLOR,
              linewidth=ALL_LINEWIDTH, label=ALL_LABEL)
    for k, ratio in ((LOW_KEY, r.ratio_pig), (HIGH_KEY, r.ratio_aug)):
        ax_c.axvline(float(ratio.mean()), color=col[k], linestyle="--", linewidth=ALL_LINEWIDTH)
    ax_c.set_xlabel("Ca / (Ca + Mg)", fontsize=s.label_pt)
    ax_c.set_ylabel("Density", fontsize=s.label_pt)
    ax_c.legend(fontsize=s.tick_pt, frameon=False)
    ax_c.spines[["top", "right"]].set_visible(False)

    # (d) Mg-Ca density
    for k, mg, ca in ((LOW_KEY, r.mg_pig, r.ca_pig), (HIGH_KEY, r.mg_aug, r.ca_aug)):
        _kde_contours(ax_d, mg, ca, col[k])
    ax_d.set_xlim(*KDE_MG_RANGE)
    ax_d.set_ylim(*KDE_CA_RANGE)
    ax_d.set_xlabel("Mg intensity", fontsize=s.label_pt)
    ax_d.set_ylabel("Ca intensity", fontsize=s.label_pt)
    ax_d.spines[["top", "right"]].set_visible(False)

    for ax, tag in zip((ax_a, ax_b, ax_c, ax_d), "abcd"):
        ax.text(*PANEL_LABEL_XY, f"({tag})", transform=ax.transAxes, fontsize=s.panel_label_pt,
                fontweight="bold", va="bottom")
        ax.tick_params(labelsize=s.tick_pt)
    return fig


def analyze(run: Run, data: DataPaths, *, crops: tuple[int, int, int, int] | None = None) -> Result:
    """crops: the 1x window (r0, r1, c0, c1) of panels (a) and (b); the 2x window follows from it.
    None keeps today's window (C.FIG7_CROP_1X, else the pyroxene bounding box)."""
    require(data.eds_dir, "elemental PNG directory", "data --from PATH")
    d = load_1x(run, data)
    rec = run.split_record(SPLIT_NODE)
    (r0, r1, c0, c1), (a0, a1, b0, b1) = _crops(run, d, crops)
    labs = {HIGH_KEY: run.phase(HIGH_KEY), LOW_KEY: run.phase(LOW_KEY)}
    n2 = sum(run.counts[lab] for lab in labs.values())
    n1 = {k: int(rec["n_pixels_hires"][str(lab)]) for k, lab in labs.items()}
    numbers = {
        "n_pixels_2x": int(n2),
        "pct_of_mineral_2x": 100.0 * n2 / run.n_mineral_pixels,
        "n_pixels_1x": n1,
        "pct_1x": {k: 100.0 * n / sum(n1.values()) for k, n in n1.items()},
        "gmm_mean": {k: float(next(iter(rec["component_means"][str(lab)].values())))
                     for k, lab in labs.items()},
        "ratio_mean": {HIGH_KEY: float(d["ratio_aug"].mean()), LOW_KEY: float(d["ratio_pig"].mean())},
        "n_undefined_1x": int(rec["n_undefined"]),
    }
    # crops are copies, so the Result does not hold the full maps
    return Result(numbers=numbers,
                  bse_2x=run.bse[a0:a1, b0:b1].copy(),
                  pre_2x=run.labels_before(SPLIT_NODE)[a0:a1, b0:b1].copy(),
                  parent=int(rec["parent"]),
                  bse_1x=d["bse"][r0:r1, c0:c1].copy(), labels_1x=d["labels"][r0:r1, c0:c1].copy(),
                  pyx_1x=(d["aug_mask"] | d["pig_mask"])[r0:r1, c0:c1].copy(), keys=dict(run.keys),
                  ratio_aug=d["ratio_aug"], ratio_pig=d["ratio_pig"], ratio_all=d["ratio_all"],
                  mg_aug=d["mg_aug"], ca_aug=d["ca_aug"], mg_pig=d["mg_pig"], ca_pig=d["ca_pig"])


def run(run: Run, out: Path, data: DataPaths) -> dict:
    result = analyze(run, data)
    figs = Path(out) / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    render.save(figure_refinement(result), figs / FIG_NAME, rc=SAVE_RC, **SAVE_KW)
    return result.numbers
