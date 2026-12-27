"""Fig 1: the five-step workflow from the jet-RGB export to the named phases."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Patch  # noqa: E402

from . import constants as C  # noqa: E402
from . import numbers as N  # noqa: E402
from . import render  # noqa: E402
from .io import DataPaths, Run, find_png, require  # noqa: E402

N.register({
    "workflow.n_clusters_before_pyx": N.Spec("int"),
    "workflow.n_phases_final": N.Spec("int"),
})

SPLIT_NODE = "pyx"
FIG_NAME = "fig1_workflow"
DENOISE_ELEMENT = C.FIG1_ELEMENT
SCALAR_PERCENTILE = 99.5

N_PANELS = 5
MASKED_GREY = 0.95
ARROW_STYLE = "->,head_width=2.5,head_length=4"
STYLE: dict[str, object] = {
    "fig_w": 17 / 2.54,                 # inches; panel width follows from it
    "margin": 0.06, "gap": 0.20,        # inches
    "title_h": 0.22, "note_h": 0.16, "legend_h": 0.44,     # inches
    "title_pt": 6.5, "note_pt": 5.5, "legend_pt": 5.5,
    "arrow_lw": 1.1,
    "legend_ncol": 5,
}
SAVE_KW: dict = {}
SAVE_RC: dict = {}                  # rc params while saving; this figure needs none
NOTE_TEXT = "colormap inversion: only for false-colour exports"
TITLES = ("(a) Jet RGB input", "(b) Inverted scalar", "(c) Mask + denoise")


@dataclass(frozen=True, eq=False)
class Result:
    numbers: dict
    imgs: tuple[np.ndarray, ...]                # the five panels, (a) to (e)
    n_clusters: int                             # clusters before the pyroxene split
    legend: tuple[tuple[str, tuple | str], ...]  # (display name, colour), legend order


def _jet_thumb(eds: Path, trim: int) -> np.ndarray:
    import imageio.v3 as iio

    rgb = iio.imread(find_png(eds, C.FIG1_ELEMENT))[trim:, :, :3]
    return rgb[::C.FIG1_PNG_STRIDE, ::C.FIG1_PNG_STRIDE]


def _on_grey(labels: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Pixels outside the mask take the figure background grey."""
    rgb[labels == -1] = MASKED_GREY
    return rgb


def _panels(run: Run, eds: Path) -> tuple[list[np.ndarray], int]:
    s = C.FIG1_H5_STRIDE
    raw = run.raw_channel(C.FIG1_ELEMENT)[::s, ::s]
    pos = raw[raw > 0]
    vmax = float(np.percentile(pos, SCALAR_PERCENTILE)) if pos.size else 1.0
    scalar = np.repeat(np.clip(raw / vmax, 0, 1)[:, :, None], 3, axis=2)

    ca = run.channel(DENOISE_ELEMENT)[::s, ::s]
    gray = np.where(run.mask[::s, ::s], np.clip(ca / vmax, 0, 1), MASKED_GREY)
    denoised = np.repeat(gray[:, :, None], 3, axis=2)

    pre_full = run.labels_before(SPLIT_NODE)
    n_clusters = int(np.unique(pre_full[pre_full >= 0]).size)    # counted before the thumbnail stride
    pre = pre_full[::s, ::s]
    final = run.labels[::s, ::s]
    imgs = [_jet_thumb(eds, run.geometry.header_trim_px), scalar, denoised,
            _on_grey(pre, render.colorize(pre, run.keys_before(SPLIT_NODE))),
            _on_grey(final, render.colorize(final, run.keys))]
    return imgs, n_clusters


def _legend_entries(run: Run) -> list[tuple[str, tuple | str]]:
    """Every final key as (display name, colour), by descending thumbnail count; absent keys last."""
    s = C.FIG1_H5_STRIDE
    thumb = run.labels[::s, ::s]
    n = {lab: int((thumb == lab).sum()) for lab in run.keys}
    order = sorted(run.keys, key=lambda lab: -n[lab])      # stable: ties keep label order
    return [(C.DISPLAY_NAMES.get(run.keys[lab], run.keys[lab]),
             C.PALETTE.get(run.keys[lab], C.PALETTE_FALLBACK_COLOR)) for lab in order]


def figure_workflow(result: Result, **style):
    """Fig 1 as a Figure; style overrides any key of STYLE."""
    s = render.style(STYLE, style)
    panel_w = (s.fig_w - 2 * s.margin - (N_PANELS - 1) * s.gap) / N_PANELS
    imgs = result.imgs
    h, w = imgs[1].shape[:2]
    panel_h = panel_w * h / w
    fig_h = s.margin + s.title_h + panel_h + s.note_h + s.legend_h + s.margin
    fig = plt.figure(figsize=(s.fig_w, fig_h), facecolor="white")
    titles = [*TITLES, f"(d) {result.n_clusters} clusters", "(e) Named phases"]
    y0 = s.margin + s.legend_h + s.note_h
    for i, (img, title) in enumerate(zip(imgs, titles)):
        x0 = s.margin + i * (panel_w + s.gap)
        ax = fig.add_axes([x0 / s.fig_w, y0 / fig_h, panel_w / s.fig_w, panel_h / fig_h])
        ax.imshow(img, interpolation="nearest", aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=s.title_pt, fontweight="bold")
        if i < N_PANELS - 1:
            mid = y0 + panel_h / 2
            xa, xb = x0 + panel_w, x0 + panel_w + s.gap
            fig.add_artist(FancyArrowPatch((xa / s.fig_w, mid / fig_h), (xb / s.fig_w, mid / fig_h),
                                           transform=fig.transFigure, arrowstyle=ARROW_STYLE,
                                           color=C.FIG1_ARROW_COLOR, linewidth=s.arrow_lw))
    fig.text((s.margin + panel_w) / s.fig_w, (s.margin + s.legend_h + s.note_h / 2) / fig_h, NOTE_TEXT,
             fontsize=s.note_pt, style="italic", color=C.FIG1_NOTE_COLOR, ha="left", va="center")
    handles = [Patch(color=c, label=name) for name, c in result.legend]
    fig.legend(handles=handles, loc="lower center", ncol=s.legend_ncol, fontsize=s.legend_pt, frameon=False,
               bbox_to_anchor=(0.5, s.margin / fig_h))
    return fig


def analyze(run: Run, data: DataPaths) -> Result:
    eds = require(data.eds_dir, "elemental PNG directory", "data --from PATH")
    imgs, n_clusters = _panels(run, eds)
    numbers = {"n_clusters_before_pyx": n_clusters,
               "n_phases_final": sum(1 for lab in run.counts if lab >= 0)}
    return Result(numbers=numbers, imgs=tuple(imgs), n_clusters=n_clusters,
                  legend=tuple(_legend_entries(run)))


def run(run: Run, out: Path, data: DataPaths) -> dict:
    result = analyze(run, data)
    figs = Path(out) / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    render.save(figure_workflow(result), figs / FIG_NAME, rc=SAVE_RC, **SAVE_KW)
    return result.numbers
