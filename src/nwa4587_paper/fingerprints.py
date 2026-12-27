"""Fig 2: mean elemental intensity (with standard deviation) per phase."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

from . import constants as C  # noqa: E402
from . import numbers as N  # noqa: E402
from . import render  # noqa: E402
from .io import DataPaths, Run  # noqa: E402

N.register({
    "fingerprints.element_order": N.Spec("str"),
    "fingerprints.phases.*.n_pixels": N.Spec("int"),
    "fingerprints.phases.*.area_pct": N.Spec("float", tol=0.0005, fmt="{:.2f}"),
    "fingerprints.phases.*.mean.*": N.Spec("float", tol=0.002, fmt="{:.3f}"),
    "fingerprints.phases.*.std.*": N.Spec("float", tol=0.002, fmt="{:.3f}"),
})

Y_TICK_STEP = 0.25
Y_HEADROOM = 1.08
STYLE: dict[str, object] = {
    "fig_w": 17 / 2.54,             # inches
    "n_cols": 3,
    "row_h": 1.30,                  # inches per row of panels
    "margin_bottom": 0.60,          # inches
    "bar_width": 0.70,
    "title_pt": 7, "tick_pt": 6,
    "xlabel_rotation": 50,
}
SAVE_KW: dict = {"bbox_inches": "tight", "pad_inches": 0.04}
SAVE_RC: dict = {}                  # rc params while saving; this figure needs none


@dataclass(frozen=True, eq=False)
class Result:
    numbers: dict
    fps: dict[int, dict]            # label -> mean, std, n_pixels, area_pct (compute())
    order: list[str]                # elements in plotting order
    elements: list[str]             # elements in cube order, the index of mean and std
    keys: dict[int, str]            # label -> phase key


def compute(run: Run) -> dict[int, dict]:
    """Per label mean, std, n_pixels and area_pct (over all mineral pixels), excluded keys removed."""
    from karak.identification.fingerprint import compute_fingerprints

    cube = run.node("denoised/cube")[:]
    res = compute_fingerprints(cube, run.cleaned_labels_flat, run.mineral_indices,
                               run.element_order, accumulate="float32")
    drop = {run.phase(k) for k in C.FINGERPRINT_EXCLUDED_KEYS if run.has(k)}
    total = run.n_mineral_pixels
    out = {}
    for lab, fp in res["fingerprints"].items():
        if lab < 0 or lab in drop or lab not in run.keys or fp["n_pixels"] <= 0:
            continue
        out[int(lab)] = {"mean": np.asarray(fp["mean"], float), "std": np.asarray(fp["std"], float),
                         "n_pixels": int(fp["n_pixels"]), "area_pct": 100.0 * fp["n_pixels"] / total}
    return out


def element_order(fps: dict[int, dict], elements: list[str]) -> list[str]:
    """Elements by descending variance of the per-phase means; ties keep cube order."""
    means = np.array([fp["mean"] for fp in fps.values()])
    order = np.argsort(-np.var(means, axis=0), kind="stable")
    return [elements[i] for i in order]


def _pct_text(pct: float) -> str:
    if pct >= 1:
        return f"{pct:.1f}"
    if pct >= 0.1:
        return f"{pct:.2f}"
    if pct >= 0.01:
        return f"{pct:.3f}"
    return "<0.01"


def figure_fingerprints(result: Result, **style):
    """Fig 2 as a Figure; style overrides any key of STYLE."""
    s = render.style(STYLE, style)
    fps, order = result.fps, result.order
    idx = [result.elements.index(e) for e in order]
    labs = sorted(fps, key=lambda lab: (-fps[lab]["n_pixels"], lab))
    n_rows = math.ceil(len(labs) / s.n_cols)
    fig_h = n_rows * s.row_h + s.margin_bottom
    fig, axes = plt.subplots(n_rows, s.n_cols, figsize=(s.fig_w, fig_h), squeeze=False)
    x = np.arange(len(order))
    for i, ax in enumerate(axes.flat):
        if i >= len(labs):
            ax.set_visible(False)
            continue
        fp = fps[labs[i]]
        mean, std = fp["mean"][idx], fp["std"][idx]
        ax.bar(x, mean, width=s.bar_width, color=C.FIG2_BAR_COLOR, edgecolor=C.FIG2_BAR_EDGE_COLOR,
               linewidth=0.4, yerr=std, error_kw={"ecolor": C.FIG2_ERROR_COLOR, "elinewidth": 0.45,
                                                  "capsize": 1.0})
        key = result.keys[labs[i]]
        ax.set_title(f"{C.DISPLAY_NAMES.get(key, key)}  ({_pct_text(fp['area_pct'])})",
                     fontsize=s.title_pt, fontweight="bold", loc="left")
        ax.yaxis.set_major_locator(MultipleLocator(Y_TICK_STEP))
        ax.set_ylim(0, min(1, Y_HEADROOM * float(np.max(mean + std))))
        ax.tick_params(axis="y", labelsize=s.tick_pt)
        ax.set_xticks(x)
        if i + s.n_cols >= len(labs):
            ax.set_xticklabels(order, rotation=s.xlabel_rotation, ha="right", fontsize=s.tick_pt)
        else:
            ax.set_xticklabels([])
        if i % s.n_cols == 0:
            ax.set_ylabel("Mean intensity", fontsize=s.tick_pt)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=s.margin_bottom / fig_h, top=0.98,
                        hspace=0.55, wspace=0.30)
    return fig


def analyze(run: Run, data: DataPaths) -> Result:
    fps = compute(run)
    elements = list(run.element_order)
    order = element_order(fps, elements)
    numbers = {
        "element_order": order,
        "phases": {run.keys[lab]: {
            "n_pixels": fp["n_pixels"], "area_pct": float(fp["area_pct"]),
            "mean": {e: float(v) for e, v in zip(run.element_order, fp["mean"])},
            "std": {e: float(v) for e, v in zip(run.element_order, fp["std"])},
        } for lab, fp in fps.items()},
    }
    return Result(numbers=numbers, fps=fps, order=order, elements=elements, keys=dict(run.keys))


def run(run: Run, out: Path, data: DataPaths) -> dict:
    d = Path(out) / "figures"
    d.mkdir(parents=True, exist_ok=True)
    result = analyze(run, data)
    render.save(figure_fingerprints(result), d / "fig2_fingerprints", rc=SAVE_RC, **SAVE_KW)
    return result.numbers
