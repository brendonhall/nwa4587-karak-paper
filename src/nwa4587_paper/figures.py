"""The paper's figures: which stage module draws each one, with which function, to which file."""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType


@dataclass(frozen=True)
class FigureSpec:
    stage: str        # stage module name, as in `paper <stage>`
    function: str     # its figure function: function(result, **style) -> Figure
    stem: str         # file stem under figures/


FIGURES: dict[str, FigureSpec] = {
    "fig1": FigureSpec("workflow", "figure_workflow", "fig1_workflow"),
    "fig2": FigureSpec("fingerprints", "figure_fingerprints", "fig2_fingerprints"),
    "fig3": FigureSpec("tima", "figure_phase_comparison", "fig3_phase_comparison"),
    "fig4": FigureSpec("tima", "figure_agreement_map", "fig4_agreement_map"),
    "fig5": FigureSpec("tima", "figure_pyroxene_window", "fig5_pyroxene_tima"),
    "fig6": FigureSpec("xenotime", "figure_callout", "fig6_xenotime_callout"),
    "fig7": FigureSpec("pyroxene", "figure_refinement", "fig7_pyroxene_refinement"),
    "fig8": FigureSpec("lamellae", "figure_lamellae", "fig8_lamellae"),
}


def module(stage: str) -> ModuleType:
    """The stage module `nwa4587_paper.<stage>`."""
    return importlib.import_module(f"{__package__}.{stage}")
