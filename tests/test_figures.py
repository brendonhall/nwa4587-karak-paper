"""The public figure functions: each redraws exactly what its stage's run() saves."""
import inspect
import json

import matplotlib.pyplot as plt
import pytest

from nwa4587_paper import figures, render, synth
from nwa4587_paper import numbers as N
from nwa4587_paper.io import DataPaths, Run

STAGES = ("workflow", "fingerprints", "tima", "xenotime", "pyroxene", "lamellae")
OFFSET = {"dx": synth.SYNTH_TIMA_DX, "dy": synth.SYNTH_TIMA_DY}
# a STYLE key that changes each figure on the synthetic data, and a clearly different value
OVERRIDE = {key: ("fig_w", 1.5) for key in figures.FIGURES}
# an analyze() crop keyword per figure that has one, and a value unlike today's window
CROP = {"fig5": {"fig5_window": (0, 0, 40)}, "fig6": {"pad": 5}, "fig7": {"crops": (0, 40, 0, 40)}}


def _extra(stage: str) -> dict:
    return OFFSET if stage == "tima" else {}


@pytest.fixture(scope="module")
def data(synth_eds, synth_tima):
    return DataPaths(eds_dir=synth_eds, tima_png=synth_tima)


class _PerStage(dict):
    """{stage: value}, each computed on first use, so a test touches only the stages it needs."""

    def __init__(self, compute):
        super().__init__()
        self._compute = compute

    def __missing__(self, stage):
        self[stage] = self._compute(stage)
        return self[stage]


@pytest.fixture(scope="module")
def results(synth_h5, data):
    """{stage: Result} for the six stages, each analyzed once."""
    def analyze(stage):
        with Run.open(synth_h5) as run:
            return figures.module(stage).analyze(run, data, **_extra(stage))
    return _PerStage(analyze)


@pytest.fixture(scope="module")
def cli_run(synth_h5, data, tmp_path_factory):
    """(out, {stage: numbers}): each stage's run() into one directory."""
    out = tmp_path_factory.mktemp("cli")

    def run_stage(stage):
        with Run.open(synth_h5) as run:
            return figures.module(stage).run(run, out, data, **_extra(stage))
    return out, _PerStage(run_stage)


@pytest.fixture(scope="module")
def cli_out(cli_run):
    return cli_run[0]


@pytest.fixture(scope="module")
def cli_numbers(cli_run):
    return cli_run[1]


def _draw(key: str, results: dict, **style):
    spec = figures.FIGURES[key]
    return getattr(figures.module(spec.stage), spec.function)(results[spec.stage], **style)


def _hash(fig, stage: str, path) -> str:
    """Save through the public path, as a notebook does, and hash the PNG."""
    mod = figures.module(stage)
    render.save(fig, path, rc=mod.SAVE_RC, **mod.SAVE_KW)
    return render.pixel_hash(path.with_suffix(".png"))


def test_figures_table():
    assert list(figures.FIGURES) == [f"fig{i}" for i in range(1, 9)]
    for spec in figures.FIGURES.values():
        mod = figures.module(spec.stage)
        assert callable(getattr(mod, spec.function))
        assert isinstance(mod.STYLE, dict) and "fig_w" in mod.STYLE
        assert "dpi" not in mod.SAVE_KW and "facecolor" not in mod.SAVE_KW
        assert isinstance(mod.SAVE_RC, dict)


@pytest.mark.parametrize("key", list(figures.FIGURES))
def test_figure_equals_cli_output(key, results, cli_out, cli_numbers, tmp_path):
    spec = figures.FIGURES[key]
    cli_numbers[spec.stage]                      # run() writes the figure
    got = _hash(_draw(key, results), spec.stage, tmp_path / "f.png")
    assert got == render.pixel_hash(cli_out / "figures" / f"{spec.stem}.png")


@pytest.mark.parametrize("key", list(figures.FIGURES))
def test_unknown_style_key_raises(key, results):
    with pytest.raises(TypeError, match="unknown style key 'no_such_key'"):
        _draw(key, results, no_such_key=1)
    assert plt.get_fignums() == []


@pytest.mark.parametrize("key", list(figures.FIGURES))
def test_override_changes_the_figure(key, results, tmp_path):
    spec = figures.FIGURES[key]
    name, factor = OVERRIDE[key]
    default = figures.module(spec.stage).STYLE[name]
    base = _hash(_draw(key, results), spec.stage, tmp_path / "a.png")
    changed = _hash(_draw(key, results, **{name: default * factor}), spec.stage, tmp_path / "b.png")
    assert base != changed


def test_tima_font_pt_changes_fig4(results, tmp_path):
    # fig3 and fig5 have no text without its own size key, so font_pt leaves them unchanged
    base = _hash(_draw("fig4", results), "tima", tmp_path / "a.png")
    assert _hash(_draw("fig4", results, font_pt=14), "tima", tmp_path / "b.png") != base


@pytest.mark.parametrize("key", ["fig3", "fig4", "fig5"])
def test_tima_pdf_uses_truetype_fonts(key, results, cli_out, cli_numbers, tmp_path):
    cli_numbers["tima"]
    _hash(_draw(key, results), "tima", tmp_path / "f.png")
    for pdf in (tmp_path / "f.pdf", cli_out / "figures" / f"{figures.FIGURES[key].stem}.pdf"):
        data = pdf.read_bytes()        # matplotlib writes Type 42 fonts as Type0 / CIDFontType2
        assert b"/Subtype /CIDFontType2" in data and b"/Type3" not in data


@pytest.mark.parametrize("key", list(CROP))
def test_crop_changes_the_figure(key, results, synth_h5, data, tmp_path):
    spec = figures.FIGURES[key]
    with Run.open(synth_h5) as run:
        cropped = figures.module(spec.stage).analyze(run, data, **_extra(spec.stage), **CROP[key])
    base = _hash(_draw(key, results), spec.stage, tmp_path / "a.png")
    assert _hash(_draw(key, {spec.stage: cropped}), spec.stage, tmp_path / "b.png") != base


def test_figure_functions_take_no_run(results):
    for spec in figures.FIGURES.values():
        params = list(inspect.signature(getattr(figures.module(spec.stage), spec.function)).parameters)
        assert params[0] == "result"
        assert all(p in ("result", "style") for p in params)


def test_run_numbers_unchanged(results, cli_numbers):
    for stage in STAGES:
        got = json.dumps(N._nan_to_none(results[stage].numbers), sort_keys=True, default=N._jsonable)
        assert got == json.dumps(N._nan_to_none(cli_numbers[stage]), sort_keys=True, default=N._jsonable)
