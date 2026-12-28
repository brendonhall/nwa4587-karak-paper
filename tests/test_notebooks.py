import ast
import re
import shutil
from pathlib import Path

import h5py
import pytest

nb = pytest.importorskip("jupytext")   # the dev group in CI gets the notebooks group too

from nwa4587_paper import cli, notebooks  # noqa: E402
from nwa4587_paper import constants as C  # noqa: E402
from nwa4587_paper.io import DataPaths, MissingInput, MissingPhase, Run  # noqa: E402

STEMS = ["01_load_and_mask", "02_denoise_and_normalize", "03_pca", "04_clusters",
         "05_phase_splits", "06_phases_and_fingerprints"]
ALL_STEMS = STEMS + ["07_figures"]
REPO = Path(__file__).resolve().parents[1]


def test_config_reads_environment_with_cli_defaults(monkeypatch, tmp_path):
    for k in ("PAPER_H5", "PAPER_DATA", "PAPER_OUT", "PAPER_TIMA_OFFSET", "PAPER_WITH_TIMA"):
        monkeypatch.delenv(k, raising=False)
    cfg = notebooks.config()
    assert cfg.h5 == Path("results/paperflow.h5")
    assert cfg.out == Path("results")
    assert cfg.data == cli.data_paths(Path("data"))
    assert cfg.tima_offset is None and cfg.with_tima is False

    (tmp_path / "data" / "eds").mkdir(parents=True)
    monkeypatch.setenv("PAPER_H5", str(tmp_path / "x.h5"))
    monkeypatch.setenv("PAPER_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("PAPER_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("PAPER_TIMA_OFFSET", "19,51")
    monkeypatch.setenv("PAPER_WITH_TIMA", "1")
    cfg = notebooks.config()
    assert cfg.h5 == tmp_path / "x.h5" and cfg.out == tmp_path / "out"
    assert cfg.data == DataPaths(eds_dir=tmp_path / "data" / "eds", tima_png=None)
    assert cfg.tima_offset == (19, 51) and cfg.with_tima is True


def test_guard_prints_one_line_and_swallows_missing_input(capsys):
    with notebooks.guard("fig1"):
        raise MissingInput("no elemental PNG directory")
    with notebooks.guard("pca"):
        raise MissingPhase("no phase with key 'X'")
    assert capsys.readouterr().out.splitlines() == ["fig1: skipped (no elemental PNG directory)",
                                                    "pca: skipped (no phase with key 'X')"]


def test_guard_lets_other_errors_through():
    with pytest.raises(ZeroDivisionError):
        with notebooks.guard("x"):
            1 / 0


def test_unavailable_result_raises_missing_input_inside_a_later_guard(capsys):
    pca = notebooks.unavailable("pca")
    with notebooks.guard("pca"):
        raise MissingInput("copy.h5 has no 'normalized' group")
    with notebooks.guard("scree"):
        pca.variance_ratio
    with notebooks.guard("tiles"):
        [t for t in pca]
    out = capsys.readouterr().out.splitlines()
    assert out[1] == "scree: skipped ('pca' was skipped: copy.h5 has no 'normalized' group)"
    assert out[2].startswith("tiles: skipped ('pca' was skipped")


def test_window_is_the_named_window_or_the_whole_image(synth_h5, monkeypatch, capsys):
    with Run.open(synth_h5) as run:
        assert notebooks.window(run, "xenotime") is None   # outside the 64 x 48 synthetic image
        assert "xenotime" in capsys.readouterr().out
        monkeypatch.setitem(C.WINDOWS, "xenotime", (10, 10, 20, 20))
        assert notebooks.window(run, "xenotime") == "xenotime"
        with pytest.raises(ValueError, match="unknown window"):
            notebooks.window(run, "nowhere")


def test_table_renders_rows_and_mappings():
    t = notebooks.table([{"a": 1, "b": 0.123456789}, {"a": 2, "b": None}])
    html = t._repr_html_()
    assert html.count("<tr>") == 3 and "0.1235" in html and "<th>a</th>" in html
    t = notebooks.table({"Ca": {"mean": 0.5}, "Mg": {"mean": 0.25}})
    assert "<th></th><th>mean</th>" in t._repr_html_() and "Mg" in repr(t)
    t = notebooks.table({"method": "bilateral", "niter": 10})
    assert t._repr_html_().count("<tr>") == 3 and "bilateral" in repr(t)


@pytest.mark.parametrize("stem", STEMS)
def test_notebook_runs_on_synthetic_data(stem, synth_tree, tmp_path):
    html = notebooks.execute([stem[:2]], synth_tree / "results/paperflow.h5", synth_tree / "data", tmp_path,
                             (19, 51))
    assert html[0].name == f"{stem}.html" and html[0].stat().st_size > 10_000
    text = html[0].read_text()
    assert "data:image/png;base64" in text      # display(fig) draws a picture, not a repr
    assert "Traceback" not in text and "skipped" not in text


def test_old_file_skips_missing_groups(synth_tree, tmp_path):
    """An h5 from an older karak without normalized/ and clusters/tiled: one line per cell."""
    old = tmp_path / "old.h5"
    shutil.copy(synth_tree / "results/paperflow.h5", old)
    with h5py.File(old, "a") as f:
        del f["normalized"], f["clusters/tiled"]
    html = notebooks.execute(["02", "03", "04"], old, synth_tree / "data", tmp_path, (19, 51))
    for path in html:
        text = path.read_text()
        assert "skipped (" in text and "has no '" in text and "not found" not in text, path.name
        assert "Traceback" not in text


def _one_notebook(tmp_path, body: str) -> Path:
    d = tmp_path / "nbdir" / "notebooks"
    d.mkdir(parents=True)
    (d / "01_try.py").write_text(body)
    return d


def test_failing_cell_is_named(tmp_path, monkeypatch, synth_tree):
    monkeypatch.setattr(notebooks, "NOTEBOOK_DIR", _one_notebook(tmp_path, "# %%\nx = 1\n\n# %%\n1/0\n"))
    with pytest.raises(notebooks.NotebookError, match=r"01_try cell 2 \(1/0\): ZeroDivisionError"):
        notebooks.execute(None, synth_tree / "results/paperflow.h5", synth_tree / "data", tmp_path, None)


def test_kernel_gets_the_environment_and_the_repository_root(tmp_path, monkeypatch, synth_tree):
    body = ("# %%\nimport os\nprint('cwd', os.getcwd())\n"
            "print('env', [os.environ[k] for k in ('PAPER_H5', 'PAPER_DATA', 'PAPER_OUT',"
            " 'PAPER_TIMA_OFFSET', 'PAPER_WITH_TIMA')])\n")
    d = _one_notebook(tmp_path, body)
    monkeypatch.setattr(notebooks, "NOTEBOOK_DIR", d)
    h5, data = synth_tree / "results/paperflow.h5", synth_tree / "data"
    [html] = notebooks.execute(["01"], h5, data, tmp_path / "out", (19, 51))
    assert html == tmp_path / "out" / "notebooks" / "01_try.html"
    text = html.read_text()
    assert f"cwd {d.parent}" in text
    assert f"{h5}" in text and f"{data}" in text and "19,51" in text
    assert re.search(r"19,51&#x27;, &#x27;1&#x27;|19,51', '1'", text)   # the synthetic tree has a TIMA raster


def test_cli_writes_one_line_per_notebook(tmp_path, monkeypatch, synth_tree, capsys):
    monkeypatch.setattr(notebooks, "NOTEBOOK_DIR", _one_notebook(tmp_path, "# %%\nx = 1\n"))
    rc = cli.main(["notebooks", "--h5", str(synth_tree / "results/paperflow.h5"), "--data",
                   str(synth_tree / "data"), "--out", str(tmp_path / "out"), "--only", "01"])
    assert rc == 0
    assert capsys.readouterr().out.splitlines() == [f"wrote {tmp_path / 'out' / 'notebooks' / '01_try.html'}"]


def test_cli_exit_6_on_failure(tmp_path, monkeypatch, synth_tree, capsys):
    monkeypatch.setattr(notebooks, "NOTEBOOK_DIR", _one_notebook(tmp_path, "# %%\nx = 1\n\n# %%\n1/0\n"))
    rc = cli.main(["notebooks", "--h5", str(synth_tree / "results/paperflow.h5"), "--data",
                   str(synth_tree / "data"), "--out", str(tmp_path / "out")])
    assert rc == 6
    assert capsys.readouterr().err.strip() == "notebooks: 01_try cell 2 (1/0): ZeroDivisionError: division by zero"


def test_cli_unknown_notebook_exits_2(tmp_path, monkeypatch, synth_tree, capsys):
    monkeypatch.setattr(notebooks, "NOTEBOOK_DIR", _one_notebook(tmp_path, "# %%\nx = 1\n"))
    rc = cli.main(["notebooks", "--h5", str(synth_tree / "results/paperflow.h5"), "--out", str(tmp_path),
                   "--only", "09"])
    assert rc == 2
    assert "09" in capsys.readouterr().err


def test_missing_notebook_packages_exit_2(tmp_path, monkeypatch, synth_tree, capsys):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **kw):
        if name.split(".")[0] in ("jupytext", "nbclient", "nbconvert"):
            raise ImportError(f"No module named '{name}'")
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake)
    rc = cli.main(["notebooks", "--h5", str(synth_tree / "results/paperflow.h5"), "--out", str(tmp_path)])
    assert rc == 2
    assert "install with `uv sync --group notebooks`" in capsys.readouterr().err


def test_missing_notebook_dir_is_missing_input(tmp_path, monkeypatch, synth_tree):
    monkeypatch.setattr(notebooks, "NOTEBOOK_DIR", tmp_path / "absent")
    with pytest.raises(MissingInput, match="absent"):
        notebooks.execute(None, synth_tree / "results/paperflow.h5", synth_tree / "data", tmp_path, None)


def test_notebook_dir_is_the_repository_notebooks():
    assert notebooks.NOTEBOOK_DIR == REPO / "notebooks"
    assert sorted(p.stem for p in notebooks.NOTEBOOK_DIR.glob("[0-9][0-9]_*.py")) == ALL_STEMS


def _code_cells(path: Path) -> list[str]:
    return [c.source for c in nb.read(path).cells if c.cell_type == "code"]


@pytest.mark.parametrize("stem", ALL_STEMS)
def test_notebooks_hold_no_logic(stem):
    path = REPO / "notebooks" / f"{stem}.py"
    cells = _code_cells(path)
    assert cells[0].strip().endswith("cfg = notebooks.config(); run = Run.open(cfg.h5)")   # after the imports
    for src in cells:
        assert len(src.strip().splitlines()) <= 12, src
        tree = ast.parse(src)
        assert not [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef,
                                                                ast.AsyncFunctionDef))], src
    md = "\n".join(c.source for c in nb.read(path).cells if c.cell_type == "markdown")
    assert "—" not in md                    # no em dashes in the prose
    assert cells[-1].lstrip().startswith(("# Checks", "assert", "with notebooks.guard")), cells[-1]


def test_settings_shows_absent_for_a_missing_param(synth_h5):
    with Run.open(synth_h5) as run:
        t = notebooks.settings(run, [("nrm", "method"), ("nrm", "no_such_param"), ("no_node", "x")])
    assert t.rows[0][1] != "absent" and t.rows[1] == ["nrm.no_such_param", "absent"] \
        and t.rows[2] == ["no_node.x", "absent"]


def test_old_flow_file_runs_notebooks_without_a_traceback(old_flow_h5, synth_tree, tmp_path):
    html = notebooks.execute(["02", "04", "06"], old_flow_h5, synth_tree / "data", tmp_path, (19, 51))
    for path in html:
        assert "Traceback" not in path.read_text(), path.name


@pytest.mark.parametrize("exc_name", ["CellTimeoutError", "DeadKernelError"])
def test_timeout_and_dead_kernel_become_notebook_errors(exc_name, tmp_path, monkeypatch, synth_tree):
    import nbclient
    from nbclient import exceptions

    def boom(self, *a, **kw):
        raise getattr(exceptions, exc_name)("stalled")

    monkeypatch.setattr(nbclient.NotebookClient, "execute", boom)
    monkeypatch.setattr(notebooks, "NOTEBOOK_DIR", _one_notebook(tmp_path, "# %%\nx = 1\n"))
    with pytest.raises(notebooks.NotebookError, match="01_try"):
        notebooks.execute(None, synth_tree / "results/paperflow.h5", synth_tree / "data", tmp_path, None)


# ----- notebook 07 -----
JUPYTEXT_HEADER = """\
# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: {version}
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---
"""


@pytest.mark.parametrize("stem", ALL_STEMS)
def test_notebook_header_is_the_one_jupyterlab_writes(stem):
    text = (REPO / "notebooks" / f"{stem}.py").read_text()
    assert text.startswith(JUPYTEXT_HEADER.format(version=nb.__version__))


def _cfg(tree: Path, out: Path, with_tima: bool) -> notebooks.NotebookConfig:
    return notebooks.NotebookConfig(h5=tree / "results/paperflow.h5", data=cli.data_paths(tree / "data"),
                                    out=out, tima_offset=(19, 51), with_tima=with_tima)


@pytest.fixture(scope="module")
def cli_figures(synth_tree, tmp_path_factory):
    """`paper figures` output for the synthetic tree, with the small colormap LUT."""
    out = tmp_path_factory.mktemp("cli_out")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(C, "COLORMAP", C.ColormapSettings(lut_n=256, n_test=500, cmaps=("jet",)))
        rc = cli.main(["figures", "--h5", str(synth_tree / "results/paperflow.h5"), "--data",
                       str(synth_tree / "data"), "--out", str(out), "--tima-offset", "19,51"])
    assert rc == 0
    return out


@pytest.fixture(scope="module")
def all_results(synth_tree, tmp_path_factory):
    cfg = _cfg(synth_tree, tmp_path_factory.mktemp("unused"), True)
    with Run.open(cfg.h5) as run:
        return notebooks.analyze_all(run, cfg)


@pytest.fixture
def synth_tree_without_eds(synth_tree, tmp_path):
    root = tmp_path / "tree"
    (root / "results").mkdir(parents=True)
    shutil.copy(synth_tree / "results/paperflow.h5", root / "results/paperflow.h5")
    shutil.copytree(synth_tree / "data/tima", root / "data/tima")
    return root


def test_analyze_all_skips_tima_by_default(synth_tree, tmp_path):
    cfg = _cfg(synth_tree, tmp_path, False)
    with Run.open(cfg.h5) as run:
        results = notebooks.analyze_all(run, cfg)
    assert set(results) == {"workflow", "fingerprints", "xenotime", "pyroxene", "lamellae"}


def test_analyze_all_with_tima_has_every_stage(all_results):
    assert set(all_results) == {notebooks.figures.FIGURES[k].stage for k in notebooks.figures.FIGURES}


def test_draw_without_result_prints_and_returns_none(capsys):
    assert notebooks.draw("fig3", {}) is None
    assert notebooks.draw("fig1", {"tima": object()}) is None
    assert capsys.readouterr().out.splitlines() == ["fig3: skipped (no result for stage 'tima')",
                                                    "fig1: skipped (no result for stage 'workflow')"]


def test_draw_unknown_key_and_unknown_style_key_raise(all_results):
    with pytest.raises(KeyError, match="fig9"):
        notebooks.draw("fig9", all_results)
    with pytest.raises(TypeError, match="valid keys: fig_w"):
        notebooks.draw("fig2", all_results, fig_width=7)


def test_no_eds_directory_skips_fig1_and_fig7_only(synth_tree_without_eds, tmp_path, capsys):
    cfg = _cfg(synth_tree_without_eds, tmp_path, False)
    with Run.open(cfg.h5) as run:
        results = notebooks.analyze_all(run, cfg)
    assert set(results) == {"fingerprints", "xenotime", "lamellae"}
    out = capsys.readouterr().out
    assert "workflow: skipped (" in out and "pyroxene: skipped (" in out
    drawn = {k: notebooks.draw(k, results) for k in ("fig1", "fig2", "fig6", "fig7", "fig8")}
    assert [k for k, f in drawn.items() if f is None] == ["fig1", "fig7"]
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["fig1: skipped (no result for stage 'workflow')",
                     "fig7: skipped (no result for stage 'pyroxene')"]


def test_save_draft_writes_under_drafts_only(all_results, cli_figures, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(cli_figures / "figures", out / "figures")
    before = {p.name: p.stat().st_mtime_ns for p in (out / "figures").iterdir()}
    cfg = _cfg(Path("."), out, True)
    fig = notebooks.draw("fig2", all_results)
    path = notebooks.save_draft(fig, "fig2", cfg)
    drafts = out / "notebooks" / "drafts"
    assert path.parent == drafts
    assert (drafts / "fig2_fingerprints.png").stat().st_size > 0
    assert (drafts / "fig2_fingerprints.pdf").stat().st_size > 0
    assert {p.name: p.stat().st_mtime_ns for p in (out / "figures").iterdir()} == before
    assert fig.axes        # not closed: the notebook can still show it
    assert notebooks.same_as_cli(fig, "fig2", cfg) is True


def test_default_draw_equals_cli_output(all_results, cli_figures):
    import matplotlib.pyplot as plt

    cfg = _cfg(Path("."), cli_figures, True)
    assert {k: notebooks.same_as_cli(notebooks.draw(k, all_results), k, cfg)
            for k in notebooks.figures.FIGURES} == {k: True for k in notebooks.figures.FIGURES}
    assert plt.get_fignums() == []     # pyplot holds no drawn figure: memory follows the notebook's names


def test_same_as_cli_is_none_without_the_cli_file_and_false_for_a_changed_style(all_results, cli_figures,
                                                                                 tmp_path):
    assert notebooks.same_as_cli(notebooks.draw("fig2", all_results), "fig2",
                                 _cfg(Path("."), tmp_path, True)) is None
    fig = notebooks.draw("fig2", all_results, title_pt=11)
    assert notebooks.same_as_cli(fig, "fig2", _cfg(Path("."), cli_figures, True)) is False


def test_style_table_lists_every_style_key_and_default():
    from nwa4587_paper import fingerprints

    text = notebooks.style_table("fingerprints")
    lines = text.splitlines()
    assert lines[0].startswith("| key | default |") and len(lines) == 2 + len(fingerprints.STYLE)
    assert "| `n_cols` | 3 |" in lines


def test_style_table_floats_reproduce_the_default():
    for stage in ("workflow", "fingerprints", "xenotime", "pyroxene", "lamellae", "tima"):
        mod = notebooks.figures.module(stage)
        shown = {l.split("`")[1]: l.split("| ", 2)[2].rstrip(" |") for l in
                 notebooks.style_table(stage).splitlines()[2:]}
        for k, v in mod.STYLE.items():
            if isinstance(v, float):
                assert float(shown[k]) == v


def test_notebook_07_runs_on_synthetic_data(synth_tree, cli_figures, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(cli_figures / "figures", out / "figures")
    before = sorted(p.name for p in (out / "figures").iterdir())
    [html] = notebooks.execute(["07"], synth_tree / "results/paperflow.h5", synth_tree / "data", out, (19, 51))
    text = html.read_text()
    assert html.name == "07_figures.html" and text.count("data:image/png;base64") >= 16
    assert "Traceback" not in text and text.count("skipped") == 1      # only the source of the no-TIMA line
    assert "<th>pipeline</th>" in text and "<th>precision</th>" in text      # Tables 3 and 4
    assert sorted(p.name for p in (out / "figures").iterdir()) == before
    assert not (out / "notebooks" / "drafts").exists()      # the save cells are commented out
