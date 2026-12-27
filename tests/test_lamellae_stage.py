"""The lamellae stage (Fig 8). No warning filters here: the stage handles its own."""
import csv
import dataclasses
import math
import shutil

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest

from nwa4587_paper import constants as C
from nwa4587_paper import lamellae, numbers as N
from nwa4587_paper.io import DataPaths, Run


def _check_common(nums, out):
    N.validate("lamellae", nums)
    assert nums["pixel_size_um"] == 3.0 and nums["nyquist_limit_um"] == 6.0
    assert (out / "figures" / "fig8_lamellae.pdf").exists()
    assert (out / "figures" / "fig8_lamellae.png").exists()
    assert (out / "tables" / "lamellae_grain_table.csv").exists()


def test_stage_default_settings_analyzes_nothing(synth_h5, tmp_path):
    with Run.open(synth_h5) as run:
        nums = lamellae.run(run, tmp_path, DataPaths())
    _check_common(nums, tmp_path)
    assert nums["n_grains_analyzed"] == 0
    assert math.isnan(nums["spacing"]["median_um"])
    N.write_stage(tmp_path, "lamellae", nums)
    assert "NaN" not in (tmp_path / "numbers" / "lamellae.json").read_text()


@pytest.fixture
def diagonal_h5(synth_h5, tmp_path):
    """The synthetic file with 45 degree stripes in the pyroxene region. The ported spacing code
    measures orientation from the row axis and samples from the column axis, so horizontal
    stripes give flat profiles; at 45 degrees both conventions agree and the grain is analyzed."""
    path = tmp_path / "diagonal.h5"
    shutil.copy(synth_h5, path)
    with h5py.File(path, "r+") as f:
        ds = f["clusters/hires/labels"]
        hires = ds[:]
        rows, cols = np.indices(hires.shape)
        region = hires >= 13
        stripe = ((rows + cols) // 4) % 2 == 0
        hires[region & stripe] = 14
        hires[region & ~stripe] = 13
        ds[:] = hires
    return path


def test_stage_lowered_threshold_analyzes_a_grain(diagonal_h5, tmp_path):
    settings = dataclasses.replace(C.LAMELLAE, min_analysis_px=500)
    with Run.open(diagonal_h5) as run:
        nums = lamellae.run(run, tmp_path, DataPaths(), settings=settings)
    _check_common(nums, tmp_path)
    assert nums["n_grains_analyzed"] >= 1
    with open(tmp_path / "tables" / "lamellae_grain_table.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == nums["n_grains_analyzed"]
    assert "bbox" not in rows[0] and "spacing_um" in rows[0]


def test_figure_follows_the_source(diagonal_h5, tmp_path, monkeypatch, request):
    figs = []
    monkeypatch.setattr(lamellae.plt, "close", lambda fig: figs.append(fig))
    settings = dataclasses.replace(C.LAMELLAE, min_analysis_px=500)
    with Run.open(diagonal_h5) as run:
        lamellae.run(run, tmp_path, DataPaths(), settings=settings)
    fig = figs[0]
    monkeypatch.undo()                  # lamellae.plt is pyplot itself
    request.addfinalizer(lambda: plt.close(fig))
    a, c = fig.axes[0], fig.axes[2]
    rose = [ax for ax in fig.axes if ax.name == "polar"][0]
    d = [ax for ax in fig.axes if ax.get_xlabel() == "Grain area (µm²)"]
    assert len(d) == 1 and d[0].get_ylabel() == "Lamellae spacing (µm)"
    assert a.get_title() == "" and c.get_title() == ""
    assert d[0].get_title() == ""
    bars = [p.get_height() for p in rose.patches]
    assert abs(sum(bars) / 2 - 1.0) < 1e-9                    # normalised by the sum, mirrored twice
    mean_line = rose.lines[0]
    assert abs(max(mean_line.get_ydata()) - 1.15 * max(bars)) < 1e-9
    box = [t for t in rose.texts if "R̄" in t.get_text()][0]
    assert box.get_position() == (0.02, 0.02) and box.get_va() == "bottom"


def test_window_changes_the_figure(diagonal_h5, tmp_path):
    from nwa4587_paper import render

    settings = dataclasses.replace(C.LAMELLAE, min_analysis_px=500)
    hashes = []
    with Run.open(diagonal_h5) as run:
        for i, window in enumerate((lamellae.WINDOW_2X_PX, 20)):
            result = lamellae.analyze(run, DataPaths(), settings=settings, window=window)
            render.save(lamellae.figure_lamellae(result), tmp_path / f"f{i}", rc=lamellae.SAVE_RC,
                        **lamellae.SAVE_KW)
            hashes.append(render.pixel_hash(tmp_path / f"f{i}.png"))
    assert hashes[0] != hashes[1]
