import shutil

import h5py
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nwa4587_paper import constants as C
from nwa4587_paper import explore
from nwa4587_paper.io import MissingInput, Run


@pytest.fixture
def run(synth_h5):
    with Run.open(synth_h5) as r:
        yield r


def _without(synth_h5, tmp_path, group):
    p = tmp_path / "copy.h5"
    shutil.copy(synth_h5, p)
    with h5py.File(p, "a") as f:
        del f[group]
    return Run.open(p)


def test_crop_clips_and_rejects_empty(run):
    h, w = run.mask.shape
    rs, cs = explore.crop(run, (h - 5, w - 5, 50, 50))
    assert (rs.stop, cs.stop) == (h, w)
    with pytest.raises(ValueError):
        explore.crop(run, (h + 1, 0, 10, 10))
    with pytest.raises(ValueError):
        explore.crop(run, (0, 0, 0, 10))
    with pytest.raises(ValueError, match="unknown window 'nowhere'"):
        explore.crop(run, "nowhere")


def test_named_windows_exist():
    assert set(C.WINDOWS) >= {"xenotime", "pyroxene"}
    assert C.WINDOWS["pyroxene"] == (1750, 850, 260, 260)


def test_pca_matches_the_stored_variance_ratio(run):
    p = explore.pca_scores(run)
    np.testing.assert_allclose(p.variance_ratio, run.node("clusters/pca_variance_ratio")[:], atol=1e-4)
    assert p.scores.shape == (run.n_mineral_pixels, p.n_used) and p.scores.dtype == np.float32
    assert p.n_used == int(run.attr("clusters", "n_pca_components_used"))
    assert p.elements == run.element_order


def test_score_map_is_nan_outside_the_mask(run):
    p = explore.pca_scores(run)
    m = explore.score_map(run, p, 0)
    assert m.shape == run.mask.shape
    assert np.isnan(m[~run.mask]).all() and np.isfinite(m[run.mask]).all()
    with pytest.raises(ValueError):
        explore.score_map(run, p, p.n_used)


def test_channel_stats_of_the_normalized_cube(run):
    s = explore.channel_stats(run, "normalized")
    assert set(s) == set(run.element_order)
    assert all(abs(v["mean"]) < 1e-3 and abs(v["std"] - 1) < 1e-3 for v in s.values() if v["std"] > 0)
    assert all({"mean", "std", "p01", "p99"} <= set(v) for v in s.values())


def test_tile_summary_joins_geometry_and_counts(run):
    t = explore.tile_summary(run)
    assert len(t) == int(run.attr("clusters/tiled", "n_tiles")) >= 2
    assert sum(x["n_pixels"] for x in t) == run.n_mineral_pixels
    assert {"id", "row0", "col0", "height", "width", "n_clusters", "n_noise", "n_new_phases",
            "deferred"} <= set(t[0])


def test_missing_group_names_the_group(tmp_path, synth_h5):
    r = _without(synth_h5, tmp_path, "normalized")
    with r, pytest.raises(MissingInput, match="no 'normalized' group"):
        explore.pca_scores(r)
    sub = tmp_path / "sub"
    sub.mkdir()
    r = _without(synth_h5, sub, "clusters/tiled")
    with r:
        with pytest.raises(MissingInput, match="no 'clusters/tiled' group"):
            explore.tile_summary(r)
        with pytest.raises(MissingInput, match="no 'clusters/tiled' group"):
            explore.show_tiles(r)


def test_show_functions_return_figures(run):
    figs = [
        explore.show_channels(run, run.element_order[:2], window=(0, 0, 20, 20)),
        explore.show_before_after(np.zeros((4, 4)), np.ones((4, 4)), ("a", "b")),
        explore.show_tiles(run),
        explore.show_tile(run, 0),
    ]
    for fig in figs:
        assert len(fig.axes) >= 1
        plt.close(fig)
    with pytest.raises(TypeError, match="unknown style key 'nope'"):
        explore.show_tiles(run, nope=1)
    with pytest.raises(TypeError, match="valid keys"):
        explore.show_channels(run, run.element_order[:1], nope=1)
    with pytest.raises(ValueError):
        explore.show_tile(run, 99)
