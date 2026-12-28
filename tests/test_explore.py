import json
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


# ----- Task 6: splits, phases, crop reruns -----
from nwa4587_paper import fingerprints, tables  # noqa: E402
from nwa4587_paper.io import DataPaths  # noqa: E402


def _threshold_node(run):
    return next(n for n in run.split_node_ids if run.split_record(n)["stage"] == "split_threshold")


def test_split_views_cover_the_history(run):
    for node_id in run.split_node_ids:
        v = explore.split_view(run, node_id)
        assert v.before.shape == v.after.shape == run.mask.shape
        assert v.moved.sum() == (v.before != v.after).sum() > 0
    np.testing.assert_array_equal(explore.split_view(run, run.split_node_ids[-1]).after, run.labels)


def test_split_view_features_sit_at_the_parent_pixels(run):
    v = explore.split_view(run, _threshold_node(run))
    assert v.kind == "split_threshold" and list(v.features) == ["Y"]
    assert v.features["Y"].size == int((v.before == v.record["parent"]).sum())
    g = explore.split_view(run, next(n for n in run.split_node_ids if run.split_record(n)["stage"] == "split_gmm"))
    assert set(g.features) == {"Ca/(Ca+Mg)", "BSE", "Y"}
    assert all(v.size == int((g.before == g.record["parent"]).sum()) for v in g.features.values())


def test_split_view_hires_features_need_the_pngs(run, synth_eds):
    node = next(n for n in run.split_node_ids if run.split_record(n)["stage"] == "split_hires")
    assert explore.split_view(run, node).features == {}
    assert explore.split_view(run, node, DataPaths(eds_dir=None)).features == {}
    v = explore.split_view(run, node, DataPaths(eds_dir=synth_eds))
    vals = v.features["Ca/(Ca+Mg)"]
    assert vals.size > 0 and np.isfinite(vals).any()


def test_show_split_draws_marks_and_checks_style(run):
    v = explore.split_view(run, _threshold_node(run))
    fig = explore.show_split(v, (0, 0, 64, 48))
    assert len(fig.axes) == 2 + len(v.features)
    assert any(abs(x - 0.4) < 1e-9 for l in fig.axes[-1].lines for x in l.get_xdata())
    plt.close(fig)
    with pytest.raises(TypeError, match="valid keys"):
        explore.show_split(v, bnis=3)


def test_phase_summary_of_a_phase(run):
    key = run.keys[3]
    s = explore.phase_summary(run, key)
    assert s["label"] == 3 and s["n_pixels"] == run.counts[3]
    assert s["pct_of_mineral"] == pytest.approx(100 * run.counts[3] / run.n_mineral_pixels)
    fp = fingerprints.compute(run)[3]
    for i, el in enumerate(run.element_order):
        assert s["mean"][el] == pytest.approx(float(fp["mean"][i]), abs=1e-4)
        assert s["std"][el] == pytest.approx(float(fp["std"][i]), abs=1e-4)
    assert 1 <= len(s["regions"]) <= 5
    assert sum(r[4] for r in s["regions"]) <= s["n_pixels"]
    r0, c0, h, w, n = s["regions"][0]
    assert n == max(r[4] for r in s["regions"]) and h * w >= n


def test_phase_summary_of_an_empty_phase(run, monkeypatch):
    monkeypatch.setitem(run.names, 99, "Ghost (X)")
    monkeypatch.setitem(run.keys, 99, "ghost")
    s = explore.phase_summary(run, "ghost")
    assert s["n_pixels"] == 0 and s["pct_of_mineral"] == 0.0
    assert s["mean"] == {} and s["std"] == {} and s["regions"] == []
    fig = explore.show_phase(run, "ghost")
    plt.close(fig)


def test_show_phase(run):
    fig = explore.show_phase(run, run.keys[3], (0, 0, 64, 48))
    assert len(fig.axes) == 2
    plt.close(fig)


def test_abundance_table_matches_table2(run):
    assert explore.abundance_table(run) == tables.table2_rows(run)


def test_rerun_denoise_with_flow_params_reproduces_nothing_wild(run):
    raw, stored, new = explore.rerun_denoise(run, (0, 0, 64, 64))
    assert raw.shape == stored.shape == new.shape and np.isfinite(new).all()
    with pytest.raises(TypeError, match="sigma_spatail"):
        explore.rerun_denoise(run, (0, 0, 64, 64), sigma_spatail=2.0)
    _, _, wider = explore.rerun_denoise(run, (0, 0, 64, 64), sigma_spatial=3.0)
    assert not np.array_equal(wider, new)


def test_rerun_split_same_rule_same_crop(run):
    node = _threshold_node(run)
    stored, new = explore.rerun_split(run, node, (0, 0, 64, 64))
    assert ((stored == new).mean()) == 1.0
    assert (stored != explore.split_view(run, node).before[:64, :48]).any()
    stored, new = explore.rerun_split(run, node, (40, 0, 20, 30), rule="Y > 0.9")
    assert (stored != new).any()


def test_rerun_split_rejects_other_nodes_and_keys(run):
    gmm = next(n for n in run.split_node_ids if run.split_record(n)["stage"] == "split_gmm")
    with pytest.raises(ValueError, match="split_gmm"):
        explore.rerun_split(run, gmm, (0, 0, 64, 64))
    with pytest.raises(TypeError):
        explore.rerun_split(run, _threshold_node(run), (0, 0, 8, 8), ruel="Y > 1")


# ----- maps, scree, loadings and the phase map (notebooks 01, 03, 04 and 06) -----
def test_show_maps_one_panel_per_map_thinned_and_cropped(run):
    fig = explore.show_maps({"BSE": run.bse, "mask": run.mask, "prob": run.probabilities}, max_px=16)
    panels = [ax for ax in fig.axes if ax.images]
    assert [ax.get_title() for ax in panels] == ["BSE", "mask", "prob"]
    h, w = run.mask.shape
    assert max(panels[0].images[0].get_array().shape) <= 16
    fig = explore.show_maps({"BSE": run.bse}, window=(0, 0, 10, 12))
    assert fig.axes[0].images[0].get_array().shape == (10, 12)
    plt.close("all")
    with pytest.raises(TypeError, match="valid keys"):
        explore.show_maps({"BSE": run.bse}, colour="red")


def test_show_scree_marks_the_components_used(run):
    pca = explore.pca_scores(run)
    fig = explore.show_scree(pca)
    ax = fig.axes[0]
    assert len(ax.patches) == len(pca.variance_ratio)
    assert f"{pca.n_used}" in ax.get_title()
    fig = explore.show_loadings(pca)
    img = fig.axes[0].images[0].get_array()
    assert img.shape == (pca.n_used, len(pca.elements))
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == pca.elements
    plt.close("all")


def test_show_phase_map_legend_lists_the_phases_in_view(run):
    fig = explore.show_phase_map(run)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    present = [k for lab, k in run.keys.items() if run.counts.get(lab, 0) > 0]
    assert sorted(set(labels) - {"unassigned"}) == sorted(C.DISPLAY_NAMES.get(k, k) for k in present)
    fig = explore.show_phase_map(run, window=(0, 0, 8, 8), scale="1x")
    r = run.geometry.ratio
    assert fig.axes[0].images[0].get_array().shape[:2] == (8 * r, 8 * r)
    plt.close("all")
    with pytest.raises(ValueError, match="scale"):
        explore.show_phase_map(run, scale="3x")


def test_tile_summary_on_a_file_without_accumulate_or_deferred(old_flow_h5):
    with Run.open(old_flow_h5) as r:
        t = explore.tile_summary(r)
        assert sum(x["n_pixels"] for x in t) == r.n_mineral_pixels
        assert all(x["deferred"] is None for x in t) and all(x["n_clusters"] is not None for x in t)
        explore.show_tiles(r)
        plt.close("all")


def test_tile_summary_missing_dataset_is_missing_input(tmp_path, synth_h5):
    p = tmp_path / "c.h5"
    shutil.copy(synth_h5, p)
    with h5py.File(p, "a") as f:
        del f["clusters/tiled/tile_n_noise"]
    with Run.open(p) as r, pytest.raises(MissingInput, match="tile_n_noise"):
        explore.tile_summary(r)


def test_noise_share_counts_inside_the_mask(run):
    n = explore.noise_share(run)
    raw = int((run.raw_labels[run.mask] == -1).sum())
    assert n["noise pixels, raw labels"] == raw
    assert n["noise pixels, cleaned labels"] == int((run.labels[run.mask] == -1).sum())
    assert n["raw share (%)"] == pytest.approx(100 * raw / run.n_mineral_pixels)
    assert n["cleaned share (%)"] < n["raw share (%)"]


def test_normalization_table_pairs_stored_and_measured_statistics(run):
    t = explore.normalization_table(run)
    assert list(t) == list(run.element_order)
    el = run.element_order[0]
    assert t[el]["stored mean"] == pytest.approx(float(run.node("normalized/means")[0]))
    assert abs(t[el]["normalized mean"]) < 1e-3


def test_rerun_denoise_keeps_the_denoised_channel_order(tmp_path, synth_h5):
    p = tmp_path / "order.h5"
    shutil.copy(synth_h5, p)
    with h5py.File(p, "a") as f:
        f["raw"].attrs["element_names"] = json.dumps(list(reversed(json.loads(f["raw"].attrs["element_names"]))))
    with Run.open(p) as r:
        raw, stored, _ = explore.rerun_denoise(r, (0, 0, 32, 32))
        for k, el in enumerate(r.element_order):
            np.testing.assert_array_equal(raw[:, :, k], r.raw_channel(el)[:32, :32])


def test_rerun_denoise_needs_only_the_flow_params_it_does_not_override(run):
    run.__dict__["flow"] = {"nodes": [{"id": "dn", "params": {"sigma_spatial": 1.0}}]}
    with pytest.raises(MissingInput, match="no param"):
        explore.rerun_denoise(run, (0, 0, 32, 32))


def test_pca_scores_names_the_normalized_group_first(tmp_path, synth_h5):
    p = tmp_path / "bare.h5"
    shutil.copy(synth_h5, p)
    with h5py.File(p, "a") as f:
        del f["normalized"]
        del f["clusters"].attrs["n_pca_components_used"]
    with Run.open(p) as r, pytest.raises(MissingInput, match="no 'normalized' group"):
        explore.pca_scores(r)
