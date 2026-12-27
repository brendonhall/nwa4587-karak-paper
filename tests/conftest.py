import pytest

from nwa4587_paper import synth


@pytest.fixture(scope="session")
def synth_h5(tmp_path_factory):
    return synth.write_synthetic_h5(tmp_path_factory.mktemp("h5") / "paperflow.h5")


@pytest.fixture(scope="session")
def synth_eds(tmp_path_factory):
    return synth.write_synthetic_eds(tmp_path_factory.mktemp("eds"))


@pytest.fixture(scope="session")
def synth_tima(tmp_path_factory):
    return synth.write_synthetic_tima(tmp_path_factory.mktemp("tima") / "phases.png")


@pytest.fixture
def small_colormap(monkeypatch):
    """`paper figures` also runs the colormap stage; keep its default 3-minute LUT build out of the tests."""
    from nwa4587_paper import constants as C

    monkeypatch.setattr(C, "COLORMAP", C.ColormapSettings(lut_n=256, n_test=500, cmaps=("jet",)))


@pytest.fixture(scope="session")
def synth_tree(tmp_path_factory):
    """`paper synth` output: results/paperflow.h5, data/eds and data/tima."""
    from nwa4587_paper import cli

    root = tmp_path_factory.mktemp("tree")
    assert cli.main(["synth", str(root)]) == 0
    return root


def make_old_flow(src, dst):
    """Copy a synthetic h5 and strip what karak before 2026-10-07 did not write: the accumulate
    params of hdb, nrm and fp, and clusters/tiled/tile_deferred."""
    import json
    import shutil

    import h5py

    shutil.copy(src, dst)
    with h5py.File(dst, "a") as f:
        flow = json.loads(f.attrs["pipeline_config"]) if str(f.attrs["pipeline_config"]).lstrip().startswith("{") \
            else __import__("yaml").safe_load(f.attrs["pipeline_config"])
        for node in flow["nodes"]:
            if node["id"] in ("hdb", "nrm", "fp"):
                node["params"].pop("accumulate", None)
        f.attrs["pipeline_config"] = json.dumps(flow)
        del f["clusters/tiled/tile_deferred"]
    return dst


@pytest.fixture
def old_flow_h5(synth_h5, tmp_path):
    return make_old_flow(synth_h5, tmp_path / "old_flow.h5")
