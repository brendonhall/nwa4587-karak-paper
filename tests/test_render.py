import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgb
from PIL import Image, PngImagePlugin

from nwa4587_paper import constants as C, render


def test_colorize_palette_unassigned_and_unknown():
    labels = np.array([[3, -1], [99, 3]])
    rgb = render.colorize(labels, {3: "Plagioclase"})
    assert rgb.shape == (2, 2, 3) and rgb.dtype.kind == "f"
    np.testing.assert_allclose(rgb[0, 0], to_rgb(C.PALETTE["Plagioclase"]))
    np.testing.assert_allclose(rgb[1, 1], to_rgb(C.PALETTE["Plagioclase"]))
    np.testing.assert_allclose(rgb[0, 1], to_rgb(C.UNASSIGNED_COLOR))
    np.testing.assert_allclose(rgb[1, 0], C.PALETTE_FALLBACK_COLOR)


def test_colorize_key_without_palette_entry_falls_back():
    rgb = render.colorize(np.array([[5]]), {5: "No Such Phase"})
    np.testing.assert_allclose(rgb[0, 0], C.PALETTE_FALLBACK_COLOR)


def test_bse_gray_clips_and_repeats():
    bse = np.array([[-0.2, 0.25, 0.9]], np.float32)
    g = render.bse_gray(bse)
    assert g.shape == (1, 3, 3)
    np.testing.assert_allclose(g[0, :, 0], [0.0, 0.25 / C.BSE_DISPLAY_MAX, 1.0])
    np.testing.assert_array_equal(g[..., 0], g[..., 1])
    np.testing.assert_array_equal(g[..., 0], g[..., 2])


def test_style_merges_and_rejects_unknown():
    s = render.style({"title_pt": 8, "width_in": 7.0}, {"title_pt": 10})
    assert (s.title_pt, s.width_in) == (10, 7.0)
    with pytest.raises(
        TypeError, match="unknown style key 'titel_pt'; valid keys: title_pt, width_in"
    ):
        render.style({"title_pt": 8, "width_in": 7.0}, {"titel_pt": 10})


def test_save_writes_pdf_and_png_and_closes(tmp_path):
    fig = plt.figure()
    render.save(fig, tmp_path / "f")
    assert (tmp_path / "f.pdf").stat().st_size > 0
    assert (tmp_path / "f.png").stat().st_size > 0
    assert not plt.fignum_exists(fig.number)


def test_save_close_false_keeps_figure_open(tmp_path):
    fig = plt.figure()
    render.save(fig, tmp_path / "f", close=False)
    assert (tmp_path / "f.png").stat().st_size > 0
    assert plt.fignum_exists(fig.number)
    plt.close(fig)


def test_pixel_hash_ignores_metadata(tmp_path):
    arr = np.random.default_rng(0).integers(0, 255, (4, 5, 4), dtype=np.uint8)
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.fromarray(arr, "RGBA").save(a)
    info = PngImagePlugin.PngInfo()
    info.add_text("Software", "other")
    Image.fromarray(arr, "RGBA").save(b, pnginfo=info)
    assert a.read_bytes() != b.read_bytes()
    assert render.pixel_hash(a) == render.pixel_hash(b)
    arr[0, 0, 0] ^= 1
    Image.fromarray(arr, "RGBA").save(tmp_path / "c.png")
    assert render.pixel_hash(tmp_path / "c.png") != render.pixel_hash(a)
