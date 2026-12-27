"""Shared image rendering: phase colours and the BSE grey."""
from __future__ import annotations

import hashlib
import types
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb

from . import constants as C


def colorize(labels: np.ndarray, keys: dict[int, str]) -> np.ndarray:
    """Float RGB (H, W, 3): the palette colour per label, grey for a label without a palette entry,
    the unassigned colour for -1."""
    out = np.empty(labels.shape + (3,), np.float64)
    out[...] = C.PALETTE_FALLBACK_COLOR
    out[labels == -1] = to_rgb(C.UNASSIGNED_COLOR)
    for lab in np.unique(labels):
        color = C.PALETTE.get(keys.get(int(lab), ""))
        if lab != -1 and color is not None:
            out[labels == lab] = to_rgb(color)
    return out


def bse_gray(bse: np.ndarray) -> np.ndarray:
    """BSE as grey RGB (H, W, 3), clipped to [0, 1] at C.BSE_DISPLAY_MAX."""
    g = np.clip(np.asarray(bse, np.float64) / C.BSE_DISPLAY_MAX, 0, 1)
    return np.repeat(g[:, :, None], 3, axis=2)


def style(defaults: dict, overrides: dict) -> types.SimpleNamespace:
    """Merge style overrides into defaults; reject keys not in defaults."""
    for key in overrides:
        if key not in defaults:
            raise TypeError(
                f"unknown style key '{key}'; valid keys: {', '.join(defaults)}"
            )
    return types.SimpleNamespace(**{**defaults, **overrides})


def save(fig, base: Path, rc: dict | None = None, *, close: bool = True, **savefig_kw) -> None:
    """Write base.pdf and base.png at 300 dpi on white, then close fig unless close=False.
    rc: matplotlib rc params in force while saving (a stage module's SAVE_RC)."""
    import matplotlib.pyplot as plt

    base = Path(base)
    kw = {"dpi": 300, "facecolor": "white", **savefig_kw}
    with plt.rc_context(rc or {}):
        fig.savefig(base.with_suffix(".pdf"), **kw)
        fig.savefig(base.with_suffix(".png"), **kw)
    if close:
        plt.close(fig)


def pixel_hash(png: Path) -> str:
    """sha256 of the decoded RGBA pixels and shape; ignores PNG metadata."""
    from PIL import Image

    with Image.open(png) as im:
        arr = np.asarray(im.convert("RGBA"))
    h = hashlib.sha256()
    h.update(repr(arr.shape).encode())
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()
