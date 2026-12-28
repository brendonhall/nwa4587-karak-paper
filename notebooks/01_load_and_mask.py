# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 01 Load and mask
#
# karak reads one jet-coloured PNG per element and turns each colour back into an intensity.
# The `src` step trims the header band and keeps every second pixel, so all later steps work on
# the working (2x) grid. The `msk` step marks the sample pixels; every later step sees only these
# mineral pixels. The next cell lists the settings this run used.

# %%
import dataclasses

from IPython.display import display

from nwa4587_paper import explore, notebooks
from nwa4587_paper.io import Run

cfg = notebooks.config(); run = Run.open(cfg.h5)

# %%
notebooks.table({f"{node}.{name}": run.flow_param(node, name) for node, name in
                 [("src", "header_trim_px"), ("src", "downsample_factor"), ("src", "exclude_elements"),
                  ("msk", "min_object_size"), ("msk", "valid_mask_path")]})

# %% [markdown]
# ## Geometry and elements
#
# The working grid is the 2x grid. The 1x grid is the full PNG resolution that the hires
# pyroxene split reads.

# %%
notebooks.table({**dataclasses.asdict(run.geometry),
                 "pixel size 1x (um)": run.geometry.pixel_size_um_1x,
                 "pixel size 2x (um)": run.geometry.pixel_size_um_2x})

# %%
notebooks.table({"n_elements": len(run.element_order), "elements": ", ".join(run.element_order)})

# %% [markdown]
# ## Every element channel
#
# Each panel is one raw channel, scaled between its 1st and 99th percentile.

# %%
display(explore.show_channels(run, run.element_order, stage="raw", panel_w=1.8, panel_h=1.8, cols=5))

# %% [markdown]
# ## BSE image

# %%
display(explore.show_maps({"BSE": run.bse}, cmap="gray"))

# %% [markdown]
# ## Valid and mineral masks
#
# The valid mask comes with the data. The mineral mask removes small objects from it.
# The table holds the counts and coverage that karak stored with the masks.

# %%
display(explore.show_maps({"valid": run.node("masks/valid")[:], "mineral": run.mask}, cmap="gray"))

# %%
notebooks.table({k: v for k, v in run.node("masks").attrs.items() if k != "mask_config"})

# %% [markdown]
# ## A closer look
#
# Change `WINDOW` to `(row0, col0, height, width)` in working pixels, or to a name in
# `constants.WINDOWS`. Change `ELEMENTS` to any names from the element list above.

# %%
WINDOW = notebooks.window(run, "xenotime")
ELEMENTS = ["Y", "P", "Ca"]

# %%
display(explore.show_channels(run, ELEMENTS, WINDOW))

# %% [markdown]
# ## Checks

# %%
# Checks: the mask pixel counts equal the counts stored with the masks
assert int(run.mask.sum()) == int(run.attr("masks", "n_mineral_pixels"))
assert int(run.node("masks/valid")[:].sum()) == int(run.attr("masks", "n_valid_pixels"))
assert run.mask.size == int(run.attr("masks", "n_total_pixels"))
