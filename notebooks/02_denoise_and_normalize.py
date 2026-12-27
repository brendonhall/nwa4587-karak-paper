# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 02 Denoise and normalize
#
# The `dn` step filters every channel to suppress counting noise while it keeps phase edges.
# The `nrm` step then scales each channel over the mineral pixels, so that every element
# weighs the same in the PCA. The next cell lists the settings this run used.

# %%
from IPython.display import display

from nwa4587_paper import explore, notebooks
from nwa4587_paper.io import Run

cfg = notebooks.config(); run = Run.open(cfg.h5)

# %%
notebooks.table({**{f"dn.{k}": run.flow_param("dn", k) for k in ("method", "sigma_spatial", "niter")},
                 **{f"nrm.{k}": run.flow_param("nrm", k) for k in ("method", "accumulate")}})

# %% [markdown]
# ## Channel statistics before and after the filter
#
# Mean, standard deviation and the 1st and 99th percentile of each channel over the mineral
# pixels. The script reads one channel at a time.

# %%
raw_stats = explore.channel_stats(run, "raw")
notebooks.table(raw_stats)

# %%
dn_stats = explore.channel_stats(run, "denoised")
notebooks.table(dn_stats)

# %% [markdown]
# ## One channel before and after the filter
#
# Change `WINDOW` and `ELEMENT` to look elsewhere.

# %%
WINDOW = notebooks.window(run, "xenotime")
ELEMENT = "Y"
rows, cols = explore.crop(run, WINDOW)

# %%
raw = run.cube("raw", (rows, cols), [ELEMENT])[:, :, 0]
denoised = run.cube("denoised", (rows, cols), [ELEMENT])[:, :, 0]
display(explore.show_before_after(raw, denoised, (f"{ELEMENT} raw", f"{ELEMENT} denoised")))

# %% [markdown]
# ## Denoise the crop again
#
# Put any denoise setting in `PARAMS`, for example `{"niter": 3}`. An empty dictionary
# reruns the flow's settings. The filter sees only the crop, so pixels near the crop edge
# can differ from the stored result.

# %%
PARAMS = {}

# %%
raw_crop, stored_crop, new_crop = explore.rerun_denoise(run, WINDOW, **PARAMS)
i = run.element_order.index(ELEMENT)
display(explore.show_before_after(stored_crop[:, :, i], new_crop[:, :, i], ("stored denoised", "rerun")))

# %% [markdown]
# ## Normalized channels
#
# karak stored the mean and standard deviation it used for each channel, and the normalized
# cube is the denoised cube minus that mean, divided by that standard deviation. karak summed
# these statistics in the precision that `nrm.accumulate` names. In float32 they differ a little
# from the float64 statistics above, so the normalized means lie near 0 but not at 0.

# %%
norm_stats = notebooks.unavailable("normalized")
with notebooks.guard("normalized"):
    norm_stats = explore.channel_stats(run, "normalized")

# %%
with notebooks.guard("normalized"):
    means, stds = run.node("normalized/means")[:], run.node("normalized/stds")[:]
    display(notebooks.table({el: {"denoised mean": dn_stats[el]["mean"], "stored mean": float(means[k]),
                                  "denoised std": dn_stats[el]["std"], "stored std": float(stds[k]),
                                  "normalized mean": norm_stats[el]["mean"],
                                  "normalized std": norm_stats[el]["std"]}
                             for k, el in enumerate(run.element_order)}))

# %% [markdown]
# ## Checks

# %%
# Checks: over the mineral pixels, the normalized channels are the denoised channels scaled by
# the stored means and standard deviations
with notebooks.guard("checks"):
    for k, el in enumerate(run.element_order):
        assert abs(norm_stats[el]["mean"] - (dn_stats[el]["mean"] - means[k]) / stds[k]) < 1e-3, el
        assert abs(norm_stats[el]["std"] - dn_stats[el]["std"] / stds[k]) < 1e-3, el
