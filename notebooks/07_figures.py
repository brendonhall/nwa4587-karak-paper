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
# # 07 Figures
#
# This notebook draws every figure of the paper with the functions `paper figures` calls. Each
# stage is analysed once. Each figure is then drawn with its defaults, and again with a style
# dictionary that you can fill. A saved draft goes to `OUT/notebooks/drafts/`. The notebook never
# writes into `OUT/figures/`, which the manuscript reads. A changed default goes back into the
# stage module through a pull request.

# %%
import dataclasses

from IPython.display import Markdown, display

from nwa4587_paper import notebooks, tables, tima
from nwa4587_paper.io import Run

cfg = notebooks.config(); run = Run.open(cfg.h5)

# %% [markdown]
# The TIMA stage draws Figs 3, 4 and 5. It needs the TIMA raster under `data/tima`, and it
# peaks at 13.5 GB of RAM. `paper notebooks` turns it on when the raster is present.

# %%
# TIMA peaks at 13.5 GB of RAM: set WITH_TIMA = True only on a machine with 32 GB
WITH_TIMA = cfg.with_tima
cfg = dataclasses.replace(cfg, with_tima=WITH_TIMA)
same = {}

# %% [markdown]
# ## Analysis
#
# One call analyses every stage with the arguments `paper figures` uses. A stage whose input is
# missing prints one line, and its figures print one line each further down. Figs 1 and 7 need
# the elemental PNGs under `data/eds`.
#
# A crop change reruns that stage's `analyze`. For example
# `results["pyroxene"] = pyroxene.analyze(run, cfg.data, crops=(r0, r1, c0, c1))` takes about
# 60 s, and `results["tima"] = tima.analyze(run, cfg.data, fig5_window=(x0, y0, size))` takes
# about 114 s. `xenotime.analyze` takes `pad` (default 80) and `lamellae.analyze` takes `window`
# (default 800).

# %%
results = notebooks.analyze_all(run, cfg)

# %% [markdown]
# ## Table 1: flow parameters

# %%
notebooks.table(dict(tables.table1_rows(run)))

# %% [markdown]
# ## Table 2: phase abundances
#
# %%
notebooks.table(tables.table2_rows(run))

# %% [markdown]
# ## Tables 3 and 4: comparison with TIMA
#
# Table 3 pairs each pipeline phase with its TIMA phase. Table 4 gives the agreement for each
# phase. Both need the TIMA stage. `paper tima` writes them under `OUT/tables`.

# %%
tima_result = results.get("tima")
if tima_result is None: print("tima: skipped (no result for stage 'tima')")
else: display(notebooks.table(tima.table3_rows(tima_result.keys)))

# %%
if tima_result is not None:
    display(notebooks.table(tima.table4_rows(tima_result.numbers["split"]["per_phase"])))

# %% [markdown]
# ## Fig 1: the workflow
#
# The five steps from the jet-coloured PNG export to the named phases. It needs the elemental PNGs.

# %%
fig = None
fig = notebooks.draw("fig1", results)
if fig is not None:
    display(fig)
    same["fig1"] = notebooks.same_as_cli(fig, "fig1", cfg)

# %% [markdown]
# The style keys of `workflow` and their defaults:

# %%
display(Markdown(notebooks.style_table("workflow")))

# %%
STYLE_FIG1 = {}   # keys from the table above, for example {"fig_w": 7.0}
fig = None          # release the figure above before drawing the next one
fig = notebooks.draw("fig1", results, **STYLE_FIG1)
if fig is not None: display(fig)

# %%
# notebooks.save_draft(fig, "fig1", cfg)   # writes OUT/notebooks/drafts/, never OUT/figures/

# %% [markdown]
# ## Fig 2: phase fingerprints
#
# The mean of every denoised channel for each phase.

# %%
fig = None
fig = notebooks.draw("fig2", results)
if fig is not None:
    display(fig)
    same["fig2"] = notebooks.same_as_cli(fig, "fig2", cfg)

# %% [markdown]
# The style keys of `fingerprints` and their defaults:

# %%
display(Markdown(notebooks.style_table("fingerprints")))

# %%
STYLE_FIG2 = {}   # keys from the table above, for example {"fig_w": 7.0}
fig = None          # release the figure above before drawing the next one
fig = notebooks.draw("fig2", results, **STYLE_FIG2)
if fig is not None: display(fig)

# %%
# notebooks.save_draft(fig, "fig2", cfg)   # writes OUT/notebooks/drafts/, never OUT/figures/

# %% [markdown]
# ## Fig 3: karak and TIMA phase maps
#
# The two phase maps side by side, in the colours of the TIMA correspondence.

# %%
fig = None
fig = notebooks.draw("fig3", results)
if fig is not None:
    display(fig)
    same["fig3"] = notebooks.same_as_cli(fig, "fig3", cfg)

# %% [markdown]
# The style keys of `tima` and their defaults:

# %%
display(Markdown(notebooks.style_table("tima")))

# %%
STYLE_FIG3 = {}   # keys from the table above, for example {"fig_w": 7.0}
fig = None          # release the figure above before drawing the next one
fig = notebooks.draw("fig3", results, **STYLE_FIG3)
if fig is not None: display(fig)

# %%
# notebooks.save_draft(fig, "fig3", cfg)   # writes OUT/notebooks/drafts/, never OUT/figures/

# %% [markdown]
# ## Fig 4: agreement with TIMA
#
# Where the two maps agree, and the agreement for each phase.

# %%
fig = None
fig = notebooks.draw("fig4", results)
if fig is not None:
    display(fig)
    same["fig4"] = notebooks.same_as_cli(fig, "fig4", cfg)

# %% [markdown]
# The style keys of `tima` and their defaults:

# %%
display(Markdown(notebooks.style_table("tima")))

# %%
STYLE_FIG4 = {}   # keys from the table above, for example {"fig_w": 7.0}
fig = None          # release the figure above before drawing the next one
fig = notebooks.draw("fig4", results, **STYLE_FIG4)
if fig is not None: display(fig)

# %%
# notebooks.save_draft(fig, "fig4", cfg)   # writes OUT/notebooks/drafts/, never OUT/figures/

# %% [markdown]
# ## Fig 5: the pyroxene window
#
# Pigeonite and augite in karak and in TIMA, in the window with the most pyroxene.

# %%
fig = None
fig = notebooks.draw("fig5", results)
if fig is not None:
    display(fig)
    same["fig5"] = notebooks.same_as_cli(fig, "fig5", cfg)

# %% [markdown]
# The style keys of `tima` and their defaults:

# %%
display(Markdown(notebooks.style_table("tima")))

# %%
STYLE_FIG5 = {}   # keys from the table above, for example {"fig_w": 7.0}
fig = None          # release the figure above before drawing the next one
fig = notebooks.draw("fig5", results, **STYLE_FIG5)
if fig is not None: display(fig)

# %%
# notebooks.save_draft(fig, "fig5", cfg)   # writes OUT/notebooks/drafts/, never OUT/figures/

# %% [markdown]
# ## Fig 6: the xenotime callout
#
# The largest xenotime grain on BSE, the phase map, and the Y and P intensities.

# %%
fig = None
fig = notebooks.draw("fig6", results)
if fig is not None:
    display(fig)
    same["fig6"] = notebooks.same_as_cli(fig, "fig6", cfg)

# %% [markdown]
# The style keys of `xenotime` and their defaults:

# %%
display(Markdown(notebooks.style_table("xenotime")))

# %%
STYLE_FIG6 = {}   # keys from the table above, for example {"fig_w": 7.0}
fig = None          # release the figure above before drawing the next one
fig = notebooks.draw("fig6", results, **STYLE_FIG6)
if fig is not None: display(fig)

# %%
# notebooks.save_draft(fig, "fig6", cfg)   # writes OUT/notebooks/drafts/, never OUT/figures/

# %% [markdown]
# ## Fig 7: the pyroxene refinement
#
# The pyroxene split at 2x and at 1x, and the Ca / (Ca + Mg) ratios. It needs the elemental PNGs.

# %%
fig = None
fig = notebooks.draw("fig7", results)
if fig is not None:
    display(fig)
    same["fig7"] = notebooks.same_as_cli(fig, "fig7", cfg)

# %% [markdown]
# The style keys of `pyroxene` and their defaults:

# %%
display(Markdown(notebooks.style_table("pyroxene")))

# %%
STYLE_FIG7 = {}   # keys from the table above, for example {"fig_w": 7.0}
fig = None          # release the figure above before drawing the next one
fig = notebooks.draw("fig7", results, **STYLE_FIG7)
if fig is not None: display(fig)

# %%
# notebooks.save_draft(fig, "fig7", cfg)   # writes OUT/notebooks/drafts/, never OUT/figures/

# %% [markdown]
# ## Fig 8: exsolution lamellae
#
# The exsolution lamellae in the pyroxene grains: where they lie, their orientation and their spacing.

# %%
fig = None
fig = notebooks.draw("fig8", results)
if fig is not None:
    display(fig)
    same["fig8"] = notebooks.same_as_cli(fig, "fig8", cfg)

# %% [markdown]
# The style keys of `lamellae` and their defaults:

# %%
display(Markdown(notebooks.style_table("lamellae")))

# %%
STYLE_FIG8 = {}   # keys from the table above, for example {"fig_w": 7.0}
fig = None          # release the figure above before drawing the next one
fig = notebooks.draw("fig8", results, **STYLE_FIG8)
if fig is not None: display(fig)

# %%
# notebooks.save_draft(fig, "fig8", cfg)   # writes OUT/notebooks/drafts/, never OUT/figures/

# %% [markdown]
# ## Checks
#
# Each figure drawn with its defaults has the pixels of the file `paper figures` wrote. A figure
# whose file is absent shows `None`. The comparison runs in each figure's first cell, so the
# notebook holds one figure at a time.

# %%
# Checks: True or None for every figure drawn with its defaults
print(same)
assert all(v in (True, None) for v in same.values()), same
