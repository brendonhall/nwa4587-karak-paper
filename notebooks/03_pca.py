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
# # 03 PCA
#
# The `pca` step rotates the normalized channels of the mineral pixels into principal
# components. It keeps the first components that together explain the variance threshold,
# and never fewer than the minimum count. The HDF5 holds no PCA scores, so this notebook fits
# the PCA again the way karak fits it (about 80 s and 5 GB on the full sample).

# %%
import numpy as np
from IPython.display import display

from nwa4587_paper import explore, notebooks
from nwa4587_paper.io import Run

cfg = notebooks.config(); run = Run.open(cfg.h5)

# %%
notebooks.table({k: run.flow_param("pca", k) for k in
                 ("n_components", "variance_threshold", "min_components", "subsample_fraction", "random_state")})

# %%
pca = notebooks.unavailable("pca")
with notebooks.guard("pca"):
    pca = explore.pca_scores(run)

# %% [markdown]
# ## Explained variance
#
# The dark bars are the components that the clustering used.

# %%
with notebooks.guard("scree"):
    display(explore.show_scree(pca))

# %% [markdown]
# ## Loadings
#
# Each row is one component used. Red and blue mark the elements that pull it up and down.

# %%
with notebooks.guard("loadings"):
    display(explore.show_loadings(pca))

# %% [markdown]
# ## Score map
#
# Change `COMPONENT` to map another component. Components count from 0.

# %%
COMPONENT = 0

# %%
with notebooks.guard("score map"):
    display(explore.show_maps({f"PC{COMPONENT + 1} score": explore.score_map(run, pca, COMPONENT)}))

# %% [markdown]
# ## Checks

# %%
# Checks: the refitted variance ratio matches the one karak stored
stored = run.node("clusters/pca_variance_ratio")[:]
with notebooks.guard("checks"):
    assert np.allclose(pca.variance_ratio[:stored.size], stored, rtol=0, atol=1e-4)
    assert pca.n_used == int(run.attr("clusters", "n_pca_components_used"))
