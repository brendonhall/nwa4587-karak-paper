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
# # 04 Clusters
#
# The `hdb` step cuts the image into square tiles and runs HDBSCAN on the PCA scores of each
# tile. Clusters with similar fingerprints merge across tiles into one phase. The `rare` step
# clusters the still unassigned pixels again with more sensitive settings to find small phases.
# The `knn` step gives each remaining noise pixel the phase that most of its nearest neighbours
# in PCA space carry. The next cell lists the settings this run used.

# %%
from IPython.display import display

from nwa4587_paper import explore, notebooks
from nwa4587_paper.io import Run

cfg = notebooks.config(); run = Run.open(cfg.h5)

# %%
notebooks.table({f"{node}.{k}": run.flow_param(node, k) for node, k in
                 [("hdb", "tile_size"), ("hdb", "min_cluster_size"), ("hdb", "min_samples"),
                  ("hdb", "merge_threshold"), ("rare", "min_cluster_size"), ("rare", "merge_threshold"),
                  ("knn", "k")]})

# %% [markdown]
# ## The tile grid
#
# The map is the cleaned label map. Each box is one tile with its id.

# %%
with notebooks.guard("tiles"):
    display(explore.show_tiles(run))

# %%
tiles = notebooks.unavailable("tiles")
with notebooks.guard("tiles"):
    tiles = explore.tile_summary(run)
    display(notebooks.table(tiles))

# %% [markdown]
# ## One tile
#
# The tile with the most mineral pixels is the default. Change `TILE` to any id in the table.
# The panels show the raw HDBSCAN labels (noise in black), the cleaned labels and the
# membership probability.

# %%
TILE = notebooks.unavailable("tiles")
with notebooks.guard("tile"):
    TILE = max(tiles, key=lambda t: t["n_pixels"])["id"]

# %%
with notebooks.guard("tile"):
    display(explore.show_tile(run, TILE))

# %% [markdown]
# ## Noise before and after the cleanup
#
# The share of mineral pixels that carry no phase label, in the raw HDBSCAN labels and in the
# cleaned labels. Both maps are read inside the mineral mask.

# %%
noise_raw = int((run.raw_labels[run.mask] == -1).sum())
noise_clean = int((run.labels[run.mask] == -1).sum())
notebooks.table({"noise pixels, raw labels": noise_raw, "noise pixels, cleaned labels": noise_clean,
                 "raw share (%)": 100 * noise_raw / run.n_mineral_pixels,
                 "cleaned share (%)": 100 * noise_clean / run.n_mineral_pixels})

# %% [markdown]
# ## Membership probability
#
# HDBSCAN's confidence in each raw label. Low values sit at phase boundaries and in noise.

# %%
display(explore.show_maps({"membership probability": run.probabilities}, cmap="magma"))

# %% [markdown]
# ## Checks

# %%
# Checks: every mineral pixel lies in one tile, and the cleanup removed noise
assert noise_clean < noise_raw
with notebooks.guard("checks"):
    assert sum(t["n_pixels"] for t in tiles) == run.n_mineral_pixels
