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
# # 06 Phases and fingerprints
#
# The `names` step gives each cluster a mineral name, and the split nodes add the names of the
# phases they create. The `fp` step records each phase's fingerprint: the mean and standard
# deviation of every denoised channel over its pixels. This notebook shows the named map, the
# abundances of Table 2, one phase in detail and the fingerprints of Fig 2.

# %%
import json

from IPython.display import display

from nwa4587_paper import explore, fingerprints, notebooks
from nwa4587_paper.io import Run

cfg = notebooks.config(); run = Run.open(cfg.h5)

# %%
notebooks.settings(run, [("fp", "similarity_threshold"), ("fp", "accumulate")])

# %% [markdown]
# ## The named phase map

# %%
display(explore.show_phase_map(run))

# %% [markdown]
# ## Abundances
#
# Pixels and share of the mineral pixels for every phase with pixels, largest first. These are
# the rows of Table 2.

# %%
rows = explore.abundance_table(run)
notebooks.table(rows)

# %% [markdown]
# ## One phase
#
# The largest phase is the default. Change `PHASE` to any name in the `phase` column above.
# The map shows the phase's largest connected region over the BSE image.

# %%
PHASE = rows[0]["phase"]
summary = explore.phase_summary(run, PHASE)
notebooks.table({k: summary[k] for k in ("label", "name", "n_pixels", "pct_of_mineral")})

# %%
notebooks.table([dict(zip(("row0", "col0", "height", "width", "n_pixels"), r)) for r in summary["regions"]])

# %%
display(explore.show_phase(run, PHASE, summary["regions"][0][:4] if summary["regions"] else None))

# %% [markdown]
# ## Fingerprints (Fig 2)
#
# The same function draws Fig 2 for the paper. It reads the whole denoised cube once.

# %%
fp = fingerprints.analyze(run, cfg.data)
display(fingerprints.figure_fingerprints(fp))

# %% [markdown]
# ## The 1x pyroxene map
#
# The `pyx` split labels pigeonite and augite on the full-resolution grid, because the
# exsolution lamellae are narrower than one working pixel. This map shows the 1x labels.

# %%
display(explore.show_phase_map(run, notebooks.window(run, "pyroxene"), scale="1x"))

# %% [markdown]
# ## Checks

# %%
# Checks: the abundance table equals Table 2 in numbers.json when that file exists
numbers = cfg.out / "numbers.json"
if numbers.exists():
    table2 = json.loads(numbers.read_text())["tables"]["phases"]
    assert {r["phase"]: (r["label"], r["pixels"]) for r in rows} == \
        {k: (v["label"], v["pixels"]) for k, v in table2.items()}
    assert all(abs(r["pct"] - table2[r["phase"]]["pct"]) < 1e-9 for r in rows)
assert sum(r["pixels"] for r in rows) <= run.n_mineral_pixels
