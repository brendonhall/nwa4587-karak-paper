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
# # 05 Phase splits
#
# After the clustering, a few phases hold two minerals that the clustering could not tell
# apart. Each split node moves part of one parent phase into one or two new phases. A
# `split_threshold` node uses a rule on channel values, a `split_gmm` node fits a Gaussian
# mixture to a few features, and a `split_hires` node fits one to a feature read from the
# full-resolution (1x) maps. This notebook shows each split in the order the flow ran them.

# %%
from IPython.display import Markdown, display

from nwa4587_paper import explore, notebooks
from nwa4587_paper.io import MissingInput, Run

cfg = notebooks.config(); run = Run.open(cfg.h5)

# %% [markdown]
# Change `WINDOW` to see the maps elsewhere. `None` shows the whole image.

# %%
WINDOW = notebooks.window(run, "xenotime")

# %% [markdown]
# ## The splits
#
# For each node: its settings from the flow, the label map before and after it inside the
# window, and a histogram of each feature over the parent phase with the recorded thresholds or
# component means as red lines. A `split_hires` node shows its feature only when the raw PNGs
# are under `data/eds`.

# %%
for node_id in run.split_node_ids:
    view = explore.split_view(run, node_id, cfg.data)
    display(Markdown(f"### `{node_id}`: {view.kind} of phase {view.record['parent']}"))
    display(notebooks.table({k: v for k, v in view.params.items() if k != "note"}))
    display(explore.show_split(view, WINDOW))

# %% [markdown]
# ## Move a threshold
#
# This reruns the first threshold split on the window with the rule in `RULE`. The default is
# the flow's rule. Edit a value in it, for example raise a threshold, and run the next cell.

# %%
NODE = RULE = notebooks.unavailable("rerun")
with notebooks.guard("rerun"):
    NODE = next((n for n in run.split_node_ids if run.split_record(n)["stage"] == "split_threshold"), None)
    if NODE is None:
        raise MissingInput("this flow has no split_threshold node")
    RULE = run.flow_param(NODE, "rule")
    print(NODE, RULE)

# %%
with notebooks.guard("rerun"):
    stored, new = explore.rerun_split(run, NODE, WINDOW, rule=RULE)
    print(f"{int((stored != new).sum())} pixels in the window change label")
    display(explore.show_before_after(stored, new, ("stored labels", f"rerun: {RULE}")))

# %% [markdown]
# ## Checks

# %%
# Checks: the after-map of the last split is the cleaned label map
view = explore.split_view(run, run.split_node_ids[-1], cfg.data)
assert (view.after == run.labels).all()
assert set(map(int, view.after[view.moved])) <= {int(x) for x in view.record["new_labels"]}
