# Notebooks

Seven notebooks walk through the karak pipeline on the NWA 4587 section, from the raw maps to
the paper figures. Each notebook reads `paperflow.h5` and shows one stage of the flow. You can
run them cell by cell, change a setting and look at the result.

## Set up

```bash
uv sync --group notebooks
```

Get `paperflow.h5` (2.2 GB) into `results/` in one of two ways.

- Run `uv run paper karak`. It takes about 45 minutes on a CPU.
- Copy a shared file. It lies in the Dropbox folder
  `Projects/izawa/karak_runs/handoff-2026-12-21/nwa4587-karak-paper_results/`.

The raw element PNGs and the TIMA raster are optional. `uv run paper data --from PATH` puts
the 21 PNGs and the mask under `data/eds`. The TIMA raster goes to `data/tima/phases.png`.
Without the PNGs, notebook 07 skips Figs 1 and 7 and prints one line for each. It draws the
other figures.

## Open a notebook

The notebooks are jupytext `.py` files. No `.ipynb` is in git. Start JupyterLab from the
repository root and give the three paths as absolute paths. A kernel starts in the folder of
its notebook, so the relative defaults do not work in Lab.

```bash
PAPER_H5=$PWD/results/paperflow.h5 PAPER_DATA=$PWD/data PAPER_OUT=$PWD/results uv run jupyter lab
```

In Lab, right-click a `.py` file in `notebooks/` and choose Open With > Notebook.
The first cell of every notebook calls `notebooks.config()`. It reads `PAPER_H5`,
`PAPER_DATA` and `PAPER_OUT`. Their defaults are `results/paperflow.h5`, `data` and `results`,
relative to the current directory.

## The notebooks

Times and peak memory come from one run on a 16-core machine with an RTX 4090 (not used) and
32 GB of RAM. Each notebook ran alone with `uv run paper notebooks --only NN`. The memory is
the peak resident set of the whole process tree.

| Notebook | Shows | Needs | Time | Peak RAM |
|---|---|---|---|---|
| `01_load_and_mask.py` | the load and mask steps | `paperflow.h5` | 33 s | 4.6 GB |
| `02_denoise_and_normalize.py` | denoise and normalize | `paperflow.h5` | 229 s | 0.8 GB |
| `03_pca.py` | PCA scores and loadings | `paperflow.h5` | 84 s | 4.7 GB |
| `04_clusters.py` | tiles, rare phases, noise | `paperflow.h5` | 5 s | 1.1 GB |
| `05_phase_splits.py` | each phase split | `paperflow.h5`; the PNGs for 1x splits | 56 s | 2.8 GB |
| `06_phases_and_fingerprints.py` | names, Table 2, Fig 2 | `paperflow.h5` | 20 s | 4.0 GB |
| `07_figures.py` | Figs 1 to 8 and Tables 1 to 4 | `paperflow.h5`; the PNGs for Figs 1 and 7; the TIMA raster for Figs 3 to 5 | 304 s | 13.5 GB |
| `07_figures.py` without TIMA | Figs 1, 2, 6, 7 and 8 | `paperflow.h5`; the PNGs | 146 s | 4.4 GB |

No notebook needs a GPU. The first 07 row includes the TIMA stage. The second 07 row ran with `--data` set to a folder that holds `eds` and no `tima`.

## Change a figure

Notebook 07 draws each figure twice. The first cell draws it with the defaults. The second
cell draws it with `STYLE_FIG1` to `STYLE_FIG8`, an empty dictionary that you fill. A table
above each dictionary lists the valid keys and their defaults. A misspelled key raises a
`TypeError` that lists the valid keys.

1. Put a key in the dictionary, for example `STYLE_FIG1 = {"fig_w": 7.0}`.
2. Run the cell and look at the figure.
3. Uncomment the line below it: `notebooks.save_draft(fig, "fig1", cfg)`.
   It writes a PDF and a PNG to `results/notebooks/drafts/`.
4. Send the dictionary to the maintainer, or open a pull request that changes the `STYLE`
   dictionary of the stage module.

The notebook never writes to `results/figures/`, which the manuscript reads. Only
`paper figures` writes there.
Each default cell stores `same_as_cli` for its figure. It is true when the default draw equals
the figure of `paper figures`. The Checks cell at the end of the notebook prints all of them.

## The TIMA switch

The TIMA stage decodes a 10,800 by 14,736 pixel raster. It peaks at 13.5 GB of RAM in notebook 07, so use
it on a machine with 32 GB. `paper notebooks` sets `PAPER_WITH_TIMA=1` when `data/tima`
holds a raster. In Lab, set `WITH_TIMA = True` in the cell of notebook 07 that sets `WITH_TIMA`, or set
`PAPER_WITH_TIMA=1` before you start Lab. Without TIMA, Figs 3 to 5 print "skipped" and the
other figures draw.

## Run all notebooks

```bash
uv run paper notebooks                 # all seven, about 12 minutes
uv run paper notebooks --only 03 07    # chosen notebooks
```

The command writes one HTML file per notebook to `results/notebooks/` and prints one `wrote`
line for each. It stops at the first failing cell and names the notebook and the cell.

## The rendered copy

The HTML of the seven notebooks, run on the real data, is in the Dropbox folder
`Projects/izawa/karak_runs/nwa4587_paper_2026-10-07_cpu/notebooks/`. Open the files in a
browser. They hold the output of every cell.
