**Submission experiments**

These commands write isolated runs under `results/submission/`. They do not replace
the paper's historical figures, numbers or expected results. The current group
mapping is a conservative provisional comparison, pending author review.

From the analysis repository:

```bash
uv run paper experiment audit --config experiments/submission/config.json
uv run paper experiment tima --config experiments/submission/config.json
uv run paper experiment pass2 --config experiments/submission/config.json
uv run paper experiment baselines --config experiments/submission/config.json
```

Use `--method kmeans_11`, `kmeans_16`, `gmm_11`, `gmm_16`, or `global_sampled`
to execute just one baseline condition. Without it, the fixed matrix launches
fresh subprocesses sequentially. The practical workflow comparison does not
isolate tiling from its larger fitting population. No causal tiling claim is
authorized by these results alone.

Paths resolve relative to `config.json`. The default configuration refers to the
adjacent karak checkout's historical run/cache. Its files must be deposited or
regenerated before this becomes a portable release. The audit checks their hashes,
upstream recipes and coordinate order against the frozen HDF5. It does not claim
the historical dirty source tree is fully recoverable from a commit hash.

Each invocation receives a new directory. A `complete.json` marker is written only
after the experiment returns successfully. Scientific review can remain pending
even when computation completes. Read the status/limitations in `metrics.json`.
Failed runs retain `manifest.json` and an exception log but no completion marker.
Do not select a run merely because its timestamp is newest.

The TIMA comparison uses the geometric overlap of the upscaled karak valid polygon
and the TIMA raster. There is no separate TIMA specimen mask. The exclusive
exclusion ledger applies karak reasons first, then TIMA reasons, alphabetically
within each source; marginal counts also show overlapping exclusions. The split
and merged scores use the same mask. Registration sensitivity uses a separate
mask valid and evaluable at all nine offsets. Its scores must not be compared
with the main score as if the populations were identical.

Unqualified xenotime identification, independent validation, and the physical
meaning of native chemical sampling remain author-evidence questions in
`interpretation_history.md`. `landmarks.csv` is intentionally empty until
structural landmarks are measured. No landmarks or spectra have been invented.

The legacy `paper figures` command still produces the historical asset set.
Submission packaging and manuscript integration follow after scientific review
and release verification. Do not import provisional experiment numbers into the
manuscript through the historical importer.
