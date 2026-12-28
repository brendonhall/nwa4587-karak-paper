"""The `paper notebooks` command and the helpers every notebook's first cell uses.

The notebooks under `notebooks/` are jupytext percent-format `.py` files. `execute` converts
each one, runs it in a fresh `python3` kernel from the repository root and writes HTML.
"""
from __future__ import annotations

import contextlib
import html
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import figures
from .io import DataPaths, MissingInput, MissingPhase, Run

CELL_TIMEOUT_S = 900
KERNEL = "python3"
INSTALL_HINT = "install with `uv sync --group notebooks`"


def _find_notebook_dir(start: Path) -> Path:
    """`notebooks/` next to the nearest `pyproject.toml` at or above `start`; else start/notebooks."""
    for d in (start, *start.parents):
        if (d / "pyproject.toml").is_file() and (d / "notebooks").is_dir():
            return d / "notebooks"
    return start / "notebooks"


NOTEBOOK_DIR: Path = _find_notebook_dir(Path.cwd())


# ----- inside a notebook -----
@dataclass(frozen=True)
class NotebookConfig:
    h5: Path
    data: DataPaths
    out: Path
    tima_offset: tuple[int, int] | None
    with_tima: bool


def config() -> NotebookConfig:
    """Paths from PAPER_H5, PAPER_DATA, PAPER_OUT, PAPER_TIMA_OFFSET and PAPER_WITH_TIMA, with the
    CLI defaults. In a kernel it also makes `display(fig)` draw the figure as a PNG."""
    from .cli import data_paths, tima_offset

    env = os.environ
    offset = env.get("PAPER_TIMA_OFFSET", "").strip()
    _show_figures_as_png()
    return NotebookConfig(h5=Path(env.get("PAPER_H5", "results/paperflow.h5")),
                          data=data_paths(Path(env.get("PAPER_DATA", "data"))),
                          out=Path(env.get("PAPER_OUT", "results")),
                          tima_offset=tima_offset(offset) if offset else None,
                          with_tima=env.get("PAPER_WITH_TIMA", "0") == "1")


def _figure_png(fig) -> bytes:
    """The PNG of a figure; the figure leaves pyplot's list, so figures do not pile up."""
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _show_figures_as_png() -> None:
    """The package forces the Agg backend, under which a kernel shows a Figure as text only."""
    try:
        from IPython import get_ipython
    except ImportError:
        return
    ip = get_ipython()
    if ip is None:
        return
    from matplotlib.figure import Figure

    ip.display_formatter.formatters["image/png"].for_type(Figure, _figure_png)


_SKIPPED: dict[str, str] = {}


@contextlib.contextmanager
def guard(label: str):
    """Print one line and carry on when an optional input is missing; raise anything else."""
    try:
        yield
    except (MissingInput, MissingPhase) as e:
        _SKIPPED[label] = str(e)
        print(f"{label}: skipped ({e})")


class Unavailable:
    """Stands in for a result whose guarded cell was skipped. Any use raises MissingInput, so a
    later guarded cell prints one line too instead of failing with a NameError."""

    def __init__(self, label: str):
        object.__setattr__(self, "_label", label)

    def _raise(self, *_args, **_kw):
        label = object.__getattribute__(self, "_label")
        raise MissingInput(f"'{label}' was skipped: {_SKIPPED.get(label, 'its cell did not run')}")

    __getattr__ = __getitem__ = __iter__ = __len__ = __call__ = _raise


def unavailable(label: str) -> Unavailable:
    """The placeholder to bind before `with guard(label): name = ...`."""
    return Unavailable(label)


def settings(run: Run, params: list[tuple[str, str]]) -> "Table":
    """A table of `node.param` values from the flow. A param the flow lacks shows as 'absent'."""
    rows = {}
    for node, name in params:
        try:
            rows[f"{node}.{name}"] = run.flow_param(node, name)
        except MissingInput:
            rows[f"{node}.{name}"] = "absent"
    return table(rows)


def window(run: Run, name: str) -> str | None:
    """The named window of `constants.WINDOWS`, or None (the whole image) when that window lies
    outside this file's image, as it does on the small synthetic file."""
    from . import explore

    try:
        explore.crop(run, name)
    except ValueError as e:
        if "unknown window" in str(e):
            raise
        h, w = run.geometry.shape_2x
        print(f"window '{name}' lies outside the {h} x {w} image; using the whole image")
        return None
    return name


class Table:
    """Rows as an HTML table in a notebook and as aligned text elsewhere."""

    def __init__(self, columns: list[str], rows: list[list]):
        self.columns, self.rows = columns, rows

    @staticmethod
    def _fmt(v) -> str:
        if v is None:
            return ""
        if isinstance(v, float):
            return f"{v:.4g}" if abs(v) >= 1e4 or (v != 0 and abs(v) < 1e-3) else f"{v:.4f}"
        return str(v)

    def _repr_html_(self) -> str:
        head = "".join(f"<th>{html.escape(c)}</th>" for c in self.columns)
        body = "".join("<tr>" + "".join(f"<td>{html.escape(self._fmt(v))}</td>" for v in r) + "</tr>"
                       for r in self.rows)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    def __repr__(self) -> str:
        cells = [self.columns] + [[self._fmt(v) for v in r] for r in self.rows]
        widths = [max(len(str(r[i])) for r in cells) for i in range(len(self.columns))]
        return "\n".join("  ".join(str(v).ljust(w) for v, w in zip(r, widths)) for r in cells)


def table(data: list[dict] | dict) -> Table:
    """A list of records, a mapping of row name to record, or a flat mapping of name to value."""
    if isinstance(data, dict):
        if data and all(isinstance(v, dict) for v in data.values()):
            cols = list(dict.fromkeys(k for rec in data.values() for k in rec))
            return Table([""] + cols, [[name] + [rec.get(c) for c in cols] for name, rec in data.items()])
        return Table(["name", "value"], [[k, v] for k, v in data.items()])
    cols = list(dict.fromkeys(k for rec in data for k in rec))
    return Table(cols, [[rec.get(c) for c in cols] for rec in data])


# ----- notebook 07: the figures -----
ANALYZE_ORDER = ("workflow", "fingerprints", "xenotime", "pyroxene", "lamellae", "tima")


def analyze_all(run: Run, cfg: NotebookConfig) -> dict[str, object]:
    """`{stage: Result}` with the arguments `paper figures` uses. TIMA runs only when
    `cfg.with_tima`. A stage whose input is missing prints one line and is left out."""
    from . import constants as C

    results: dict[str, object] = {}
    for stage in ANALYZE_ORDER:
        if stage == "tima" and not cfg.with_tima:
            continue
        mod = figures.module(stage)
        kw: dict = {}
        if stage == "tima" and cfg.tima_offset:
            kw = {"dx": cfg.tima_offset[0], "dy": cfg.tima_offset[1]}
        elif stage == "lamellae":
            kw = {"settings": C.LAMELLAE}
        with guard(stage):
            results[stage] = mod.analyze(run, cfg.data, **kw)
    return results


def draw(key: str, results: dict, **style):
    """Figure `key` ("fig1" to "fig8") from its stage's result, or None with one line when that
    stage has no result. Unknown style keys raise TypeError listing the valid keys.

    The figure leaves pyplot's list, so it lives only as long as a name holds it. A TIMA figure
    holds several GB on the real sample. A figure is a reference cycle, so a released one stays
    in memory until the cycle collector runs; draw runs it before it draws."""
    import gc

    import matplotlib.pyplot as plt

    spec = figures.FIGURES[key]
    if spec.stage not in results:
        print(f"{key}: skipped (no result for stage '{spec.stage}')")
        return None
    mod = figures.module(spec.stage)
    gc.collect()
    fig = getattr(mod, spec.function)(results[spec.stage], **style)
    plt.close(fig)
    return fig


def _save(fig, key: str, base: Path) -> None:
    from . import render

    mod = figures.module(figures.FIGURES[key].stage)
    render.save(fig, base, rc=mod.SAVE_RC, close=False, **mod.SAVE_KW)


def save_draft(fig, key: str, cfg: NotebookConfig) -> Path:
    """Write `cfg.out/notebooks/drafts/<stem>.pdf` and `.png` as `paper figures` saves the figure;
    the figure stays open. Returns the PNG path. Never writes under `cfg.out/figures`."""
    d = Path(cfg.out) / "notebooks" / "drafts"
    d.mkdir(parents=True, exist_ok=True)
    base = d / figures.FIGURES[key].stem
    _save(fig, key, base)
    return base.with_suffix(".png")


def same_as_cli(fig, key: str, cfg: NotebookConfig) -> bool | None:
    """Whether `fig`, saved as `paper figures` saves it, has the pixels of
    `cfg.out/figures/<stem>.png`; None when that file is absent."""
    import tempfile

    from . import render

    stem = figures.FIGURES[key].stem
    cli_png = Path(cfg.out) / "figures" / f"{stem}.png"
    if not cli_png.is_file():
        return None
    with tempfile.TemporaryDirectory() as tmp:
        _save(fig, key, Path(tmp) / stem)
        return render.pixel_hash(Path(tmp) / f"{stem}.png") == render.pixel_hash(cli_png)


def style_table(stage: str) -> str:
    """A markdown table of the stage module's STYLE keys and their defaults."""
    lines = ["| key | default |", "|---|---|"]
    for k, v in figures.module(stage).STYLE.items():
        text = repr(v).replace("|", r"\|")      # repr: a copied value reproduces the default
        lines.append(f"| `{k}` | {text} |")
    return "\n".join(lines)


# ----- running the notebooks -----
class NotebookError(RuntimeError):
    """A notebook cell failed. `cell` counts code cells from 1, as Jupyter's execution count does."""

    def __init__(self, stem: str, cell: int, first_line: str, error: str):
        super().__init__(stem, cell, first_line, error)
        self.stem, self.cell, self.first_line, self.error = stem, cell, first_line, error

    def __str__(self) -> str:
        return f"{self.stem} cell {self.cell} ({self.first_line}): {self.error}"


def select(only: list[str] | None) -> list[Path]:
    """The notebooks to run: all `NN_*.py` in order, or those whose number or stem is in `only`."""
    if not NOTEBOOK_DIR.is_dir():
        raise MissingInput(f"notebook directory not found at {NOTEBOOK_DIR}; run `paper notebooks` "
                           "from the repository")
    found = sorted(NOTEBOOK_DIR.glob("[0-9][0-9]_*.py"))
    if not only:
        return found
    picked = []
    for o in only:
        hits = [p for p in found if o in (p.stem, p.stem[:2])]
        if not hits:
            raise MissingInput(f"no notebook '{o}' in {NOTEBOOK_DIR}; notebooks: "
                               f"{', '.join(p.stem for p in found) or 'none'}")
        picked += [p for p in hits if p not in picked]
    return sorted(picked)


def _environment(h5, data_dir, out, tima_offset) -> dict[str, str]:
    from .cli import data_paths

    env = dict(os.environ)
    env.update({
        "PAPER_H5": str(Path(h5).resolve()),
        "PAPER_DATA": str(Path(data_dir).resolve()),
        "PAPER_OUT": str(Path(out).resolve()),
        "PAPER_TIMA_OFFSET": f"{tima_offset[0]},{tima_offset[1]}" if tima_offset else "",
        "PAPER_WITH_TIMA": "1" if data_paths(Path(data_dir)).tima_png is not None else "0",
    })
    return env


def _failure(stem: str, nb) -> NotebookError | None:
    k = 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        k += 1
        for o in cell.get("outputs", []):
            if o.get("output_type") == "error":
                first = next((ln.strip() for ln in cell.source.splitlines() if ln.strip()), "")
                return NotebookError(stem, k, first, f"{o['ename']}: {o['evalue']}")
    return None


def _stalled(stem: str, nb, e: Exception) -> NotebookError:
    """A NotebookError for a timeout or a dead kernel, with the last cell that ran when it is known."""
    k, first = 0, ""
    code = [c for c in nb.cells if c.cell_type == "code"]
    for k, cell in enumerate(code, 1):
        if not cell.get("execution_count") and not cell.get("outputs"):
            first = next((ln.strip() for ln in cell.source.splitlines() if ln.strip()), "")
            break
    else:
        k = 0
    kind = "timed out" if "Timeout" in type(e).__name__ else "kernel died"
    detail = f"{kind} ({str(e).splitlines()[0] if str(e) else type(e).__name__})"
    if k == 0:
        return NotebookError(stem, 0, "cell unknown", detail)
    return NotebookError(stem, k, first, detail)


def execute(only: list[str] | None, h5, data_dir, out, tima_offset,
            report: Callable[[Path], None] | None = None) -> list[Path]:
    """Run the selected notebooks and write `out/notebooks/<stem>.html` for each.

    Stops at the first failing cell with a NotebookError; `report` is called with each HTML path."""
    try:
        import jupytext
        import nbclient
        from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError
        from nbconvert import HTMLExporter
    except ImportError as e:
        raise MissingInput(f"notebook packages not installed ({e}); {INSTALL_HINT}") from None
    paths = select(only)
    root = NOTEBOOK_DIR.parent
    env = _environment(h5, data_dir, out, tima_offset)
    dest = Path(out) / "notebooks"
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for path in paths:
        nb = jupytext.read(path)
        nb.metadata["kernelspec"] = {"name": KERNEL, "display_name": "Python 3", "language": "python"}
        client = nbclient.NotebookClient(nb, kernel_name=KERNEL, timeout=CELL_TIMEOUT_S,
                                         resources={"metadata": {"path": str(root)}})
        try:
            client.execute(env=env)
        except CellExecutionError:
            err = _failure(path.stem, nb)
            if err is None:
                raise
            raise err from None
        except (CellTimeoutError, DeadKernelError) as e:
            raise _stalled(path.stem, nb, e) from None
        body, _ = HTMLExporter().from_notebook_node(nb)
        target = dest / f"{path.stem}.html"
        target.write_text(body, encoding="utf-8")
        written.append(target)
        if report:
            report(target)
    return written
