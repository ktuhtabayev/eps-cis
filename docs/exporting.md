# Exporting

Every export reads the same tables and figures (ADR-020). From the command line
(`eps-cis run --export all -o exports/run`), from Python or from the desktop application:

```python
from pathlib import Path

from eps_cis.data import resolve_dataset
from eps_cis.export import ExportOptions, export_result
from eps_cis.services.analysis import compare_readings, k_sweep
from eps_cis.services.experiment import run_experiment

run = run_experiment(dataset=resolve_dataset("default"))
options = ExportOptions(readings=compare_readings(run.dataset), sweep=k_sweep(run.dataset))
export_result(run, Path("exports/run"), options=options)  # every format
export_result(run, Path("exports/run"), ["xlsx", "html"])  # tables.xlsx and report.html
```

| Path | Content |
|---|---|
| `csv/<table>.csv` | one table per file, UTF-8 with a byte-order mark, exact values |
| `run.json` | every table, the configuration and its hash, the versions, R and D |
| `report.md` | the tables as Markdown, ⚠ for a non-literal reading |
| `latex/<table>.tex` | booktabs tables with captions and labels |
| `tables.xlsx` | the tables on sheets named and coloured like the six-object example, a colour legend |
| `figures/` | PNG and SVG of the map, r, the sizes, the ε-windows, the strips, every object's sphere and every iteration; `iteration-spheres.gif` |
| `report.html` | one self-contained page with the tables, the figures (SVG) and the legend |
| `datasets/selected.dat|csv`, `reduced.dat|csv` | R and D = E₀ \ R in the author's lab layout |

Every table names the six-object example sheet it mirrors. CSV and JSON are deterministic: the same run gives
byte-identical files. For samples above 60 objects the m × m tables are left out of the text
reports and the per-iteration blocks of every export; above 400 objects the m × m tables are left
out altogether.

## The article's material

`eps-cis article` writes `exports/article/` — tables as LaTeX, CSV and Markdown; figures as PDF,
SVG and 300 dpi PNG for a one-column and a two-column layout; `numbers.json` with every number the
article quotes; `README.md` with what produced each file ([The article](article.md), ADR-029).
