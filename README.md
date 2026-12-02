# Adjacent-Layer Balance-Aware Neural Spectral Capacity

CS5491 course project — Anqi Xiang, Ruixi Wang and Hanyi Jiang.

This Python repository reproduces the main study of architecture-only Transformer ranking and resource-constrained selection. The primary method is the permutation-referenced **excess adjacent-layer penalty at lambda=0.5**. It uses architecture specifications only: no model weights, data batches, gradients or model training.

The small development improvement does **not** generalize to the frozen final panel. All prespecified controls and unfavorable results are retained.

## Structure

```text
student_score.py          Primary score(config) and ablation(config)
reproduce.py              One command for tests, development and saved-final replay
requirements.txt          Standard-library core environment
requirements-plots.txt    Locked optional report-figure environment
src/                      Adjacent/global and excess-capacity scoring
experiments/              Evaluation, calibration, selection and integrity checks
tests/                    39 method/evaluator tests + 2 source-integrity checks
course_starter/           Unchanged course code and permitted development archive
protocols/                Historical development protocol and frozen final protocol
results/development/      Compact development reference tables
results/final/            Frozen predictions, saved outcomes and final reference metrics
results/report_tables/    Compact CSV exports of report Tables 1-6
results/figures/          Three high-resolution report figures
provenance/               Freeze evidence and package checksums
```

All executable source files are ordinary `.py` files. Core evaluation needs no notebook, GPU, API key or network access. Report plotting requires the separately locked plotting environment, installed once. Modules and functions document their purpose; complex functions also describe inputs, outputs and edge cases. Inline comments explain only essential numerical and data-isolation decisions. The original course files and historical freeze archive are preserved verbatim for provenance.

The exploratory FFN, direction and local-normalization methods are not part of this main-study package. Their original local records remain outside this folder.

## Method

Let Psi_l be the original course NSC capacity of layer l, S0 their sum, and mu their mean.

- D_adj: mean squared adjacent capacity difference normalized by mu.
- CV2: population variance normalized by mu squared.
- Random-permutation reference: 2L/(L-1) * CV2.
- D_excess: max(0, D_adj - reference).
- Primary score: S0 / (1 + 0.5 * D_excess).

Excess is exactly zero for one or two layers; all-zero capacities are safe; lambda zero recovers original NSC. The permutation expectation is an exact identity, while penalizing its positive excess is an experimental heuristic.

The provided `ablation(config)` removes the permutation reference at the same lambda=0.5. Separate comparisons include adjacent lambda=0.1, global CV2 lambda=1, original NSC, the provided positional example, archived total parameter count, reference FLOPs and uniform random selection. Matched-strength and sparse-global controls are retained.

The original archive schema, including memory, adaptive embeddings and `pre_lnorm=false`, is preserved. The scoring approximation omits embeddings, normalization, biases and vocabulary output terms. Reference FLOPs use the starter's fixed 384-key convention and are not measured latency or total model FLOPs. Parameter budgets use archived total counts; overlapping components are not summed.

## Environment and data preparation

Recommended and tested: **Python 3.12.3 on Windows**. The core uses only the
standard library and supports Python 3.9+. The locked optional plotting
environment requires Python 3.11+; Python 3.12.3 is recommended for the full workflow.

Small specifications, resources, split IDs and development labels are included in
`course_starter/data/`. The completed final evaluation's saved record is included
separately in `results/final/`. No data download or preprocessing is required.
**Training is not applicable:** these are specification-only heuristic scores.
No API keys or other credentials are needed.

Windows PowerShell, from this repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B reproduce.py --output outputs/core_run
```

To reproduce report figures as well, install the separately pinned dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-plots.txt
.\.venv\Scripts\python.exe -B reproduce.py --with-plots --output outputs/report_run
```

Linux/macOS equivalent:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -r requirements-plots.txt
.venv/bin/python -B reproduce.py --with-plots --output outputs/report_run
```

No `.ipynb` notebook is required. All executable sources are `.py` files.

The later commands use `python` as shorthand for the selected environment's Python.
Use the same interpreter for dependency installation and execution. Inputs are
resolved relative to the repository, so execution does not depend on the working
directory. Every explicit output directory must be new or empty.

## Reproduce all main results

```powershell
python -B reproduce.py
```

Expected final message: `PASS: final-code all`. The command:
1. Verifies package checksums and runs 39 method/evaluator tests, 2 source-integrity checks and safe starter checks.
2. Reproduces the fixed development grid, matched-strength controls, 30 predefined repeated splits, size control and budget experiments.
3. Reconstructs every frozen final score from architecture specifications and fixed coefficients, then recomputes metrics using the saved outcome record.
4. Writes combined result tables. With `--with-plots`, also recreates all three report figures.

Outputs go to a new `outputs/run-TIMESTAMP/` folder. Existing sources and reference results are never overwritten.

```text
outputs/run-TIMESTAMP/
  development/           Regenerated development results and detailed selection traces
  final/                 Replayed final metrics and the primary changed-pair case
  summary/ranking.csv    All 26 development/final ranking rows
  summary/budget_selection.csv
                         All 224 full-panel selection rows, including random
  summary/tables.md      Readable main comparisons
  summary/report_tables/  Tables 1-6 as CSV, including the same-lambda ablation
  figures/               Figures 1-2 as PNG, PDF, SVG
  figures/diagnostics/    Figure 3, no grid, 6480 x 2400 PNG at 600 dpi, PDF, SVG
  *.log                  Step logs
  validation.json        Status, Python version and measured runtime
```

The 2026-12-02 full run with all three plots took 25.71 seconds on the tested Windows machine (Python 3.12.3); runtimes vary by hardware and cache state. The revised workflow records measured stage times in `validation.json`; typical estimates are shown below and vary by machine. Dependency installation time is separate. Training is unnecessary. Detailed per-pair and selected-set traces are generated on demand instead of inflating the included reference data.

To choose another new empty output directory:

```powershell
python -B reproduce.py --output outputs/my_run
```

Individual stages:

```powershell
python -B reproduce.py --stage check
python -B reproduce.py --stage development
python -B reproduce.py --stage final
python -B reproduce.py --stage plots --output outputs/figures_only
```

`--stage final` means **saved-result replay**, not a new final evaluation. There is no option to supply or read the original `final_labels.json`.

To use the main interface directly with the course evaluator on development:

```powershell
python -B course_starter/evaluate.py --split development --student student_score.py --output outputs/interface_development.json
```

Create `outputs/` first if running only that direct command. The unified command creates its output directories automatically. Numerical evaluation itself does not depend on plotting libraries.

## Exact result-to-command map

These commands reproduce existing results; they do not introduce a new formula,
coefficient grid or final-label evaluation. Reuse the generated files rather than
rerunning one command for each row of the table.

```powershell
python -B reproduce.py --stage check --output outputs/check_run
python -B reproduce.py --stage development --output outputs/dev_run
python -B reproduce.py --stage final --output outputs/final_run
python -B reproduce.py --stage plots --output outputs/figures_only
```

| Report item | Stage | Output | Expected result |
|---|---|---|---|
| Controlled mathematical and numerical checks | check | Step logs and validation.json | 41 tests plus safe starter checks pass |
| Development rho, tau-b, ties and size control | development | development/full_ranking.csv | 14 method rows; primary rho 0.9699249925, tau 0.8626262626 |
| All predefined development coefficient choices | development | development/lambda_grid.csv, calibration.csv | 18 grid rows; primary lambda=0.5 |
| Equal-strength and sparse-global ablations | development | development/strength_grid.csv, calibration.csv | Fixed target strengths; calibration tolerance 1e-12 |
| Repeated-development stability | development | development/repeated_ranking.csv, stability_summary.json, split_assignments.json | The same 30 recorded splits; training-side coefficient selection only |
| Development budget selection | development | development/full_budget_selection.csv, selected_sets.csv | 120 full-panel rows including random; 10M/k=1 primary PPL 37.6009628343 |
| Frozen final metrics and budget selection | final | final/ranking.csv, final/budget_selection.csv | 12 ranking and 104 budget rows; primary rho 0.9658685869 |
| Final primary changed-pair case | final | final/primary_changed_pairs.json | Exactly one harmful reversal, no corrections |
| Development pair-change figure | plots | figures/pairwise_ranking_changes.png, .pdf, .svg | All-pair counts adjacent 3/3, excess 4/1; controlled counts 0/1, 1/1 |
| Figure 3 calibration and stability | plots | figures/diagnostics/Figure3_no_grid_600dpi.png, .pdf, .svg | 30 development splits; fixed excess 9/19/2, train-selected excess 5/22/3 |
| Tables 1-6 in report order | all | summary/report_tables/table_1.csv through table_6.csv | Same-lambda ablation, matched controls, stability, all budget baselines and verified checks |
| Development/final comparison figure | plots | figures/development_final_changes.png, .pdf, .svg | Final counts adjacent 1/4, excess 0/1 |

Approximate CPU times, excluding installation: checks 5–10 seconds; development
20–40 seconds; saved-final replay 2–5 seconds; figures 10–25 seconds. The complete
`--with-plots` run normally fits within roughly one to two minutes on the tested machine;
the actual observed runtime is always recorded.

Plotting can also read a particular regenerated run instead of packaged tables:

```powershell
python -B experiments/plot_results.py --results outputs/report_run --output outputs/replotted
```

Figure 3 can also be regenerated alone:

```powershell
python -B experiments/plot_diagnostics.py --output outputs/diagnostics_only
```

Its source tables are saved development calibration and repeated-split summaries;
no predictive coefficient fitting or outcome-label access occurs during plotting.
Times New Roman is used when installed; other systems may use Matplotlib's serif
fallback with identical numerical data. All three report figures omit background grid lines. Figures 1-2 retain
their original data, colors, bar hatching, labels and panel layout. Each figure is saved as 600-dpi PNG plus vector PDF and SVG. Captions,
`plotted_data.csv` and `figure_provenance.json` retain the exact plotted counts,
input checksums, font, library version and rendering time. Development figures are
explicitly exploratory; the second figure also shows the frozen negative result.

## Evaluation protocol

The benchmark has 200 specifications with the prescribed 100-development/100-final split. Only development labels enter coefficient selection. The fixed grid is {0, 0.1, 0.25, 0.5, 1, 2}; maximum training Spearman is used, breaking exact ties toward the smaller coefficient.

Metrics use negative perplexity as quality, 12-significant-digit score canonicalization, average-rank Spearman and Kendall tau-b with ties. Size-controlled pairs have identical hidden width and min(total)/max(total)>=0.90.

Budgets are 10M, 20M, 30M and 50M total parameters, with k=1 and k=3. Each setting uses 200 selection/tie-breaking trials with seed 202627+budget+k. Uniform random selection is without replacement. Regret is best selected recorded perplexity minus the feasible optimum. Infeasible pools are reported explicitly.

Repeated development splits are overlapping subsets of previously inspected development records, so they are descriptive stability checks rather than independent confirmation. Synthetic reorderings are controlled sensitivity tests and have no measured trained perplexities.

## Main results

| Method | Development rho | Development tau-b | Final rho | Final tau-b |
|---|---:|---:|---:|---:|
| Original NSC | 0.969745 | 0.861414 | 0.965941 | 0.843232 |
| Adjacent penalty, lambda=0.1 | 0.969877 | 0.861414 | 0.965629 | 0.842020 |
| Direct adjacent ablation, lambda=0.5 | 0.969205 | 0.859798 | 0.965293 | 0.840808 |
| Primary excess penalty, lambda=0.5 | 0.969925 | 0.862626 | 0.965869 | 0.842828 |
| Global CV2 penalty, lambda=1 | 0.970309 | 0.861818 | 0.965737 | 0.843232 |
| Provided positional example | 0.970069 | 0.865051 | 0.968977 | 0.853333 |

The primary method corrects four and harms one development pair. It corrects zero and harms one final pair. Size-controlled tau-b is unchanged from NSC on both splits.

In development, 10M/k=1 improves selected perplexity from 39.541755 to 37.600963, matching the feasible optimum. The other seven full-panel budget outcomes are unchanged. On final, all eight budget outcomes match NSC, with no additional selection benefit.

## Freeze and data integrity

The original final evaluation occurred once, after the method/code and predictions were frozen on 2026-11-23. This repository preserves that chronology and its negative result. Packaging is not a new method freeze or a new evaluation.

`provenance/frozen_before_final.zip` holds the historical source snapshot. The verifier reads archive members only to check digests; it neither extracts nor executes the archived final-evaluation program. The archive and active data directory contain no original final-label file.

`results/final/recorded_outcomes.csv` is the saved record from the completed evaluation. It is used only to replay fixed final metrics. Development routines never read it. Historical receipt/journal paths document the original machine; execution does not depend on those paths.

The final replay verifies all 18 historical frozen source/input hashes, chronology, all 1,200 frozen method scores, 12 ranking rows and 104 budget rows. Expanded scorer documentation is permitted only when the executable AST is unchanged; two dedicated tests confirm that changed constants, operators or branches are still rejected. It also exports the single harmful primary reversal as `final/primary_changed_pairs.json`, without refitting the method.

The starter checker is invoked through a safe wrapper that skips only its attempt to hash the absent original final-label file. All other course checks are preserved.

## Release scope

This local upload candidate integrates the later report presentation: the direct
lambda=0.5 ablation, the Params/FLOPs selection columns and Figure 3. Scoring
formulas, chosen coefficients, course inputs, archived outcomes and the historical
freeze evidence are unchanged. Table 1's development ablation is obtained from the
original fixed grid; its final counterpart is an existing frozen prediction.
The report table exporter checks that positional, adjacent lambda=0.1, global
lambda=1 and direct adjacent lambda=0.5 have the same best-selected PPL as excess
in every listed budget setting. Tables include all these baseline PPLs and regrets.

Full run output folders, virtual environments, caches, report drafts and exploratory
methods are excluded from the upload. The package contains compact reference
tables and three figure PNGs; running the documented commands regenerates all figures and detailed traces.

Report previews: [Figure 1](results/figures/figure_1.png), [Figure 2](results/figures/figure_2.png), [Figure 3](results/figures/figure_3.png).

## Online submission

Public repository: https://github.com/yhxx529478-creator/nsc-balance-aware

This repository contains the final main-study code and reference results.
Submit the public repository URL together with the exact final commit hash or
the `final` tag to Canvas. The tag identifies the final report version; the
commit hash is visible on the corresponding GitHub commit page. Grading uses
that specific revision.

Files listed in `provenance/package_manifest.json`, plus that manifest itself,
form the reproducible submission. Virtual environments, generated output folders,
caches, credentials and report drafts are excluded. No API credentials, model
weights or external data downloads are required for core evaluation.

## References

- Zhu, Zhao and Lu. *Neural Spectral Capacity: Measuring and Designing Architectures from Network Specification Alone*. https://arxiv.org/abs/2609.23087
- Javaheripi et al. *LiteTransformerSearch: Training-free Neural Architecture Search for Efficient Language Models*. NeurIPS 2022. https://arxiv.org/abs/2203.02094
- Dai et al. *Transformer-XL: Attentive Language Models beyond a Fixed-Length Context*. ACL 2019. https://aclanthology.org/P19-1285/
