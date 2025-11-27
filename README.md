# DModE – Differential Modification Explorer

> A batteries-included Python package and CLI for differential RNA/DNA modification and expression analyses.

## Table of contents
- [Overview](#overview)
- [Key features](#key-features)
- [Installation](#installation)
- [Data & metadata requirements](#data--metadata-requirements)
- [Quickstart](#quickstart)
- [Command reference](#command-reference)
- [HTML reports](#html-reports)
- [Python API](#python-api)
- [Sample data & testing](#sample-data--testing)
- [Development](#development)
- [License](#license)

## Overview
DModE (Differential Modification Explorer) bundles preprocessing, statistical testing, and visualization for long-read RNA/DNA modification studies. It consumes per-sample Modkit BED tables (or already merged count matrices), annotates them with GTF features, performs differential analyses with `pydeseq2` + custom statistics, and ships a CLI that mirrors the full workflow. Every run can optionally generate a single, navigable HTML report covering plots, tables, and comparisons.

## Key features
- Gene- and transcript-level basic QC: PCA/UMAP, violin & bar plots, RMBase intersections, metagene profiles.
- Differential modification calling with SLIM/BH multiple-testing correction, volcano plots, and significance tables.
- Differential gene/transcript expression using DESeq2 logic (via `pydeseq2`) plus MA plots, heatmaps, and correlation matrices.
- Integrated expression + modification workflows (gene or transcript level) with correlation plots linking both modalities.
- Automatic `dmode_report.html` generation that groups outputs by analysis and modification/comparison for easy browsing.
- Python API (`DmodE` class) for notebooks and scripted analyses besides the CLI interface.

## Installation
1. **Prerequisites**: Python 3.10+ (development happens on 3.12), a compiler toolchain, and system packages required by `pydeseq2`/`statsmodels`.
2. **Clone the repo**:
   ```bash
   git clone https://github.com/stegiopast/dmode.git
   cd dmode
   ```
3. **Create an environment (optional but recommended)**:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   ```
4. **Install DModE and dependencies**:
   ```bash
   pip install -e .
   ```
   Use `pip install -e .[dev]` once we publish optional extras, or add your preferred tooling (e.g., `black`, `ruff`).

The CLI entry point `dmode` becomes available after installation. To upgrade, pull the repo and rerun `pip install -e .`.

## Data & metadata requirements
- **Modkit BED / count matrices**: Gene or transcript level output from ONT modkit or equivalent. Differential expression workflows accept featureCounts/Salmon tables.
- **Metadata**: Tab-separated file with at least `File` and `Condition` columns (`Sample` is required for count matrices). Example:
  ```tsv
  File    Sample  Condition
  /data/run1/sample1.mod.bed Sample1 control
  /data/run2/sample2.mod.bed Sample2 treated
  ```
- **Reference levels**: One or more control conditions passed via `--reference_levels` (modification/expression) or `--reference_level` (expression-only commands).
- **Annotation**: GTF covering the genome/transcriptome used for alignment (`--gtf-file` is mandatory for every workflow).
- **Output directory**: All plots, tables, logs, and reports are written under the path provided via `--output_folder`. Each run also writes `dmode_progress.log` summarizing progress.

## Quickstart
### 1. Gene-level exploratory statistics
```bash
dmode gene_basic_statistics \
  --metadata data/metadata_gene.tsv \
  --gtf-file references/gencode.v48.basic.annotation.gtf \
  --output_folder results/gene_basic_stats \
  --modification m6A Cm
```
Outputs PCA/UMAP plots, violin/bar charts, RMBase overlaps, and modification distributions for the requested modifications (or all detected ones if `--modification` is omitted).

### 2. Differential gene modification calling
```bash
dmode diff_gene_modification \
  --metadata data/metadata_gene.tsv \
  --reference_levels control \
  --gtf-file references/gencode.v48.basic.annotation.gtf \
  --output_folder results/diff_gene_mod \
  --alpha 0.01 \
  --p_value_correction SLIM
```
Generates volcano plots per chromosome, tables of significant loci/genes, and (optionally) per-modification breakdowns. Use `--data-files ... --conditions ... --samplenames ...` when you prefer explicit file lists over metadata sheets.

### 3. Integrated expression + modification workflow
```bash
dmode diff_gene_expression_and_modification \
  --metadata_count_file data/featurecounts_metadata.tsv \
  --metadata_modkit_bed_file data/modkit_metadata.tsv \
  --reference_levels control \
  --gtf-file references/gencode.v48.basic.annotation.gtf \
  --output_folder results/integrated \
  --alpha_modification 0.01 \
  --alpha_expression 0.01
```
This command orchestrates DESeq2-style expression analysis, differential modification calling, scatter/correlation plots linking the two layers, and an aggregated HTML report.

Use `--help` on any subcommand for the exhaustive argument list; every parser supports metadata files **or** explicit file lists, optional chromosome/gene filters, and per-modification subsetting.

## Command reference
| Command | Purpose | Typical outputs |
| --- | --- | --- |
| `gene_basic_statistics` | Exploratory QC on gene-level modification tables. | PCA/UMAP, violin/bar plots, RMBase intersections. |
| `transcript_basic_statistics` | Same as above but computed on transcript-level inputs. | PCA/UMAP, distribution plots, RMBase overlap. |
| `metagene_plot` | Builds metagene coverage profiles from gene-level Modkit BEDs. | Metagene coverage curves per modification type. |
| `diff_gene_modification` | Gene-level differential modification across conditions. | Volcano plots, significant loci & gene tables. |
| `diff_transcript_modification` | Transcript-level differential modification with transcript annotations. | Volcano plots, significant transcript tables. |
| `diff_gene_expression` | Differential gene expression using `pydeseq2`. | MA/volcano plots, pairwise & global heatmaps, correlation plots. |
| `diff_transcript_expression` | Transcript-level DE workflow mirroring the gene-level outputs. | MA/volcano plots, heatmaps, correlations. |
| `diff_gene_expression_and_modification` | Joint gene-level expression + modification analysis. | All DE plots, modification results, correlation/scatter summaries. |
| `diff_transcript_expression_and_modification` | Joint transcript-level analysis. | Same as above for transcripts. |

All commands accept `--modification` (subset of `{m6A, Am, Ino, pseU, Um, Gm, Cm, m5C}`) and share `--output_folder` for deterministic output layouts.

## HTML reports
Running any CLI command writes plots/tables under `--output_folder` and, unless disabled in code, invokes `dmode.report.generate_report.generate_html_report`. The generated `dmode_report.html`:
- scans every analysis subfolder for PNG/SVG plots,
- groups results by analysis → modification/comparison → plot type,
- embeds descriptive titles (PCA, MA plot, volcano, etc.),
- provides a responsive, Bootstrap-based UI with cards linking to each analysis and click-to-zoom plots.

Open the file directly in your browser or regenerate it manually:
```python
from dmode.report.generate_report import generate_html_report
report = generate_html_report('results/diff_gene_mod')
print(report)
```
See `REPORT_GENERATION.md` for an in-depth walkthrough.

## Python API
Prefer notebooks or custom automation? Use the `DmodE` class directly:
```python
from dmode import DmodE, gtf_to_df

metadata = "./test_samplesheet.tsv"
dme = DmodE(metadata=metadata, reference_levels=["10"])

# Preprocess and run the differential modification workflow
dme.Preprocess_Data(coverage_filter=20, mod_freq_filter=10)
results = dme.Diff_mod_expression()

# Annotate significant genes/positions
gtf_df = gtf_to_df("/path/to/annotation.gtf")
significant = dme.Extract_significant_genes(gtf_df, ref_level="10", cond_level="14", alpha=0.05)
```
The API mirrors the CLI: preprocess data, run `Diff_mod_expression`, then annotate positions/genes or generate plots programmatically (see `DmodE_jupyter_example.py`).

## Sample data & testing
- `test_samplesheet.tsv` and `test_samplesheet_re.tsv` provide minimal metadata examples for BED/count files.
- Large integration-test datasets are kept outside the repo to keep the Git history slim. If you have access, place the `dmode_TEST/` folder alongside the project root (default path `/home/johannes/dmode_TEST`) so local tests can find the raw inputs.
- Use the lightweight smoke test to verify report generation without large data:
  ```bash
  python test_report_generation.py
  ```
  It fabricates analysis folders, populates them with dummy plots, and ensures an HTML report is produced.

## Development
- Formatters: the project targets Black 88 columns (`pyproject.toml`), so run `black .` before opening a PR.
- Testing: at the moment we rely on integration scripts (`test_report_generation.py`) and manual CLI runs. Please add unit tests when adding new modules.
- Contribution workflow:
  1. Fork and create a feature branch.
  2. Install locally via `pip install -e .` and ensure commands/tests succeed.
  3. Update documentation (README/report guide) whenever you add or rename CLI flags/outputs.
  4. Open a PR describing the change and sample outputs.

## License
Distributed under the [MIT License](LICENSE). Contributions are welcome under the same terms.
