# BAMPS

**Bacterial AMR Modelling and Prediction Suite**

[![Release](https://img.shields.io/badge/release-v0.1.0-blue)](https://github.com/Benizao1980/BAMPS/releases/tag/v0.1.0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25107745.svg)](https://doi.org/10.5281/zenodo.25107745)

BAMPS is a small, reproducible toolkit for building, validating and applying antimicrobial-resistance phenotype prediction models from bacterial genome-derived feature matrices.

The package supports quantitative MIC regression and categorical resistance prediction. It is deliberately feature-agnostic: models can use curated AMR determinants, GWAS-derived features, pangenome features, or combinations of these.

## Scope

BAMPS contains the reusable modelling framework only. Species- and manuscript-specific data processing, GWAS interpretation and figure-generation scripts belong in companion analysis repositories. The worked *Acinetobacter baumannii* analysis is maintained separately in [Acinetobacter-resistance-architectures](https://github.com/Benizao1980/Acinetobacter-resistance-architectures).

## Core workflow

1. Build an AMR determinant matrix from assemblies with `run_amrfinder.py` (optional).
2. Train per-antibiotic regression or classification models with `train_model.py`.
3. Tune supported models with `tune_model.py`.
4. Apply saved models with `predict.py` or `predict_all.py`.
5. Evaluate quantitative MIC predictions with `evaluate_mic_predictions.py`.

See the [quickstart](docs/quickstart.md), [input formats](docs/input_formats.md) and [supported interface](docs/supported_interface.md).

## Installation

Python 3.10+ is recommended. The repository provides source scripts and dependency specifications. The editable-install command below is retained from the development documentation; the published v0.1.0 archive is source-only, and an executable installed package has not yet been verified. See [requirements.txt](requirements.txt) and [environment.yml](environment.yml).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

For AMRFinderPlus feature extraction, install NCBI AMRFinderPlus separately and ensure `amrfinder` is available on `$PATH`.

## Minimal example

```bash
python scripts/train_model.py \
  --feature-table examples/toy_example/features.tsv \
  --mic-file examples/toy_example/phenotypes.tsv \
  --task regression \
  --classifier ridge \
  --model-dir outputs/example/models \
  --plot-dir outputs/example/plots \
  --self-test
```

The toy data are synthetic and exist only to test file formats and command execution. This is the existing documented example, not a newly verified execution result.

## Reproducibility

For publication-grade analyses, retain the exact input feature matrix, phenotype table, command line, random seed, model metadata and software environment. Feature selection must be performed using training data only when evaluating held-out or external samples.

## Citation

**Authors:** Ben Pascoe, Evangelos Mourkas and Madison Paige Goforth.

Pascoe, B., Mourkas, E., & Goforth, M. P. (2026). *BAMPS: Bacterial AMR Modelling and Prediction Suite* (v0.1.0). Zenodo. [10.5281/zenodo.25107746](https://doi.org/10.5281/zenodo.25107746).

[Published release](https://github.com/Benizao1980/BAMPS/releases/tag/v0.1.0) · [All versions](https://doi.org/10.5281/zenodo.25107745) · [Citation metadata](CITATION.cff). Cite the exact version or commit used.

## Licence

GPL-3.0-only. See [LICENSE](LICENSE).

## Status

BAMPS is pre-1.0 research software. Interfaces may change while the API and test coverage are consolidated.

The [v0.1.0 release](https://github.com/Benizao1980/BAMPS/releases/tag/v0.1.0) archives source scripts, documentation and synthetic fixtures, not an installed wheel, unpublished data or trained models. The recorded release smoke check covered seven script-help invocations; the separate synthetic fixture test was deselected. These checks do not establish predictive validity or equivalence to historical manuscript executions. Manuscript-specific provenance is maintained separately.
