# Kidney TCGA EDA And ML Pipeline

This project prepares and analyzes a kidney cancer TCGA expression dataset for teaching and experimentation.

The main dataset file is:

- `kidney_tcga_dataset.csv`

This file is valid row-wise ML data:

- each row is one patient
- `sampleID` identifies the patient
- `gender`, `sample_type`, and `primary_site` are phenotype metadata columns
- each gene is one feature column
- `target` is the cancer subtype label

Because the dataset is extremely wide, many editors make it look "broken" or poorly separated. That is only a display issue. The file parses correctly as CSV.

To make inspection easier, the pipeline also writes:

- `kidney_tcga_dataset_preview.csv`: `sampleID` + phenotype metadata + top 20 variable genes + `target`
- `kidney_tcga_top500_dataset.csv`: `sampleID` + phenotype metadata + top 500 variable genes + `target`
- `analysis_outputs/benchmark_dataset.csv`: `sampleID` + phenotype metadata + top benchmark genes + `target`

## Environment

Use the local virtual environment:

```bash
python3 -m venv .venv
./.venv/bin/pip install pandas numpy matplotlib scikit-learn tqdm umap-learn
```

## Run

Default run:

```bash
./.venv/bin/python eda_ml_pipeline.py
```

Example with custom settings:

```bash
./.venv/bin/python eda_ml_pipeline.py \
  --top-var-genes 1500 \
  --benchmark-feature-count 1000 \
  --pca-components 50 \
  --nonlinear-components 20
```

Enable hyperparameter search:

```bash
./.venv/bin/python eda_ml_pipeline.py --enable-grid-search
```

## What The Pipeline Does

1. Loads `kidney_tcga_dataset.csv`
2. Computes summary statistics and top variable genes
3. Exports readable preview datasets
4. Generates plots for class balance, top variable genes, and PCA explained variance
5. Runs dimensionality reduction comparisons:
   - PCA
   - Truncated SVD
   - t-SNE
   - Isomap
   - Spectral Embedding
   - Kernel PCA
   - UMAP
6. Runs DBSCAN on each 2D embedding
7. Benchmarks ML models using the same selected top-variable-gene feature set
8. Runs targeted grid search for a subset of promising models
9. Logs per-step runtime and saves a pipeline log

## Main Outputs

Key files in `analysis_outputs/`:

- `pipeline.log`: logging output for the run
- `step_timings.csv`: per-step runtime in seconds
- `run_config.json`: saved run configuration
- `eda_summary.json`: dataset summary statistics
- `class_counts.csv`
- `top_variable_genes.csv`
- `feature_summary.csv`
- `pca_features.csv`
- `svd_features.csv`
- `pca_explained_variance.csv`
- `embedding_comparison.csv`
- `model_results.csv`
- `grid_search_results.csv`
- `best_params.json`
- `*_embedding.csv`: one CSV per reduction method
- `class_distribution.png`
- `top_variable_genes.png`
- `pca_explained_variance.png`
- `embedding_comparison.png`
- `dbscan_embedding_comparison.png`

## Engineering Notes

- Logging is written both to stdout and `analysis_outputs/pipeline.log`
- Step durations are recorded in `analysis_outputs/step_timings.csv`
- Optional or expensive steps are isolated so one failure does not kill the full pipeline
- Benchmarking now uses the same selected top-variable-gene feature set used earlier in the pipeline
- Hyperparameters are centralized in `PipelineConfig` and exposed through CLI arguments

## Suggested Teaching Workflow

1. Start with `kidney_tcga_dataset_preview.csv`
2. Inspect `analysis_outputs/eda_summary.json`
3. Review the embedding plots and `embedding_comparison.csv`
4. Compare models in `model_results.csv`
5. Use `grid_search_results.csv` and `best_params.json` for tuning discussion
