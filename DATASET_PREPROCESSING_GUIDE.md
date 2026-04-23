# Kidney TCGA Dataset Preprocessing Guide

This document explains how the kidney cancer dataset in this project was created from the raw expression and phenotype files. It is intended to be distributed with the dataset so students can understand exactly what each row, column, and label means.

## Overview

The final machine-learning dataset is:

- `kidney_tcga_dataset.csv`

In this file:

- each row is one patient sample
- `sampleID` identifies the patient sample
- `gender`, `sample_type`, and `primary_site` are phenotype metadata fields carried over from the phenotype table
- each gene column is one numeric feature
- `target` is the cancer subtype label

There is also a companion label file:

- `kidney_tcga_labels.csv`

This file contains:

- `sampleID`
- the original disease name from the phenotype table
- the shortened target code used in modeling

## Raw Input Files

The preprocessing script uses two raw source files:

1. `Tcga Target Gtex Gene FPKM.gz`
   - gene expression matrix
   - rows are genes
   - columns are samples

2. `Tcga Target GTEX Phenotype.txt`
   - phenotype and annotation table
   - contains disease names and study metadata for each sample

## Goal Of The Preprocessing

The objective was to create a clean kidney cancer classification dataset from TCGA by:

1. keeping only TCGA samples
2. keeping only primary tumor samples
3. connecting each expression sample to its phenotype row
4. keeping only three kidney cancer types
5. mapping long disease names to standard TCGA-style short labels
6. exporting a student-friendly CSV with one patient per row

## Sample ID Logic

Sample IDs follow a TCGA barcode-style format such as:

`TCGA-GL-8500-01`

The preprocessing script uses two checks:

1. The sample ID must start with `TCGA-`
   - this removes GTEx and other non-TCGA sources

2. The fourth barcode segment must begin with `01`
   - this identifies primary tumor samples
   - in the script, this is checked with:
     - split the barcode on `-`
     - inspect the fourth segment
     - keep the sample if the first two characters are `01`

So a sample is kept only if it is both:

- a TCGA sample
- a primary tumor sample

## How Expression Data Was Filtered

The raw expression matrix originally has:

- genes as rows
- samples as columns

The script reads the header row of the matrix and keeps only those sample columns whose IDs:

- start with `TCGA-`
- pass the primary tumor rule
- also appear in the filtered phenotype label table

After that filtering step, only the matched kidney tumor samples remain.

## How Phenotype Data Was Filtered

The phenotype file was filtered using these rules:

1. `_study` must equal `TCGA`
2. the disease must be one of the selected kidney cancer diseases
3. the sample ID must also pass the primary tumor rule

The script uses the phenotype column:

- `primary disease or tissue`

and the sample identifier column:

- `sampleID` if present
- otherwise `sample`

This fallback exists because some phenotype tables use `sampleID` while others use `sample`.

## Cancer Types And Label Mapping

Only these three kidney cancer diseases were kept:

| Original disease name | Target code |
| --- | --- |
| `Kidney Clear Cell Carcinoma` | `KIRC` |
| `Kidney Papillary Cell Carcinoma` | `KIRP` |
| `Kidney Chromophobe` | `KICH` |

These codes are standard TCGA abbreviations:

- `KIRC` = Kidney Renal Clear Cell Carcinoma
- `KIRP` = Kidney Renal Papillary Cell Carcinoma
- `KICH` = Kidney Chromophobe

In the final dataset, the `target` column contains one of:

- `KIRC`
- `KIRP`
- `KICH`

## How Expression Samples Were Connected To Phenotype Labels

The connection between the two raw files is done through the sample ID.

The matching rule is:

- expression column name == phenotype `sampleID` or `sample`

Only samples that appear in both places are kept.

This means a sample must satisfy all of the following:

1. exist as a column in the expression matrix
2. exist as a row in the phenotype table
3. belong to the TCGA study
4. be a primary tumor sample
5. belong to one of the three selected kidney cancer diseases

## Why The Matrix Was Transposed

The raw expression file is not in the most convenient format for machine learning because:

- genes are rows
- samples are columns

Most ML workflows expect:

- samples as rows
- features as columns

So the script transposes the matrix and writes:

- one row per sample
- one gene per column

The final exported layout is:

`sampleID, gender, sample_type, primary_site, gene_1, gene_2, ..., gene_n, target`

## Final Dataset Dimensions

The final processed dataset contains:

- `884` samples
- `60,498` gene features

Therefore:

- `kidney_tcga_dataset.csv` has `884` rows
- it has `60,503` columns total
  - `1` column for `sampleID`
  - `3` phenotype metadata columns: `gender`, `sample_type`, `primary_site`
  - `60,498` gene columns
  - `1` column for `target`

The class counts are:

- `KIRC`: `530`
- `KIRP`: `288`
- `KICH`: `66`

## Output Files

### `kidney_tcga_dataset.csv`

Main dataset for modeling.

- one row per sample
- phenotype metadata columns for `gender`, `sample_type`, and `primary_site`
- gene expression features
- final `target` label

### `kidney_tcga_labels.csv`

Compact label table.

Columns:

- `sampleID`
- `disease`
- `target`

### `kidney_tcga_dataset_preview.csv`

Smaller preview file for inspection.

- `sampleID`
- phenotype metadata columns
- top variable genes only
- `target`

### `kidney_tcga_top500_dataset.csv`

Reduced-width student-friendly file for experimentation.

- `sampleID`
- phenotype metadata columns
- top 500 variable genes
- `target`

## Important Notes For Students

1. The main CSV is extremely wide.
   - many text editors make it look badly formatted
   - this is a display issue, not a data issue
   - the file is a valid CSV

2. The `target` label is multiclass.
   - this is not a binary classification problem
   - there are three kidney cancer subtypes

3. The data has already been filtered to TCGA primary tumor kidney cancers only.
   - students do not need to redo the phenotype join unless that is part of the exercise

4. The exported dataset uses FPKM-based expression values from the provided source file.

## Reproducibility

The preprocessing logic is implemented in:

- `dataset_prepration.py`

At a high level, that script:

1. loads phenotype labels
2. filters for TCGA primary tumor kidney samples
3. matches those samples to expression columns
4. transposes the expression matrix
5. writes the final dataset and label file

## Recommended Files For Teaching

For most students, the easiest starting points are:

- `kidney_tcga_dataset_preview.csv`
- `kidney_tcga_top500_dataset.csv`
- `kidney_tcga_labels.csv`

For full modeling experiments, use:

- `kidney_tcga_dataset.csv`

## Short Summary

The final dataset was built by linking TCGA primary tumor expression samples to phenotype annotations through the sample ID, filtering to three kidney cancer diseases, converting the long disease names to `KIRC`, `KIRP`, and `KICH`, and exporting a patient-by-feature CSV ready for machine learning.
