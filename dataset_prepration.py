import csv
import gzip
import os
import tempfile
from collections import Counter


EXPR_PATH = "Tcga Target Gtex Gene FPKM.gz"
PHENO_PATH = "Tcga Target GTEX Phenotype.txt"
DATASET_CSV_PATH = "kidney_tcga_dataset.csv"
LABELS_CSV_PATH = "kidney_tcga_labels.csv"

KEEP_DISEASES = {
    "Kidney Clear Cell Carcinoma": "KIRC",
    "Kidney Papillary Cell Carcinoma": "KIRP",
    "Kidney Chromophobe": "KICH",
}
PHENOTYPE_FIELDS = {
    "gender": "_gender",
    "sample_type": "_sample_type",
    "primary_site": "_primary_site",
}
FLUSH_EVERY_N_GENES = 250


def is_primary_tumor(sample_id: str) -> bool:
    parts = sample_id.split("-")
    return sample_id.startswith("TCGA-") and len(parts) > 3 and parts[3][:2] == "01"


def load_sample_labels() -> dict[str, dict[str, str]]:
    with open(PHENO_PATH, "r", encoding="latin-1", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        sample_key = "sampleID" if "sampleID" in (reader.fieldnames or []) else "sample"
        labels = {}

        for row in reader:
            sample_id = row.get(sample_key, "")
            disease = row.get("primary disease or tissue", "")

            if row.get("_study") != "TCGA":
                continue
            if disease not in KEEP_DISEASES:
                continue
            if not is_primary_tumor(sample_id):
                continue

            labels[sample_id] = {
                "disease": disease,
                "label": KEEP_DISEASES[disease],
                "gender": row.get(PHENOTYPE_FIELDS["gender"], ""),
                "sample_type": row.get(PHENOTYPE_FIELDS["sample_type"], ""),
                "primary_site": row.get(PHENOTYPE_FIELDS["primary_site"], ""),
            }

    return labels


def flush_value_buffers(
    sample_buffers: list[list[str]],
    sample_handles: list[object],
) -> None:
    for buffer, handle in zip(sample_buffers, sample_handles):
        if buffer:
            handle.write("\n".join(buffer))
            handle.write("\n")
            buffer.clear()


def transpose_expression_to_temp(
    sample_labels: dict[str, dict[str, str]],
    temp_dir: str,
) -> tuple[list[str], list[str]]:
    with gzip.open(EXPR_PATH, "rt", encoding="utf-8", newline="") as source:
        reader = csv.reader(source, delimiter="\t")
        header = next(reader)

        kept_columns = [
            (idx, sample_id)
            for idx, sample_id in enumerate(header[1:], start=1)
            if is_primary_tumor(sample_id) and sample_id in sample_labels
        ]
        kept_sample_ids = [sample_id for _, sample_id in kept_columns]
        sample_paths = [os.path.join(temp_dir, f"{sample_id}.txt") for sample_id in kept_sample_ids]
        sample_handles = [open(path, "w", encoding="utf-8", newline="") for path in sample_paths]
        sample_buffers = [[] for _ in kept_sample_ids]
        gene_names: list[str] = []

        try:
            for gene_idx, row in enumerate(reader, start=1):
                gene_names.append(row[0])

                for sample_pos, (column_idx, _) in enumerate(kept_columns):
                    sample_buffers[sample_pos].append(row[column_idx])

                if gene_idx % FLUSH_EVERY_N_GENES == 0:
                    flush_value_buffers(sample_buffers, sample_handles)
        finally:
            flush_value_buffers(sample_buffers, sample_handles)
            for handle in sample_handles:
                handle.close()

    return kept_sample_ids, gene_names


def write_labels_csv(kept_sample_ids: list[str], sample_labels: dict[str, dict[str, str]]) -> None:
    with open(LABELS_CSV_PATH, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sampleID", "disease", "target", "gender", "sample_type", "primary_site"])

        for sample_id in kept_sample_ids:
            writer.writerow(
                [
                    sample_id,
                    sample_labels[sample_id]["disease"],
                    sample_labels[sample_id]["label"],
                    sample_labels[sample_id]["gender"],
                    sample_labels[sample_id]["sample_type"],
                    sample_labels[sample_id]["primary_site"],
                ]
            )


def write_student_dataset_csv(
    kept_sample_ids: list[str],
    gene_names: list[str],
    sample_labels: dict[str, dict[str, str]],
    temp_dir: str,
) -> None:
    with open(DATASET_CSV_PATH, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sampleID", "gender", "sample_type", "primary_site", *gene_names, "target"])

        for sample_id in kept_sample_ids:
            sample_path = os.path.join(temp_dir, f"{sample_id}.txt")

            with open(sample_path, "r", encoding="utf-8", newline="") as sample_handle:
                gene_values = [line.rstrip("\n") for line in sample_handle]

            writer.writerow(
                [
                    sample_id,
                    sample_labels[sample_id]["gender"],
                    sample_labels[sample_id]["sample_type"],
                    sample_labels[sample_id]["primary_site"],
                    *gene_values,
                    sample_labels[sample_id]["label"],
                ]
            )


def main() -> None:
    sample_labels = load_sample_labels()

    with tempfile.TemporaryDirectory(prefix="kidney_tcga_") as temp_dir:
        kept_sample_ids, gene_names = transpose_expression_to_temp(sample_labels, temp_dir)
        write_labels_csv(kept_sample_ids, sample_labels)
        write_student_dataset_csv(kept_sample_ids, gene_names, sample_labels, temp_dir)

    label_counts = Counter(sample_labels[sample_id]["label"] for sample_id in kept_sample_ids)

    print(f"Matched {len(kept_sample_ids)} kidney tumor samples.")
    print(f"Gene feature count: {len(gene_names)}")
    print(f"Wrote student dataset to {DATASET_CSV_PATH}")
    print(f"Wrote sample labels to {LABELS_CSV_PATH}")
    print("Final dataset shape: " f"{len(kept_sample_ids)} rows x {len(gene_names) + 5} columns")
    print("Label counts:")
    for label, count in sorted(label_counts.items()):
        print(f"  {label}: {count}")


if __name__ == "__main__":
    main()