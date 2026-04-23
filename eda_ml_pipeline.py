from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import KernelPCA, PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import Isomap, SpectralEmbedding, TSNE, trustworthiness
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    f1_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC
from tqdm.auto import tqdm

try:
    import umap
except ImportError:
    umap = None

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

PHENOTYPE_COLUMNS = ["gender", "sample_type", "primary_site"]


@dataclass
class PipelineConfig:
    dataset_path: Path = Path("kidney_tcga_dataset.csv")
    output_dir: Path = Path("analysis_outputs")
    preview_path: Path = Path("kidney_tcga_dataset_preview.csv")
    top500_path: Path = Path("kidney_tcga_top500_dataset.csv")
    random_state: int = 42
    top_var_genes: int = 1000
    preview_genes: int = 20
    benchmark_feature_count: int = 1000
    pca_components: int = 50
    nonlinear_components: int = 20
    tsne_perplexity: float = 30.0
    kernel_pca_default_gamma: float = 0.001
    kernel_pca_gamma_values: tuple[float, ...] = (0.0005, 0.001, 0.005, 0.01)
    isomap_neighbors: int = 15
    spectral_neighbors: int = 15
    umap_neighbors: int = 15
    dbscan_eps: float = 0.7
    dbscan_min_samples: int = 10
    embedding_knn_neighbors: int = 7
    select_k_best: int = 500
    enable_grid_search: bool = False
    grid_search_cv: int = 3
    cv_folds: int = 3
    confusion_matrix_top_n: int = 9
    rbf_svm_c: float = 2.0
    autoencoder_hidden_dim: int = 128
    autoencoder_latent_dim: int = 32
    autoencoder_max_iter: int = 200
    mlp_hidden_layer_sizes: tuple[int, int] = (128, 64)
    mlp_max_iter: int = 300
    xgb_estimators: int = 250
    lgbm_estimators: int = 250
    catboost_iterations: int = 250
    kmeans_clusters: int = 3
    log_level: str = "INFO"


def parse_args() -> PipelineConfig:
    parser = argparse.ArgumentParser(description="Run EDA, dimensionality reduction, and ML on kidney TCGA data.")
    parser.add_argument("--dataset-path", type=Path, default=Path("kidney_tcga_dataset.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_outputs"))
    parser.add_argument("--top-var-genes", type=int, default=1000)
    parser.add_argument("--preview-genes", type=int, default=20)
    parser.add_argument("--benchmark-feature-count", type=int, default=1000)
    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--nonlinear-components", type=int, default=20)
    parser.add_argument("--tsne-perplexity", type=float, default=30.0)
    parser.add_argument("--kernel-pca-gamma", type=float, default=0.001)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--enable-grid-search", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    return PipelineConfig(
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        preview_path=Path("kidney_tcga_dataset_preview.csv"),
        top500_path=Path("kidney_tcga_top500_dataset.csv"),
        top_var_genes=args.top_var_genes,
        preview_genes=args.preview_genes,
        benchmark_feature_count=args.benchmark_feature_count,
        pca_components=args.pca_components,
        nonlinear_components=args.nonlinear_components,
        tsne_perplexity=args.tsne_perplexity,
        kernel_pca_default_gamma=args.kernel_pca_gamma,
        cv_folds=args.cv_folds,
        enable_grid_search=args.enable_grid_search,
        log_level=args.log_level.upper(),
    )


def setup_logging(output_dir: Path, log_level: str) -> logging.Logger:
    output_dir.mkdir(exist_ok=True)
    logger = logging.getLogger("kidney_tcga_pipeline")
    logger.handlers.clear()
    logger.setLevel(getattr(logging, log_level, logging.INFO))
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(output_dir / "pipeline.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger


def run_step(
    name: str,
    func,
    logger: logging.Logger,
    timings: list[dict[str, object]],
    required: bool = True,
):
    logger.info("Starting %s", name)
    started = perf_counter()
    try:
        result = func()
    except Exception:
        elapsed = perf_counter() - started
        timings.append({"step": name, "seconds": round(elapsed, 3), "status": "failed"})
        logger.exception("%s failed after %.2f seconds", name, elapsed)
        if required:
            raise
        return None

    elapsed = perf_counter() - started
    timings.append({"step": name, "seconds": round(elapsed, 3), "status": "ok"})
    logger.info("Finished %s in %.2f seconds", name, elapsed)
    return result


def write_json(data: dict[str, object], path: Path) -> None:
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def write_dataframe(df: pd.DataFrame, path: Path, index: bool = False, index_label: str | None = None) -> None:
    df.to_csv(path, index=index, index_label=index_label)


def load_dataset(config: PipelineConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    df = pd.read_csv(config.dataset_path)
    phenotype_columns = [column for column in PHENOTYPE_COLUMNS if column in df.columns]
    gene_columns = [column for column in df.columns if column not in {"sampleID", "target", *phenotype_columns}]
    features = df[gene_columns].astype("float32")
    phenotype_features = df[phenotype_columns].fillna("Unknown").astype("string")
    labels = df["target"].astype("category")
    return df, features, phenotype_features, labels


def save_dataset_summary(
    df: pd.DataFrame,
    features: pd.DataFrame,
    labels: pd.Series,
    config: PipelineConfig,
) -> pd.Series:
    class_counts = labels.value_counts().sort_index()
    feature_means = features.mean()
    feature_stds = features.std().sort_values(ascending=False)
    top_variable_genes = feature_stds.head(20)

    summary = {
        "n_samples": int(df.shape[0]),
        "n_columns_total": int(df.shape[1]),
        "n_gene_features": int(features.shape[1]),
        "missing_values_total": int(df.isna().sum().sum()),
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "mean_expression_mean": float(feature_means.mean()),
        "mean_expression_std": float(feature_means.std()),
        "feature_std_mean": float(feature_stds.mean()),
        "feature_std_std": float(feature_stds.std()),
    }

    write_json(summary, config.output_dir / "eda_summary.json")
    top_variable_genes_df = top_variable_genes.rename("std").reset_index()
    top_variable_genes_df.columns = ["gene", "std"]
    write_dataframe(top_variable_genes_df, config.output_dir / "top_variable_genes.csv")
    write_dataframe(class_counts.rename_axis("target").reset_index(name="count"), config.output_dir / "class_counts.csv")
    feature_summary_df = features.agg(["mean", "std", "min", "max"]).T.reset_index()
    feature_summary_df = feature_summary_df.rename(columns={"index": "gene"})
    write_dataframe(feature_summary_df, config.output_dir / "feature_summary.csv")
    return feature_stds


def save_readable_exports(
    df: pd.DataFrame,
    labels: pd.Series,
    ranked_feature_stds: pd.Series,
    config: PipelineConfig,
) -> list[str]:
    top_genes = ranked_feature_stds.head(config.top_var_genes).index.tolist()
    preview_genes = top_genes[: config.preview_genes]
    benchmark_genes = top_genes[: config.benchmark_feature_count]
    phenotype_columns = [column for column in PHENOTYPE_COLUMNS if column in df.columns]

    write_dataframe(df.loc[:, ["sampleID", *phenotype_columns, *preview_genes, "target"]], config.preview_path)
    write_dataframe(df.loc[:, ["sampleID", *phenotype_columns, *top_genes[:500], "target"]], config.top500_path)
    write_dataframe(pd.DataFrame({"sampleID": df["sampleID"], "target": labels.astype(str)}), config.output_dir / "labels_only.csv")
    write_dataframe(df.loc[:, ["sampleID", *phenotype_columns, *benchmark_genes, "target"]], config.output_dir / "benchmark_dataset.csv")
    return benchmark_genes


def encode_phenotype_features(phenotype_features: pd.DataFrame) -> pd.DataFrame:
    if phenotype_features.empty:
        return pd.DataFrame(index=phenotype_features.index)
    encoded = pd.get_dummies(phenotype_features.fillna("Unknown"), prefix=phenotype_features.columns, dtype="float32")
    return encoded.astype("float32")


def prepare_reduction_inputs(
    features: pd.DataFrame,
    phenotype_features: pd.DataFrame,
    selected_genes: list[str],
    config: PipelineConfig,
):
    selected_gene_features = features[selected_genes].copy()
    encoded_phenotypes = encode_phenotype_features(phenotype_features)
    selected = pd.concat([selected_gene_features, encoded_phenotypes], axis=1)
    X_scaled = StandardScaler().fit_transform(selected)
    pca50 = PCA(
        n_components=min(config.pca_components, X_scaled.shape[0] - 1, X_scaled.shape[1]),
        svd_solver="randomized",
        random_state=config.random_state,
    )
    X_pca = pca50.fit_transform(X_scaled)
    return selected, X_scaled, X_pca


class AutoencoderFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, hidden_dim: int = 128, latent_dim: int = 32, max_iter: int = 200, random_state: int = 42):
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        self.model_ = MLPRegressor(
            hidden_layer_sizes=(self.hidden_dim, self.latent_dim, self.hidden_dim),
            activation="relu",
            solver="adam",
            batch_size=min(128, len(X)),
            learning_rate_init=1e-3,
            max_iter=self.max_iter,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=self.random_state,
        )
        self.model_.fit(X, X)
        return self

    def transform(self, X):
        hidden_1 = np.maximum(0.0, X @ self.model_.coefs_[0] + self.model_.intercepts_[0])
        latent = np.maximum(0.0, hidden_1 @ self.model_.coefs_[1] + self.model_.intercepts_[1])
        return latent.astype(np.float32)


def save_embedding(name: str, coords, sample_ids: pd.Series, labels: pd.Series, output_dir: Path, dbscan_labels=None) -> pd.DataFrame:
    embedding_df = pd.DataFrame(coords, columns=["Dim1", "Dim2"])
    embedding_df.insert(0, "sampleID", sample_ids.to_list())
    embedding_df["target"] = labels.astype(str).to_list()
    if dbscan_labels is not None:
        embedding_df["dbscan_cluster"] = dbscan_labels
    write_dataframe(embedding_df, output_dir / f"{name.lower()}_embedding.csv")
    return embedding_df


def gamma_label(gamma: float) -> str:
    return str(gamma).replace(".", "p")


def plot_class_distribution(labels: pd.Series, output_dir: Path) -> None:
    counts = labels.value_counts().sort_index()
    plt.figure(figsize=(7, 5))
    palette = plt.get_cmap("tab10")(np.linspace(0, 1, max(len(counts), 3)))
    plt.bar(counts.index.astype(str), counts.values, color=palette[: len(counts)])
    plt.title("Target Class Distribution")
    plt.xlabel("Target label")
    plt.ylabel("Patient count")
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=200)
    plt.close()


def plot_top_variable_genes(ranked_feature_stds: pd.Series, output_dir: Path) -> None:
    top = ranked_feature_stds.head(15).sort_values()
    plt.figure(figsize=(9, 6))
    plt.barh(top.index, top.values, color="#72B7B2")
    plt.title("Top 15 Most Variable Genes")
    plt.xlabel("Standard deviation")
    plt.ylabel("Gene")
    plt.tight_layout()
    plt.savefig(output_dir / "top_variable_genes.png", dpi=200)
    plt.close()


def plot_pca_variance(explained_variance: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(explained_variance) + 1), explained_variance["cumulative_explained_variance"], marker="o")
    plt.title("PCA Cumulative Explained Variance")
    plt.xlabel("Number of components")
    plt.ylabel("Cumulative explained variance")
    plt.tight_layout()
    plt.savefig(output_dir / "pca_explained_variance.png", dpi=200)
    plt.close()


def evaluate_knn_on_embedding(coords, y_encoded, config: PipelineConfig) -> float:
    X_train, X_test, y_train, y_test = train_test_split(
        coords, y_encoded, test_size=0.2, random_state=config.random_state, stratify=y_encoded
    )
    model = KNeighborsClassifier(n_neighbors=config.embedding_knn_neighbors)
    model.fit(X_train, y_train)
    return float(model.score(X_test, y_test))


def plot_embedding_grid(plot_dfs: dict[str, pd.DataFrame], color_by: str, output_path: Path) -> None:
    if not plot_dfs:
        return

    palette = plt.get_cmap("tab10")
    ncols = 3
    nrows = ceil(len(plot_dfs) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    axes = axes.flatten()

    for ax, (name, embedding_df) in zip(axes, plot_dfs.items()):
        if color_by == "target":
            target_labels = sorted(embedding_df["target"].astype(str).unique())
            color_map = {target: palette(i % 10) for i, target in enumerate(target_labels)}
            for target in target_labels:
                subset = embedding_df[embedding_df["target"] == target]
                ax.scatter(subset["Dim1"], subset["Dim2"], s=18, alpha=0.75, label=target, color=color_map[target])
        else:
            scatter = ax.scatter(
                embedding_df["Dim1"],
                embedding_df["Dim2"],
                c=embedding_df[color_by],
                s=18,
                alpha=0.75,
                cmap="tab10",
            )
            fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(name)
        ax.set_xlabel("Dim1")
        ax.set_ylabel("Dim2")

    for ax in axes[len(plot_dfs) :]:
        ax.axis("off")

    if color_by == "target":
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        fig.tight_layout()

    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def run_pca_analysis(X_scaled, sample_ids: pd.Series, labels: pd.Series, config: PipelineConfig) -> None:
    pca = PCA(
        n_components=min(config.pca_components, X_scaled.shape[0] - 1, X_scaled.shape[1]),
        svd_solver="randomized",
        random_state=config.random_state,
    )
    X_pca = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame(X_pca, columns=[f"PC{i + 1}" for i in range(X_pca.shape[1])])
    pca_df.insert(0, "sampleID", sample_ids.to_list())
    pca_df["target"] = labels.astype(str).to_list()
    write_dataframe(pca_df, config.output_dir / "pca_features.csv")

    explained_variance = pd.DataFrame(
        {
            "component": [f"PC{i + 1}" for i in range(len(pca.explained_variance_ratio_))],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance": pca.explained_variance_ratio_.cumsum(),
        }
    )
    write_dataframe(explained_variance, config.output_dir / "pca_explained_variance.csv")
    plot_pca_variance(explained_variance, config.output_dir)


def run_svd_analysis(selected_features: pd.DataFrame, sample_ids: pd.Series, labels: pd.Series, config: PipelineConfig) -> None:
    svd = TruncatedSVD(
        n_components=min(config.pca_components, selected_features.shape[0] - 1, selected_features.shape[1] - 1),
        random_state=config.random_state,
    )
    X_svd = svd.fit_transform(selected_features)
    svd_df = pd.DataFrame(X_svd, columns=[f"SVD{i + 1}" for i in range(X_svd.shape[1])])
    svd_df.insert(0, "sampleID", sample_ids.to_list())
    svd_df["target"] = labels.astype(str).to_list()
    write_dataframe(svd_df, config.output_dir / "svd_features.csv")

    explained_variance = pd.DataFrame(
        {
            "component": [f"SVD{i + 1}" for i in range(len(svd.explained_variance_ratio_))],
            "explained_variance_ratio": svd.explained_variance_ratio_,
            "cumulative_explained_variance": svd.explained_variance_ratio_.cumsum(),
        }
    )
    write_dataframe(explained_variance, config.output_dir / "svd_explained_variance.csv")


def build_embedding_specs(X_scaled, X_pca, selected_features: pd.DataFrame, config: PipelineConfig, kernel_pca_gamma: float):
    specs = [
        ("PCA", lambda: PCA(n_components=2, svd_solver="randomized", random_state=config.random_state).fit_transform(X_scaled)),
        ("SVD", lambda: TruncatedSVD(n_components=2, random_state=config.random_state).fit_transform(selected_features)),
        (
            "TSNE",
            lambda: TSNE(
                n_components=2,
                init="pca",
                learning_rate="auto",
                perplexity=config.tsne_perplexity,
                random_state=config.random_state,
            ).fit_transform(X_pca),
        ),
        ("Isomap", lambda: Isomap(n_components=2, n_neighbors=config.isomap_neighbors).fit_transform(X_pca)),
        (
            "Spectral",
            lambda: SpectralEmbedding(n_components=2, n_neighbors=config.spectral_neighbors, random_state=config.random_state).fit_transform(X_pca),
        ),
        (
            "KernelPCA",
            lambda: KernelPCA(n_components=2, kernel="rbf", gamma=kernel_pca_gamma).fit_transform(X_scaled),
        ),
    ]
    if umap is not None:
        specs.append(
            (
                "UMAP",
                lambda: umap.UMAP(
                    n_components=2,
                    n_neighbors=config.umap_neighbors,
                    min_dist=0.1,
                    metric="euclidean",
                    random_state=config.random_state,
                    transform_seed=config.random_state,
                ).fit_transform(X_pca),
            )
        )
    return specs


def run_embeddings(
    selected_features: pd.DataFrame,
    X_scaled,
    X_pca,
    sample_ids: pd.Series,
    labels: pd.Series,
    config: PipelineConfig,
    logger: logging.Logger,
    kernel_pca_gamma: float,
) -> pd.DataFrame:
    y_encoded = LabelEncoder().fit_transform(labels)
    comparison_rows = []
    plot_dfs: dict[str, pd.DataFrame] = {}

    for name, runner in tqdm(build_embedding_specs(X_scaled, X_pca, selected_features, config, kernel_pca_gamma), desc="Embeddings"):
        try:
            coords = runner()
            coords_scaled = StandardScaler().fit_transform(coords)
            dbscan_labels = DBSCAN(eps=config.dbscan_eps, min_samples=config.dbscan_min_samples).fit(coords_scaled).labels_
            plot_dfs[name] = save_embedding(name, coords, sample_ids, labels, config.output_dir, dbscan_labels)

            n_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
            comparison_rows.append(
                {
                    "method": name,
                    "silhouette_true_labels": float(silhouette_score(coords, y_encoded)),
                    "trustworthiness": float(trustworthiness(X_scaled, coords, n_neighbors=10)),
                    "knn_accuracy_2d": evaluate_knn_on_embedding(coords, y_encoded, config),
                    "dbscan_clusters": int(n_clusters),
                    "dbscan_noise_fraction": float((dbscan_labels == -1).mean()),
                    "dbscan_adjusted_rand_index": float(adjusted_rand_score(y_encoded, dbscan_labels)),
                }
            )
        except Exception:
            logger.exception("Embedding method %s failed and was skipped", name)

    comparison_df = pd.DataFrame(comparison_rows)
    if not comparison_df.empty:
        comparison_df = comparison_df.sort_values(["silhouette_true_labels", "knn_accuracy_2d"], ascending=False)
    write_dataframe(comparison_df, config.output_dir / "embedding_comparison.csv")
    plot_embedding_grid(plot_dfs, "target", config.output_dir / "embedding_comparison.png")
    plot_embedding_grid(plot_dfs, "dbscan_cluster", config.output_dir / "dbscan_embedding_comparison.png")
    return comparison_df


def plot_confusion_matrix_grid(
    confusion_records: list[dict[str, object]],
    model_rankings: pd.DataFrame,
    labels: list[str],
    output_path: Path,
    top_n: int,
) -> None:
    if not confusion_records or model_rankings.empty:
        return

    top_models = model_rankings.head(top_n)["model"].tolist()
    confusion_df = pd.DataFrame(confusion_records)
    confusion_df = confusion_df[confusion_df["model"].isin(top_models)]
    if confusion_df.empty:
        return

    ncols = 3
    nrows = ceil(len(top_models) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    axes = np.atleast_1d(axes).flatten()

    for ax, model_name in zip(axes, top_models):
        matrix_df = confusion_df[confusion_df["model"] == model_name].pivot(
            index="actual", columns="predicted", values="count"
        ).reindex(index=labels, columns=labels, fill_value=0)
        image = ax.imshow(matrix_df.values, cmap="Blues")
        ax.set_title(model_name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, int(matrix_df.iloc[i, j]), ha="center", va="center", color="black")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    for ax in axes[len(top_models) :]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def save_confusion_records(confusion_records: list[dict[str, object]], output_dir: Path) -> None:
    if confusion_records:
        write_dataframe(pd.DataFrame(confusion_records), output_dir / "confusion_matrix_counts.csv")


def plot_cv_summary(cv_results: pd.DataFrame, output_path: Path) -> None:
    if cv_results.empty:
        return

    top_results = cv_results.head(10).iloc[::-1]
    plt.figure(figsize=(10, 6))
    plt.barh(
        top_results["model"],
        top_results["cv_macro_f1_mean"],
        xerr=top_results["cv_macro_f1_std"],
        color="#4C78A8",
        alpha=0.85,
    )
    plt.xlabel("Cross-validated macro F1")
    plt.ylabel("Model")
    plt.title("Cross-Validation Summary")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_model_performance_summary(model_results: pd.DataFrame, output_path: Path) -> None:
    if model_results.empty:
        return

    top_results = model_results.head(12).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    axes[0].barh(top_results["model"], top_results["macro_f1"], color="#4C78A8", alpha=0.9)
    axes[0].set_title("Top Holdout Macro F1")
    axes[0].set_xlabel("Macro F1")
    axes[0].set_ylabel("Model")

    axes[1].barh(top_results["model"], top_results["accuracy"], color="#F58518", alpha=0.9)
    axes[1].set_title("Top Holdout Accuracy")
    axes[1].set_xlabel("Accuracy")
    axes[1].set_ylabel("Model")

    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_classwise_f1_heatmap(model_results: pd.DataFrame, output_path: Path) -> None:
    if model_results.empty:
        return

    top_results = model_results.head(12).iloc[::-1]
    class_f1_columns = [column for column in top_results.columns if column.startswith("class_") and column.endswith("_f1")]
    if not class_f1_columns:
        return
    metrics = top_results[class_f1_columns].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(metrics, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(class_f1_columns)))
    ax.set_xticklabels([column.removeprefix("class_").removesuffix("_f1") for column in class_f1_columns], rotation=45, ha="right")
    ax.set_yticks(range(len(top_results)))
    ax.set_yticklabels(top_results["model"])
    ax.set_title("Class-wise F1 Heatmap")
    for i in range(metrics.shape[0]):
        for j in range(metrics.shape[1]):
            ax.text(j, i, f"{metrics[i, j]:.3f}", ha="center", va="center", color="white")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_holdout_vs_cv(model_results: pd.DataFrame, cv_results: pd.DataFrame, output_path: Path) -> None:
    if model_results.empty or cv_results.empty:
        return

    merged = model_results.merge(cv_results, on="model", how="inner")
    if merged.empty:
        return

    plt.figure(figsize=(8, 6))
    plt.scatter(merged["macro_f1"], merged["cv_macro_f1_mean"], s=70, alpha=0.8, color="#54A24B")
    for _, row in merged.iterrows():
        plt.text(row["macro_f1"], row["cv_macro_f1_mean"], row["model"], fontsize=8)
    plt.xlabel("Holdout macro F1")
    plt.ylabel("Cross-validated macro F1")
    plt.title("Holdout vs Cross-Validation Performance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_embedding_metric_scatter(embedding_results: pd.DataFrame, output_path: Path) -> None:
    if embedding_results.empty:
        return

    plt.figure(figsize=(8, 6))
    plt.scatter(
        embedding_results["trustworthiness"],
        embedding_results["knn_accuracy_2d"],
        s=80,
        alpha=0.85,
        color="#E45756",
    )
    for _, row in embedding_results.iterrows():
        plt.text(row["trustworthiness"], row["knn_accuracy_2d"], row["method"], fontsize=8)
    plt.xlabel("Trustworthiness")
    plt.ylabel("2D kNN accuracy")
    plt.title("Embedding Quality Comparison")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def plot_kernelpca_gamma_sweep(results: pd.DataFrame, output_path: Path) -> None:
    if results.empty:
        return

    ordered = results.sort_values("gamma")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(ordered["gamma"], ordered["silhouette_true_labels"], marker="o", label="Silhouette")
    axes[0].plot(ordered["gamma"], ordered["knn_accuracy_2d"], marker="s", label="2D kNN Accuracy")
    axes[0].set_xscale("log")
    axes[0].set_title("KernelPCA Gamma Sweep")
    axes[0].set_xlabel("Gamma")
    axes[0].set_ylabel("Score")
    axes[0].legend()

    axes[1].plot(ordered["gamma"], ordered["dbscan_adjusted_rand_index"], marker="o", color="#72B7B2")
    axes[1].set_xscale("log")
    axes[1].set_title("KernelPCA Gamma vs DBSCAN ARI")
    axes[1].set_xlabel("Gamma")
    axes[1].set_ylabel("Adjusted Rand Index")

    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def run_kernelpca_gamma_sweep(
    X_scaled,
    sample_ids: pd.Series,
    labels: pd.Series,
    config: PipelineConfig,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, float]:
    y_encoded = LabelEncoder().fit_transform(labels)
    rows = []
    plot_dfs: dict[str, pd.DataFrame] = {}

    for gamma in tqdm(config.kernel_pca_gamma_values, desc="KernelPCA gamma sweep"):
        try:
            coords = KernelPCA(n_components=2, kernel="rbf", gamma=gamma).fit_transform(X_scaled)
            coords_scaled = StandardScaler().fit_transform(coords)
            dbscan_labels = DBSCAN(eps=config.dbscan_eps, min_samples=config.dbscan_min_samples).fit(coords_scaled).labels_
            method_name = f"KernelPCA(gamma={gamma})"
            plot_dfs[method_name] = save_embedding(
                f"kernelpca_gamma_{gamma_label(gamma)}",
                coords,
                sample_ids,
                labels,
                config.output_dir,
                dbscan_labels,
            )
            n_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
            rows.append(
                {
                    "gamma": gamma,
                    "method": method_name,
                    "silhouette_true_labels": float(silhouette_score(coords, y_encoded)),
                    "trustworthiness": float(trustworthiness(X_scaled, coords, n_neighbors=10)),
                    "knn_accuracy_2d": evaluate_knn_on_embedding(coords, y_encoded, config),
                    "dbscan_clusters": int(n_clusters),
                    "dbscan_noise_fraction": float((dbscan_labels == -1).mean()),
                    "dbscan_adjusted_rand_index": float(adjusted_rand_score(y_encoded, dbscan_labels)),
                }
            )
        except Exception:
            logger.exception("KernelPCA gamma=%s failed during sweep", gamma)

    results = pd.DataFrame(rows)
    best_gamma = config.kernel_pca_default_gamma
    if not results.empty:
        results = results.sort_values(["knn_accuracy_2d", "silhouette_true_labels"], ascending=False)
        best_gamma = float(results.iloc[0]["gamma"])

    write_dataframe(results, config.output_dir / "kernelpca_gamma_results.csv")
    plot_kernelpca_gamma_sweep(results, config.output_dir / "kernelpca_gamma_sweep.png")
    plot_embedding_grid(plot_dfs, "target", config.output_dir / "kernelpca_gamma_embeddings.png")
    write_json({"best_gamma": best_gamma, "tested_gammas": list(config.kernel_pca_gamma_values)}, config.output_dir / "kernelpca_best_gamma.json")
    return results, best_gamma


def run_cross_validation(
    selected_features: pd.DataFrame,
    labels: pd.Series,
    model_specs,
    config: PipelineConfig,
    logger: logging.Logger,
) -> pd.DataFrame:
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    X = selected_features.astype("float32")
    splitter = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_state)
    rows = []

    for name, pipeline in tqdm(model_specs, desc="Cross-validation"):
        try:
            scores = cross_validate(
                estimator=pipeline,
                X=X,
                y=y,
                cv=splitter,
                scoring={"accuracy": "accuracy", "macro_f1": "f1_macro", "weighted_f1": "f1_weighted"},
                n_jobs=1,
            )
            rows.append(
                {
                    "model": name,
                    "cv_folds": config.cv_folds,
                    "cv_accuracy_mean": float(np.mean(scores["test_accuracy"])),
                    "cv_accuracy_std": float(np.std(scores["test_accuracy"])),
                    "cv_macro_f1_mean": float(np.mean(scores["test_macro_f1"])),
                    "cv_macro_f1_std": float(np.std(scores["test_macro_f1"])),
                    "cv_weighted_f1_mean": float(np.mean(scores["test_weighted_f1"])),
                    "cv_weighted_f1_std": float(np.std(scores["test_weighted_f1"])),
                }
            )
        except Exception:
            logger.exception("Cross-validation failed for %s and was skipped", name)

    results = pd.DataFrame(rows)
    if not results.empty:
        results = results.sort_values(["cv_macro_f1_mean", "cv_accuracy_mean"], ascending=False)
    write_dataframe(results, config.output_dir / "cv_results.csv")
    plot_cv_summary(results, config.output_dir / "cv_summary.png")
    return results


def run_kmeans_analysis(
    selected_features: pd.DataFrame,
    sample_ids: pd.Series,
    labels: pd.Series,
    config: PipelineConfig,
) -> pd.DataFrame:
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    X = StandardScaler().fit_transform(selected_features.astype("float32"))
    kmeans = KMeans(n_clusters=config.kmeans_clusters, random_state=config.random_state, n_init=20)
    clusters = kmeans.fit_predict(X)

    results = pd.DataFrame(
        [
            {
                "model": "KMeans",
                "clusters": config.kmeans_clusters,
                "adjusted_rand_index": float(adjusted_rand_score(y, clusters)),
                "silhouette_score": float(silhouette_score(X, clusters)),
            }
        ]
    )
    write_dataframe(results, config.output_dir / "cluster_model_results.csv")
    assignments = pd.DataFrame({"sampleID": sample_ids.astype(str), "target": labels.astype(str), "cluster": clusters})
    write_dataframe(assignments, config.output_dir / "kmeans_clusters.csv")
    return results


def build_model_specs(config: PipelineConfig, feature_count: int, kernel_pca_gamma: float | None = None):
    resolved_kernel_gamma = config.kernel_pca_default_gamma if kernel_pca_gamma is None else kernel_pca_gamma
    specs = [
        (
            "PCA + LogisticRegression",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("reduce", PCA(n_components=min(config.pca_components, feature_count - 1), svd_solver="randomized", random_state=config.random_state)),
                    ("model", LogisticRegression(max_iter=5000, random_state=config.random_state)),
                ]
            ),
        ),
        (
            "PCA + LinearSVC",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("reduce", PCA(n_components=min(config.pca_components, feature_count - 1), svd_solver="randomized", random_state=config.random_state)),
                    ("model", LinearSVC(random_state=config.random_state, dual=False, max_iter=10000)),
                ]
            ),
        ),
        (
            "ElasticNet + LogisticRegression",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            penalty="elasticnet",
                            solver="saga",
                            l1_ratio=0.5,
                            C=1.0,
                            max_iter=5000,
                            random_state=config.random_state,
                        ),
                    ),
                ]
            ),
        ),
        (
            "SVD + LogisticRegression",
            Pipeline(
                [
                    ("reduce", TruncatedSVD(n_components=min(config.pca_components, feature_count - 1), random_state=config.random_state)),
                    ("model", LogisticRegression(max_iter=5000, random_state=config.random_state)),
                ]
            ),
        ),
        (
            "RBF SVM",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("model", SVC(kernel="rbf", C=config.rbf_svm_c, gamma="scale", probability=False)),
                ]
            ),
        ),
        (
            "KernelPCA + LogisticRegression",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("reduce", KernelPCA(n_components=min(config.pca_components, feature_count - 1), kernel="rbf", gamma=resolved_kernel_gamma)),
                    ("model", LogisticRegression(max_iter=5000, random_state=config.random_state)),
                ]
            ),
        ),
        (
            "Isomap + LogisticRegression",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("reduce", Isomap(n_components=config.nonlinear_components, n_neighbors=config.isomap_neighbors)),
                    ("model", LogisticRegression(max_iter=5000, random_state=config.random_state)),
                ]
            ),
        ),
        (
            "GaussianNB",
            Pipeline(
                [
                    ("model", GaussianNB()),
                ]
            ),
        ),
        (
            "LDA",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("model", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
                ]
            ),
        ),
        (
            "MLPClassifier",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "model",
                        MLPClassifier(
                            hidden_layer_sizes=config.mlp_hidden_layer_sizes,
                            max_iter=config.mlp_max_iter,
                            early_stopping=True,
                            random_state=config.random_state,
                        ),
                    ),
                ]
            ),
        ),
        (
            "Autoencoder + LogisticRegression",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "reduce",
                        AutoencoderFeatureExtractor(
                            hidden_dim=config.autoencoder_hidden_dim,
                            latent_dim=config.autoencoder_latent_dim,
                            max_iter=config.autoencoder_max_iter,
                            random_state=config.random_state,
                        ),
                    ),
                    ("model", LogisticRegression(max_iter=5000, random_state=config.random_state)),
                ]
            ),
        ),
        (
            "SelectKBest + RandomForest",
            Pipeline(
                [
                    ("select", SelectKBest(score_func=f_classif, k=min(config.select_k_best, feature_count))),
                    ("model", RandomForestClassifier(n_estimators=300, random_state=config.random_state, n_jobs=-1)),
                ]
            ),
        ),
    ]
    if XGBClassifier is not None:
        specs.append(
            (
                "XGBoost",
                Pipeline(
                    [
                        (
                            "model",
                            XGBClassifier(
                                n_estimators=config.xgb_estimators,
                                max_depth=4,
                                learning_rate=0.05,
                                subsample=0.8,
                                colsample_bytree=0.8,
                                objective="multi:softprob",
                                eval_metric="mlogloss",
                                random_state=config.random_state,
                            ),
                        )
                    ]
                ),
            )
        )
    if LGBMClassifier is not None:
        specs.append(
            (
                "LightGBM",
                Pipeline(
                    [
                        (
                            "model",
                            LGBMClassifier(
                                n_estimators=config.lgbm_estimators,
                                learning_rate=0.05,
                                num_leaves=31,
                                objective="multiclass",
                                random_state=config.random_state,
                                verbosity=-1,
                            ),
                        )
                    ]
                ),
            )
        )
    if CatBoostClassifier is not None:
        specs.append(
            (
                "CatBoost",
                Pipeline(
                    [
                        (
                            "model",
                            CatBoostClassifier(
                                iterations=config.catboost_iterations,
                                depth=6,
                                learning_rate=0.05,
                                loss_function="MultiClass",
                                random_seed=config.random_state,
                                verbose=False,
                            ),
                        )
                    ]
                ),
            )
        )
    if umap is not None:
        specs.append(
            (
                "UMAP + LogisticRegression",
                Pipeline(
                    [
                        ("scale", StandardScaler()),
                        (
                            "reduce",
                            umap.UMAP(
                                n_components=config.nonlinear_components,
                                n_neighbors=config.umap_neighbors,
                                min_dist=0.1,
                                metric="euclidean",
                                random_state=config.random_state,
                                transform_seed=config.random_state,
                            ),
                        ),
                        ("model", LogisticRegression(max_iter=5000, random_state=config.random_state)),
                    ]
                ),
            )
        )
    return specs


def benchmark_models(
    selected_features: pd.DataFrame,
    labels: pd.Series,
    config: PipelineConfig,
    logger: logging.Logger,
    kernel_pca_gamma: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    X = selected_features.astype("float32")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=config.random_state, stratify=y
    )

    rows = []
    confusion_records: list[dict[str, object]] = []
    for name, pipeline in tqdm(build_model_specs(config, X.shape[1], kernel_pca_gamma), desc="Benchmarks"):
        try:
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            report = classification_report(
                y_test,
                predictions,
                target_names=encoder.classes_,
                output_dict=True,
                zero_division=0,
            )
            rows.append(
                {
                    "model": name,
                    "feature_source": f"top_{X.shape[1]}_variable_genes",
                    "accuracy": accuracy_score(y_test, predictions),
                    "macro_f1": f1_score(y_test, predictions, average="macro"),
                    "weighted_f1": f1_score(y_test, predictions, average="weighted"),
                }
            )
            for class_label in encoder.classes_:
                class_metrics = report.get(str(class_label), report.get(class_label))
                if isinstance(class_metrics, dict) and "f1-score" in class_metrics:
                    rows[-1][f"class_{class_label}_f1"] = class_metrics["f1-score"]

            matrix = confusion_matrix(y_test, predictions, labels=np.arange(len(encoder.classes_)))
            for actual_idx, actual_label in enumerate(encoder.classes_):
                for predicted_idx, predicted_label in enumerate(encoder.classes_):
                    confusion_records.append(
                        {
                            "model": name,
                            "actual": actual_label,
                            "predicted": predicted_label,
                            "count": int(matrix[actual_idx, predicted_idx]),
                        }
                    )
        except Exception:
            logger.exception("Benchmark model %s failed and was skipped", name)

    results = pd.DataFrame(rows)
    if not results.empty:
        results = results.sort_values(["macro_f1", "accuracy"], ascending=False)
    write_dataframe(results, config.output_dir / "model_results.csv")
    save_confusion_records(confusion_records, config.output_dir)
    plot_confusion_matrix_grid(
        confusion_records,
        results,
        list(encoder.classes_),
        config.output_dir / "confusion_matrix_grid.png",
        config.confusion_matrix_top_n,
    )
    confusion_df = pd.DataFrame(confusion_records)
    return results, confusion_df


def run_grid_search(selected_features: pd.DataFrame, labels: pd.Series, config: PipelineConfig, logger: logging.Logger) -> pd.DataFrame:
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    X = selected_features.astype("float32")

    search_specs = [
        (
            "PCA + LinearSVC",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("reduce", PCA(svd_solver="randomized", random_state=config.random_state)),
                    ("model", LinearSVC(random_state=config.random_state, dual=False, max_iter=10000)),
                ]
            ),
            {
                "reduce__n_components": [20, min(config.pca_components, X.shape[1] - 1)],
                "model__C": [0.1, 1.0, 10.0],
            },
        ),
        (
            "ElasticNet + LogisticRegression",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            penalty="elasticnet",
                            solver="saga",
                            max_iter=5000,
                            random_state=config.random_state,
                        ),
                    ),
                ]
            ),
            {
                "model__C": [0.1, 1.0, 10.0],
                "model__l1_ratio": [0.2, 0.5, 0.8],
            },
        ),
        (
            "KernelPCA + LogisticRegression",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("reduce", KernelPCA(n_components=min(config.pca_components, X.shape[1] - 1), kernel="rbf")),
                    ("model", LogisticRegression(max_iter=5000, random_state=config.random_state)),
                ]
            ),
            {
                "reduce__gamma": list(config.kernel_pca_gamma_values),
                "model__C": [0.1, 1.0, 10.0],
            },
        ),
        (
            "RBF SVM",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("model", SVC(kernel="rbf")),
                ]
            ),
            {
                "model__C": [0.5, 1.0, 2.0],
                "model__gamma": ["scale", 0.01, 0.001],
            },
        ),
    ]

    rows = []
    best_params: dict[str, object] = {}
    for name, pipeline, param_grid in tqdm(search_specs, desc="Grid search"):
        try:
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                scoring="f1_macro",
                cv=config.grid_search_cv,
                n_jobs=1,
                refit=True,
            )
            search.fit(X, y)
            best_params[name] = search.best_params_
            cv_results = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
            cv_results.insert(0, "search_name", name)
            rows.append(cv_results)
        except Exception:
            logger.exception("Grid search for %s failed and was skipped", name)

    if rows:
        results = pd.concat(rows, ignore_index=True).sort_values(["search_name", "rank_test_score"])
        write_dataframe(results, config.output_dir / "grid_search_results.csv")
        write_json(best_params, config.output_dir / "best_params.json")
        return results

    return pd.DataFrame()


def save_timings(timings: list[dict[str, object]], output_dir: Path) -> None:
    write_dataframe(pd.DataFrame(timings), output_dir / "step_timings.csv")


def main() -> None:
    config = parse_args()
    logger = setup_logging(config.output_dir, config.log_level)
    timings: list[dict[str, object]] = []

    run_step("save_config", lambda: write_json(asdict(config), config.output_dir / "run_config.json"), logger, timings)
    loaded = run_step("load_dataset", lambda: load_dataset(config), logger, timings)
    df, features, phenotype_features, labels = loaded

    ranked_feature_stds = run_step(
        "save_dataset_summary",
        lambda: save_dataset_summary(df, features, labels, config),
        logger,
        timings,
    )
    selected_genes = run_step(
        "save_readable_exports",
        lambda: save_readable_exports(df, labels, ranked_feature_stds, config),
        logger,
        timings,
    )
    selected_features, X_scaled, X_pca = run_step(
        "prepare_reduction_inputs",
        lambda: prepare_reduction_inputs(features, phenotype_features, selected_genes, config),
        logger,
        timings,
    )
    kernel_pca_outputs = run_step(
        "run_kernelpca_gamma_sweep",
        lambda: run_kernelpca_gamma_sweep(X_scaled, df["sampleID"], labels, config, logger),
        logger,
        timings,
        required=False,
    )
    kernel_pca_best_gamma = (
        kernel_pca_outputs[1]
        if kernel_pca_outputs is not None
        else config.kernel_pca_default_gamma
    )

    run_step("plot_class_distribution", lambda: plot_class_distribution(labels, config.output_dir), logger, timings, required=False)
    run_step("plot_top_variable_genes", lambda: plot_top_variable_genes(ranked_feature_stds, config.output_dir), logger, timings, required=False)
    run_step("run_pca_analysis", lambda: run_pca_analysis(X_scaled, df["sampleID"], labels, config), logger, timings, required=False)
    run_step("run_svd_analysis", lambda: run_svd_analysis(selected_features, df["sampleID"], labels, config), logger, timings, required=False)

    embedding_results = run_step(
        "run_embeddings",
        lambda: run_embeddings(selected_features, X_scaled, X_pca, df["sampleID"], labels, config, logger, kernel_pca_best_gamma),
        logger,
        timings,
        required=False,
    )
    model_outputs = run_step(
        "benchmark_models",
        lambda: benchmark_models(selected_features, labels, config, logger, kernel_pca_best_gamma),
        logger,
        timings,
        required=False,
    )
    cv_results = run_step(
        "run_cross_validation",
        lambda: run_cross_validation(selected_features, labels, build_model_specs(config, selected_features.shape[1], kernel_pca_best_gamma), config, logger),
        logger,
        timings,
        required=False,
    )
    run_step(
        "run_kmeans_analysis",
        lambda: run_kmeans_analysis(selected_features, df["sampleID"], labels, config),
        logger,
        timings,
        required=False,
    )
    if config.enable_grid_search:
        run_step(
            "run_grid_search",
            lambda: run_grid_search(selected_features, labels, config, logger),
            logger,
            timings,
            required=False,
        )

    logger.info("Loaded dataset with shape: %s rows x %s columns", df.shape[0], df.shape[1])
    logger.info("Benchmark feature source: top_%s_variable_genes", len(selected_genes))
    logger.info("Best KernelPCA gamma: %s", kernel_pca_best_gamma)
    if embedding_results is not None and not embedding_results.empty:
        logger.info("Embedding comparison:\n%s", embedding_results.to_string(index=False))
    model_results = model_outputs[0] if model_outputs is not None else None
    if model_results is not None and not model_results.empty:
        logger.info("Model ranking:\n%s", model_results.to_string(index=False))
    if cv_results is not None and not cv_results.empty:
        logger.info("Cross-validation summary:\n%s", cv_results.to_string(index=False))

    run_step(
        "plot_model_performance_summary",
        lambda: plot_model_performance_summary(model_results if model_results is not None else pd.DataFrame(), config.output_dir / "model_performance_summary.png"),
        logger,
        timings,
        required=False,
    )
    run_step(
        "plot_classwise_f1_heatmap",
        lambda: plot_classwise_f1_heatmap(model_results if model_results is not None else pd.DataFrame(), config.output_dir / "classwise_f1_heatmap.png"),
        logger,
        timings,
        required=False,
    )
    run_step(
        "plot_holdout_vs_cv",
        lambda: plot_holdout_vs_cv(
            model_results if model_results is not None else pd.DataFrame(),
            cv_results if cv_results is not None else pd.DataFrame(),
            config.output_dir / "holdout_vs_cv.png",
        ),
        logger,
        timings,
        required=False,
    )
    run_step(
        "plot_embedding_metric_scatter",
        lambda: plot_embedding_metric_scatter(
            embedding_results if embedding_results is not None else pd.DataFrame(),
            config.output_dir / "embedding_metric_scatter.png",
        ),
        logger,
        timings,
        required=False,
    )
    save_timings(timings, config.output_dir)


if __name__ == "__main__":
    main()
