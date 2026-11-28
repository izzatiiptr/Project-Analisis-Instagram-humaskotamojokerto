"""Perbandingan kernel SVM pada TF-IDF dan Word2Vec dengan evaluasi berkelompok."""

import tempfile
import zlib

from gensim.models import Word2Vec
from joblib import Memory, dump
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, make_scorer, precision_recall_fscore_support, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

from .data import PUBLIC_CLASSES, SPAM, write_csv


def stable_word_hash(word):
    return zlib.crc32(word.encode("utf-8"))


class MeanWord2Vec(TransformerMixin, BaseEstimator):
    def __init__(self, vector_size=64, window=5, min_count=2, epochs=15, seed=2026):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.seed = seed

    def fit(self, X, y=None):
        sentences = [str(text).split() for text in X]
        model = Word2Vec(
            vector_size=self.vector_size, window=self.window, min_count=self.min_count,
            epochs=self.epochs, workers=1, seed=self.seed, sg=1, hashfxn=stable_word_hash,
        )
        model.build_vocab(sentences)
        if not model.wv.key_to_index:
            raise ValueError("Kosakata Word2Vec kosong. Periksa jumlah komentar dan token yang berulang.")
        model.train(sentences, total_examples=model.corpus_count, epochs=self.epochs)
        self.vectors_ = model.wv
        return self

    def transform(self, X):
        check_is_fitted(self, "vectors_")
        result = np.zeros((len(X), self.vector_size), dtype=np.float32)
        for i, text in enumerate(X):
            token_vectors = [self.vectors_[w] for w in str(text).split() if w in self.vectors_]
            if token_vectors:
                result[i] = np.mean(token_vectors, axis=0)
        return result


def group_class_support(labels, groups):
    return (
        pd.DataFrame({"kelas": labels, "grup": groups}).drop_duplicates()
        .groupby("kelas")["grup"].nunique().reindex(PUBLIC_CLASSES, fill_value=0)
    )


def best_cv(labels, groups, n_splits, seed, tries=24):
    support = group_class_support(labels, groups)
    if (support < n_splits).any():
        raise ValueError(f"Jumlah grup per kelas kurang untuk {n_splits} fold: {support.to_dict()}.")
    indices = np.arange(len(labels))
    baseline = np.array([(labels == cls).mean() for cls in PUBLIC_CLASSES])
    best = None
    for attempt in range(tries):
        folds = list(StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed + attempt
        ).split(indices, labels, groups))
        if not all(len(set(labels[val])) == len(PUBLIC_CLASSES)
                   and len(set(labels[fit])) == len(PUBLIC_CLASSES) for fit, val in folds):
            continue
        divergence = sum(
            np.abs(np.array([(labels[val] == cls).mean() for cls in PUBLIC_CLASSES]) - baseline).mean()
            + abs(len(val) / len(labels) - 1 / n_splits)
            for _, val in folds
        )
        if best is None or divergence < best[0]:
            best = (divergence, folds)
    if best is None:
        raise ValueError(f"Pemisahan {n_splits} fold tanpa percampuran grup gagal. Periksa dukungan kelas dan ukuran grup.")
    return best[1]


def make_split(labels, groups, n_splits, seed):
    """Pilih pembagian dari ukuran dan proporsi label, tanpa memakai metrik model."""
    indices = np.arange(len(labels))
    proportions = np.array([(labels == cls).mean() for cls in PUBLIC_CLASSES])
    holdouts = []
    for attempt in range(20):
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + attempt)
        for train, test in splitter.split(indices, labels, groups):
            if len(set(labels[test])) != len(PUBLIC_CLASSES):
                continue
            if (group_class_support(labels[train], groups[train]) < n_splits).any():
                continue
            test_proportions = np.array([(labels[test] == cls).mean() for cls in PUBLIC_CLASSES])
            loss = abs(len(test) / len(labels) - 0.2) + np.abs(test_proportions - proportions).mean()
            holdouts.append((loss, train, test))
    for _, train, test in sorted(holdouts, key=lambda item: item[0]):
        try:
            folds = best_cv(labels[train], groups[train], n_splits, seed + 500)
        except ValueError:
            continue
        if set(groups[train]) & set(groups[test]):
            raise RuntimeError("Grup komentar mirip bocor antara data latih dan uji.")
        if any(set(groups[train[a]]) & set(groups[train[b]]) for a, b in folds):
            raise RuntimeError("Grup komentar mirip bocor di cross-validation.")
        return train, test, folds
    raise ValueError(
        "Pemisahan holdout sekitar 80:20 dan CV grup gagal. "
        "Periksa jumlah grup per kelas atau turunkan --folds."
    )


def build_scenario(features, kernel, seed, grid_size, memory):
    if features == "tfidf":
        steps = [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("chi2", SelectPercentile(score_func=chi2)),
        ]
        grid = {"chi2__percentile": [50, 100]}
    else:
        steps = [("word2vec", MeanWord2Vec(seed=seed)), ("scale", StandardScaler())]
        grid = {}
    steps.append(("svm", SVC(
        kernel=kernel, class_weight="balanced", decision_function_shape="ovr",
        random_state=seed,
    )))
    grid["svm__C"] = [1.0, 10.0] if grid_size == "ringkas" else [0.1, 1.0, 10.0]
    if kernel != "linear":
        grid["svm__gamma"] = ["scale", 0.1] if grid_size == "ringkas" else ["scale", 0.01, 0.1]
    if kernel == "poly":
        grid["svm__degree"] = [2, 3]
        grid["svm__coef0"] = [1.0] if grid_size == "ringkas" else [0.0, 1.0]
    return Pipeline(steps, memory=memory), grid


def model_plots(report, confusion, roc, best, output):
    fig, ax = plt.subplots(figsize=(8.5, 6))
    names = ["Apresiasi", "Pertanyaan", "Keluhan/kritik", "Saran", "Lainnya"]
    ConfusionMatrixDisplay(confusion, display_labels=names).plot(
        ax=ax, xticks_rotation=25, cmap="Blues", colorbar=False,
    )
    ax.set(xlabel="Prediksi", ylabel="Label acuan", title=f"Confusion matrix data uji\n{best}")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix_terbaik.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for cls, group in roc.loc[roc["skenario"].eq(best)].groupby("kelas", sort=False):
        ax.plot(group["false_positive_rate"], group["true_positive_rate"],
                label=f"{cls} ({group['auc'].iloc[0]:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.6", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"ROC One-vs-Rest pada data uji\n{best}", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(title="Kelas (AUC)", loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "roc_terbaik.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    ordered = report.sort_values("f1_macro_cv_mean")
    ax.barh(ordered["skenario"], ordered["f1_macro_cv_mean"], xerr=ordered["f1_macro_cv_std"],
            color="#267672", alpha=0.85, capsize=3)
    ax.set(xlabel="Macro F1 CV (rata-rata dan simpangan baku)", xlim=(0, 1))
    fig.tight_layout()
    fig.savefig(output / "perbandingan_cv.png", dpi=150)
    plt.close(fig)


def run_models(comments, config, out, normalizer):
    roster = comments[["id_komentar", "id_postingan", "teks_kosong", "kategori_respons", "grup_cosine"]].copy()
    roster["status_model"] = np.select(
        [roster["teks_kosong"].to_numpy(dtype=bool),
         roster["kategori_respons"].isna().to_numpy(dtype=bool),
         roster["kategori_respons"].eq(SPAM).fillna(False).to_numpy(dtype=bool)],
        ["Teks kosong", "Label kosong", "Promosi atau spam"],
        default="Masuk SVM",
    )
    status_counts = roster["status_model"].value_counts().to_dict()
    write_csv(roster, out / "cakupan_model.csv")
    data = comments.loc[roster["status_model"].eq("Masuk SVM")].reset_index(drop=True)
    labels = data["kategori_respons"].to_numpy(dtype=str)
    groups = data["grup_cosine"].to_numpy(dtype=str)
    texts = data["teks_bersih"].to_numpy(dtype=str)
    missing = set(PUBLIC_CLASSES) - set(labels)
    if missing:
        raise ValueError(
            "Kelas model belum lengkap: " + ", ".join(sorted(missing)) +
            ". Isi label untuk kelima kategori atau jalankan --eda-saja."
        )
    train, test, folds = make_split(labels, groups, config.folds, config.seed)
    roster = data[["id_komentar", "id_postingan", "kategori_respons", "grup_cosine"]].copy()
    roster["partisi"] = "latih"
    roster.loc[test, "partisi"] = "uji"
    roster["fold_validasi"] = pd.Series(pd.NA, index=roster.index, dtype="Int64")
    for fold, (_, validation) in enumerate(folds, 1):
        roster.loc[train[validation], "fold_validasi"] = fold
    write_csv(roster, out / "pembagian_data.csv")
    count_table = (
        roster.groupby(["partisi", "fold_validasi", "kategori_respons"], dropna=False)
        .size().rename("jumlah").reset_index()
    )
    write_csv(count_table, out / "distribusi_pembagian_data.csv")

    metric_rows, fold_rows, class_rows, roc_rows, confusion_rows, prediction_rows = [], [], [], [], [], []
    fitted = []
    scorer = make_scorer(
        f1_score, labels=list(PUBLIC_CLASSES), average="macro", pos_label=None, zero_division=0
    )
    with tempfile.TemporaryDirectory(prefix="cache_svm_", dir=out) as temporary:
        memory = Memory(temporary, verbose=0)
        for feature in ("tfidf", "word2vec"):
            for kernel in ("linear", "poly", "rbf"):
                name = f"{feature.upper()} + {kernel.upper() if kernel == 'rbf' else kernel}"
                print(f"Melatih {name}", flush=True)
                pipeline, grid = build_scenario(feature, kernel, config.seed, config.grid, memory)
                search = GridSearchCV(
                    pipeline, grid, scoring=scorer, cv=folds, refit=True,
                    error_score="raise", n_jobs=config.jobs,
                ).fit(texts[train], labels[train])
                search.best_estimator_.set_params(memory=None)
                fitted.append((feature, kernel, name, search))

    # Tetapkan skenario terbaik sebelum menghitung metrik dari data uji.
    best_search = max(fitted, key=lambda item: item[3].best_score_)
    best_name = best_search[2]
    best_score = best_search[3].best_score_
    best_pipeline = best_search[3].best_estimator_
    best_confusion = None
    y_test = labels[test]
    for feature, kernel, name, search in fitted:
        model = search.best_estimator_
        result = search.cv_results_
        for fold in range(config.folds):
            fold_rows.append((name, fold + 1, result[f"split{fold}_test_score"][search.best_index_]))
        predicted = model.predict(texts[test])
        scores = model.decision_function(texts[test])
        metrics = precision_recall_fscore_support(
            y_test, predicted, labels=list(PUBLIC_CLASSES), zero_division=0
        )
        per_class_auc = []
        for i, cls in enumerate(PUBLIC_CLASSES):
            col = np.flatnonzero(model.classes_ == cls).item()
            actual = y_test == cls
            auc = roc_auc_score(actual, scores[:, col])
            per_class_auc.append(auc)
            fpr, tpr, _ = roc_curve(actual, scores[:, col])
            roc_rows.extend((name, cls, a, b, auc) for a, b in zip(fpr, tpr))
            class_rows.append((name, cls, *(m[i] for m in metrics), auc))
        conf = confusion_matrix(y_test, predicted, labels=list(PUBLIC_CLASSES))
        if name == best_name:
            best_confusion = conf
        confusion_rows.extend((name, actual, pred, int(conf[i, j]))
                              for i, actual in enumerate(PUBLIC_CLASSES)
                              for j, pred in enumerate(PUBLIC_CLASSES))
        prediction_rows.extend((name, key, actual, pred) for key, actual, pred in zip(
            data.loc[test, "id_komentar"], y_test, predicted
        ))
        metric_rows.append({
            "skenario": name, "fitur": feature, "kernel": kernel,
            "f1_macro_cv_mean": search.best_score_,
            "f1_macro_cv_std": result["std_test_score"][search.best_index_],
            "akurasi_uji": accuracy_score(y_test, predicted),
            "balanced_accuracy_uji": balanced_accuracy_score(y_test, predicted),
            "precision_macro_uji": float(metrics[0].mean()),
            "recall_macro_uji": float(metrics[1].mean()),
            "f1_macro_uji": float(metrics[2].mean()),
            "auc_macro_ovr_uji": float(np.mean(per_class_auc)),
            "parameter_terbaik": repr(search.best_params_),
            "kombinasi_grid": len(result["params"]),
        })

    report = pd.DataFrame(metric_rows).sort_values("f1_macro_cv_mean", ascending=False, kind="stable")
    report["model_terpilih"] = report["skenario"].eq(best_name)
    write_csv(report, out / "perbandingan_svm.csv")
    write_csv(pd.DataFrame(fold_rows, columns=["skenario", "fold", "f1_macro"]),
              out / "skor_validasi_per_fold.csv")
    write_csv(pd.DataFrame(class_rows, columns=[
        "skenario", "kelas", "precision", "recall", "f1", "support_uji", "auc_ovr"
    ]), out / "metrik_per_kelas.csv")
    write_csv(pd.DataFrame(confusion_rows, columns=["skenario", "label_acuan", "prediksi", "jumlah"]),
              out / "confusion_matrix.csv")
    write_csv(pd.DataFrame(prediction_rows, columns=["skenario", "id_komentar", "label_acuan", "prediksi"]),
              out / "prediksi_uji.csv")
    roc = pd.DataFrame(roc_rows, columns=["skenario", "kelas", "false_positive_rate", "true_positive_rate", "auc"])
    write_csv(roc, out / "roc_ovr.csv")
    model_plots(report, best_confusion, roc, best_name, out)
    dump({
        "model": best_pipeline, "skenario": best_name, "sumber_label": config.label,
        "kamus_slang": normalizer.slang, "koreksi_typo": normalizer.correction,
    }, out / "model_terbaik.joblib", compress=3)

    best_row = report.loc[report["model_terpilih"]].iloc[0]
    return {
        "skenario": best_name,
        "f1_macro_cv": float(best_score),
        "f1_macro_uji": float(best_row["f1_macro_uji"]),
        "auc_macro_uji": float(best_row["auc_macro_ovr_uji"]),
        "n_latih": len(train), "n_uji": len(test), "jumlah_fold": config.folds,
        "proporsi_uji_aktual": len(test) / len(data),
        "jumlah_grup_latih": len(set(groups[train])),
        "jumlah_grup_uji": len(set(groups[test])),
        "status_cakupan_model": {key: int(value) for key, value in status_counts.items()},
    }
