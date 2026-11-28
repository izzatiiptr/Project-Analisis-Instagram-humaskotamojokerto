"""EDA, engagement, komposisi respons, serta rangkuman temuan dari data."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2

from .data import CONTENT_CLASSES, PUBLIC_CLASSES, SPAM, write_csv
from .preprocess import PLACEHOLDERS

WEEKDAYS = ("Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu")
UNLABELED = "Belum terlabel"
COMPLAINT = "Keluhan atau kritik"


def summarize_engagement(frame, key):
    return frame.groupby(key, sort=False, dropna=False).agg(
        n_postingan=("id_postingan", "size"),
        n_engagement_valid=("engagement_total", "count"),
        n_suka_valid=("likes_count", "count"),
        n_komentar_ig_valid=("comments_count_IG", "count"),
        rerata_suka=("likes_count", "mean"),
        rerata_komentar_ig=("comments_count_IG", "mean"),
        rerata_engagement=("engagement_total", "mean"),
        median_engagement=("engagement_total", "median"),
        total_engagement_teramati=("engagement_total", lambda s: s.sum(min_count=1)),
        rerata_engagement_rate_persen=("engagement_rate_persen", "mean"),
        median_engagement_rate_persen=("engagement_rate_persen", "median"),
    ).reset_index()


def composition(frame, key, categories=None):
    """Hitung proporsi terhadap lima kelas respons pada kelompok yang sama."""
    base = (frame if categories is None else categories)[[key]].drop_duplicates()
    public = frame.loc[frame["kategori_respons"].isin(PUBLIC_CLASSES) & ~frame["teks_kosong"]]
    sizes = public.groupby([key, "kategori_respons"], dropna=False).size().rename("jumlah").reset_index()
    index = base.merge(pd.DataFrame({"kategori_respons": PUBLIC_CLASSES}), how="cross")
    result = index.merge(sizes, how="left", on=[key, "kategori_respons"])
    result["jumlah"] = result["jumlah"].fillna(0).astype(int)
    result["total_respons_publik"] = result.groupby(key, dropna=False)["jumlah"].transform("sum")
    result["persentase"] = 100 * result["jumlah"] / result["total_respons_publik"].replace(0, np.nan)
    return result


def comment_coverage(frame, key, categories=None):
    local = frame.assign(
        kosong=frame["teks_kosong"],
        tanpa_label=~frame["teks_kosong"] & frame["kategori_respons"].isna(),
        spam=~frame["teks_kosong"] & frame["kategori_respons"].eq(SPAM).fillna(False),
        respons_publik=~frame["teks_kosong"] & frame["kategori_respons"].isin(PUBLIC_CLASSES),
    )
    stats = local.groupby(key, sort=False, dropna=False).agg(
        n_komentar=("id_komentar", "size"), n_kosong=("kosong", "sum"),
        n_tanpa_label=("tanpa_label", "sum"), n_spam=("spam", "sum"),
        n_respons_publik=("respons_publik", "sum"),
    ).reset_index()
    if categories is not None:
        stats = categories[[key]].drop_duplicates().merge(stats, on=key, how="left")
        for column in stats.columns[1:]:
            stats[column] = stats[column].fillna(0).astype(int)
    stats["n_berlabel_non_kosong"] = stats["n_spam"] + stats["n_respons_publik"]
    stats["spam_persen_dari_berlabel"] = (
        100 * stats["n_spam"] / stats["n_berlabel_non_kosong"].replace(0, np.nan)
    )
    return stats


def response_keywords(comments, top):
    """Ambil kata/frasa yang terkait positif dengan kelas keluhan."""
    public = comments.loc[comments["kategori_respons"].isin(PUBLIC_CLASSES) & ~comments["teks_kosong"]]
    target = public["kategori_respons"].eq(COMPLAINT).to_numpy(dtype=bool)
    columns = ["kata_kunci", "chi_square", "p_value", "komentar_keluhan_memuat", "komentar_lain_memuat",
               "persen_dalam_keluhan", "persen_dalam_respons_lain"]
    if not target.any() or target.all():
        return pd.DataFrame(columns=columns)
    words = CountVectorizer(
        binary=True, ngram_range=(1, 2), min_df=2, stop_words=sorted(PLACEHOLDERS),
    )
    try:
        matrix = words.fit_transform(public["teks_bersih"])
    except ValueError as error:
        if "empty vocabulary" in str(error) or "no terms remain" in str(error).lower():
            return pd.DataFrame(columns=columns)
        raise
    scores, p_values = chi2(matrix, target)
    in_complaint = np.asarray(matrix[target].sum(axis=0)).ravel()
    elsewhere = np.asarray(matrix[~target].sum(axis=0)).ravel()
    table = pd.DataFrame({
        "kata_kunci": words.get_feature_names_out(), "chi_square": scores, "p_value": p_values,
        "komentar_keluhan_memuat": in_complaint, "komentar_lain_memuat": elsewhere,
        "persen_dalam_keluhan": 100 * in_complaint / target.sum(),
        "persen_dalam_respons_lain": 100 * elsewhere / (~target).sum(),
    })
    return (
        table.loc[table["persen_dalam_keluhan"].gt(table["persen_dalam_respons_lain"])]
        .sort_values(["chi_square", "komentar_keluhan_memuat", "kata_kunci"],
                     ascending=[False, False, True]).head(top)
    )


def social_plots(by_content, monthly_posts, by_month, out):
    table = by_content.pivot(index="jenis_konten", columns="kategori_respons", values="persentase")
    table = table.loc[table.notna().any(axis=1)].reindex(columns=PUBLIC_CLASSES)
    if not table.empty:
        fig, ax = plt.subplots(figsize=(12, 5))
        table.plot.barh(stacked=True, ax=ax, color=["#2f8572", "#4a80bf", "#cb6352", "#d1a34c", "#8895a7"])
        ax.set(xlabel="Persen dari lima kelas respons berlabel", ylabel="", xlim=(0, 100))
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "komposisi_respons_jenis_konten.png", dpi=150)
        plt.close(fig)

    counts = (
        by_month.pivot(index="bulan_komentar", columns="kategori_respons", values="jumlah")
        .reindex(index=monthly_posts["bulan_unggah"], columns=PUBLIC_CLASSES, fill_value=0)
    )
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    upper.bar(monthly_posts["bulan_unggah"], monthly_posts["n_postingan"], color="#316782")
    upper.set(ylabel="Jumlah postingan")
    for cls in PUBLIC_CLASSES:
        lower.plot(counts.index, counts[cls].fillna(0), marker="o", label=cls)
    lower.set(ylabel="Jumlah respons publik", xlabel="Bulan (WIB)")
    lower.legend(ncols=2, fontsize=8)
    lower.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out / "tren_bulanan.png", dpi=150)
    plt.close(fig)


def compile_analysis(posts, comments, groups, config, out):
    posts = posts.copy()
    posts["bulan_unggah"] = posts["timestamp_wib"].dt.to_period("M").astype(str)
    posts["jam_unggah"] = posts["timestamp_wib"].dt.hour
    posts["hari_unggah"] = posts["timestamp_wib"].dt.dayofweek.map(dict(enumerate(WEEKDAYS)))
    posts["jenis_konten"] = posts["jenis_konten"].fillna(UNLABELED)
    # Jumlah komentar Instagram mencakup balasan. Suka yang tersembunyi tetap kosong.
    posts["engagement_total"] = posts["likes_count"] + posts["comments_count_IG"]
    posts["engagement_rate_persen"] = np.nan
    if config.followers:
        posts["engagement_rate_persen"] = 100 * posts["engagement_total"].astype(float) / config.followers
    coverage = comments.groupby("id_postingan").size()
    posts["n_komentar_di_dataset"] = posts["id_postingan"].map(coverage).fillna(0).astype(int)
    posts["status_cakupan_komentar"] = np.select(
        [posts["n_komentar_di_dataset"].gt(0).to_numpy(),
         posts["comments_count_IG"].eq(0).fillna(False).to_numpy(dtype=bool),
         posts["comments_count_IG"].gt(0).fillna(False).to_numpy(dtype=bool)],
        ["Ada di dataset", "Nol komentar Instagram", "Belum terambil"],
        default="Jumlah Instagram tidak diketahui",
    )

    comment_data = comments.merge(
        posts[["id_postingan", "jenis_konten", "bulan_unggah", "format_postingan", "status_kolaborasi"]],
        on="id_postingan", validate="many_to_one",
    ).merge(groups, on="id_komentar", how="left", validate="one_to_one")
    comment_data["bulan_komentar"] = comment_data["timestamp_wib"].dt.to_period("M").astype("string")
    dated = comment_data.loc[comment_data["timestamp_wib"].between(
        config.start, config.end, inclusive="left"
    )].copy()
    post_output = ["id_postingan", "kode_akun_anonim", "timestamp_wib", "jenis_konten", "format_postingan",
                   "status_kolaborasi", "bulan_unggah", "hari_unggah", "jam_unggah", "panjang_caption_kata",
                   "jumlah_hashtag", "likes_count", "comments_count_IG", "n_komentar_di_dataset",
                   "status_cakupan_komentar", "engagement_total", "engagement_rate_persen"]
    comment_output = ["id_komentar", "id_postingan", "kode_akun_anonim", "timestamp_wib", "bulan_komentar", "bulan_unggah",
                      "jenis_konten", "format_postingan", "status_kolaborasi", "kategori_respons",
                      "polaritas_turunan", "teks_kosong", "panjang_komentar_kata", "jumlah_emoji",
                      "ada_mention", "teks_bersih", "grup_cosine", "ukuran_grup",
                      *[key for key in ("like_count", "reply_count", "sumber") if key in comment_data]]
    write_csv(posts[post_output], out / "postingan_eda.csv")
    write_csv(comment_data[comment_output], out / "komentar_bersih.csv")

    dimensions = ("jenis_konten", "format_postingan", "status_kolaborasi", "hari_unggah",
                  "jam_unggah", "bulan_unggah")
    engagement = {key: summarize_engagement(posts, key) for key in dimensions}
    months = pd.period_range(config.start, config.end - pd.Timedelta(days=1), freq="M").astype(str)
    monthly_posts = engagement["bulan_unggah"].set_index("bulan_unggah").reindex(months)
    for col in ("n_postingan", "n_engagement_valid", "n_suka_valid", "n_komentar_ig_valid"):
        monthly_posts[col] = monthly_posts[col].fillna(0).astype(int)
    engagement["bulan_unggah"] = monthly_posts.rename_axis("bulan_unggah").reset_index()
    for key, table in engagement.items():
        write_csv(table, out / f"engagement_per_{key}.csv")

    by_content = composition(comment_data, "jenis_konten", posts)
    for key in ("jenis_konten", "format_postingan", "status_kolaborasi", "bulan_unggah", "id_postingan"):
        table = by_content if key == "jenis_konten" else composition(comment_data, key, posts)
        write_csv(table, out / f"komposisi_respons_per_{key}.csv")
        write_csv(comment_coverage(comment_data, key, posts), out / f"cakupan_respons_per_{key}.csv")
    by_month = composition(dated, "bulan_komentar")
    all_months = pd.DataFrame({"bulan_komentar": months}).merge(
        pd.DataFrame({"kategori_respons": PUBLIC_CLASSES}), how="cross"
    )
    by_month = all_months.merge(by_month, on=["bulan_komentar", "kategori_respons"], how="left")
    for col in ("jumlah", "total_respons_publik"):
        by_month[col] = by_month[col].fillna(0).astype(int)
    coverage_month = pd.DataFrame({"bulan_komentar": months}).merge(
        comment_coverage(dated, "bulan_komentar"), on="bulan_komentar", how="left"
    )
    for col in coverage_month.columns[1:-1]:
        coverage_month[col] = coverage_month[col].fillna(0).astype(int)
    write_csv(by_month, out / "tren_komentar_bulanan.csv")
    write_csv(coverage_month, out / "cakupan_respons_per_bulan_komentar.csv")
    keywords = response_keywords(comment_data, config.top_kata)
    write_csv(keywords, out / "kata_kunci_keluhan.csv")
    social_plots(by_content, engagement["bulan_unggah"], by_month, out)

    run_summary = {
        "suka_tidak_tersedia": int(posts["likes_count"].isna().sum()),
        "engagement_terhitung": int(posts["engagement_total"].notna().sum()),
        "postingan_dengan_komentar_dimiliki": int(posts["n_komentar_di_dataset"].gt(0).sum()),
        "postingan_komentar_belum_terambil": int(posts["status_cakupan_komentar"].eq("Belum terambil").sum()),
        "respons_per_kelas": {
            str(key): int(value) for key, value in
            comment_data.loc[~comment_data["teks_kosong"], "kategori_respons"].value_counts().items()
        },
        "teks_kosong": int(comment_data["teks_kosong"].sum()),
        "komentar_non_kosong_tanpa_label": int(
            (~comment_data["teks_kosong"] & comment_data["kategori_respons"].isna()).sum()
        ),
        "akun_komentar_unik": int(comment_data["kode_akun_anonim"].nunique()),
        "teks_hanya_mention": int(comment_data["teks_bersih"].eq("hanyasebutakun").sum()),
        "teks_non_kosong_tanpa_token_lain": int(comment_data["teks_bersih"].eq("tanpafitur").sum()),
    }
    return comment_data, run_summary, engagement, by_content, keywords


def write_findings(out: Path, config, summary, engagement, by_content, keywords):
    model = summary.get("model")
    audit = summary["data"]
    eda = summary["analisis"]
    lines = [
        "# Analisis Respons Publik Instagram Pemkot Mojokerto",
        "",
        f"Periode unggah **{config.start:%d/%m/%Y}–{config.end - pd.Timedelta(days=1):%d/%m/%Y} WIB**. "
        f"Sumber anotasi yang dipakai adalah **{config.label}**.",
        "",
        "## Karakteristik konten dan keterlibatan",
        "",
        f"Data mencakup {audit['postingan_periode']} postingan dan "
        f"{audit['komentar_dari_postingan_periode']} komentar yang terambil. "
        f"Engagement total dapat dihitung untuk {eda['engagement_terhitung']} postingan. "
        f"Jumlah suka tidak tersedia pada {eda['suka_tidak_tersedia']} postingan.",
    ]
    if config.followers:
        lines.append(f"Engagement rate menggunakan satu angka pengikut saat pengambilan data, yaitu {config.followers:,}.")
    else:
        lines.append("Engagement rate kosong karena jumlah pengikut saat pengambilan data belum diberikan.")
    eligible = engagement["jenis_konten"].loc[lambda x:
        x["n_engagement_valid"].ge(config.min_grup) & x["jenis_konten"].isin(CONTENT_CLASSES)
    ].sort_values("rerata_engagement", ascending=False)
    if len(eligible):
        row = eligible.iloc[0]
        lines.append(
            f"Di antara jenis konten dengan minimal {config.min_grup} postingan yang memiliki data engagement, "
            f"**{row['jenis_konten']}** memiliki rerata tertinggi, {row['rerata_engagement']:.1f} interaksi "
            f"pada {row['n_engagement_valid']} postingan."
        )
    lines.extend(["", "## Kinerja SVM", ""])
    if model:
        lines.append(
            f"**{model['skenario']}** terpilih dari macro F1 cross-validation "
            f"sebesar {model['f1_macro_cv']:.3f}. Pada {model['n_uji']} komentar uji, "
            f"macro F1 sebesar {model['f1_macro_uji']:.3f} dan macro AUC One-vs-Rest sebesar "
            f"{model['auc_macro_uji']:.3f}."
        )
        if config.label == "chatgpt":
            lines.append("Skor ini mengukur kecocokan prediksi dengan anotasi awal ChatGPT.")
    else:
        lines.append("Pelatihan dilewati dalam mode EDA.")
    lines.extend(["", "## Pola respons dan implikasi komunikasi", ""])
    ranking = by_content.loc[
        by_content["kategori_respons"].eq(COMPLAINT)
        & by_content["jenis_konten"].isin(CONTENT_CLASSES)
        & by_content["total_respons_publik"].ge(config.min_grup)
    ].sort_values("persentase", ascending=False)
    if len(ranking):
        row = ranking.iloc[0]
        lines.append(
            f"Proporsi keluhan tertinggi di antara jenis konten dengan minimal {config.min_grup} respons "
            f"berlabel ditemukan pada **{row['jenis_konten']}**, "
            f"yaitu {row['persentase']:.1f}% ({row['jumlah']}/{row['total_respons_publik']}). "
            "Tinjau postingan dan isi keluhannya untuk menentukan informasi yang perlu diperjelas."
        )
    if len(keywords):
        terms = ", ".join(f"`{term}`" for term in keywords["kata_kunci"].head(5))
        lines.append(
            f"Kata dan frasa dengan asosiasi Chi-square tertinggi untuk keluhan meliputi {terms}. "
            "Periksa konteks kemunculannya sebelum menetapkan topik prioritas."
        )
    lines.append(
        f"Tren berdasarkan waktu komentar memakai jendela WIB yang sama. "
        f"Sebanyak {audit['komentar_di_luar_jendela_waktu']} komentar di luar jendela "
        "tetap dihitung saat merangkum respons terhadap postingan dalam periode."
    )
    lines.append(
        "Persentase berasal dari komentar utama yang berhasil diambil. Satu postingan yang sangat ramai "
        "dapat memengaruhi komposisi kategori. Gunakan tabel per postingan untuk memeriksa pengaruhnya."
    )
    (out / "Ringkasan.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
