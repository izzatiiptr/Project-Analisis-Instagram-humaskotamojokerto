"""Pemuatan dan audit dataset Excel yang sudah diberi label."""

from pathlib import Path
import re
from urllib.parse import urlsplit

import pandas as pd
from sklearn.metrics import cohen_kappa_score

PUBLIC_CLASSES = (
    "Apresiasi",
    "Pertanyaan",
    "Keluhan atau kritik",
    "Saran",
    "Lainnya",
)
SPAM = "Promosi atau spam"
RESPONSE_CLASSES = (*PUBLIC_CLASSES, SPAM)
CONTENT_CLASSES = (
    "Kebijakan dan layanan publik",
    "Kegiatan pimpinan dan seremonial",
    "Event, budaya, dan pariwisata",
    "Program sosial dan pemberdayaan",
    "Prestasi dan penghargaan",
    "Imbauan dan informasi umum",
)
LABEL_ALIASES = {
    **{x.casefold(): x for x in RESPONSE_CLASSES},
    "keluhan": "Keluhan atau kritik",
    "kritik": "Keluhan atau kritik",
    "keluhan/kritik": "Keluhan atau kritik",
    "promosi/spam": SPAM,
    "spam": SPAM,
}

POST_COLUMNS = (
    "id_postingan", "baris_sumber", "caption_anonim", "timestamp_wib",
    "format_postingan", "status_kolaborasi", "likes_count", "comments_count_IG",
)
COMMENT_COLUMNS = (
    "id_komentar", "id_postingan", "baris_sumber", "teks_anonim", "timestamp_wib",
)


def write_csv(frame, path, *, index=False):
    frame.to_csv(path, index=index, encoding="utf-8-sig")


def check_columns(frame, columns, name):
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Kolom wajib belum tersedia di {name}: {', '.join(missing)}")


def normalize_labels(series, aliases, column):
    normalized = series.astype("string").fillna("").str.strip().str.casefold()
    invalid = sorted(set(normalized) - {"", *aliases})
    if invalid:
        raise ValueError(f"Kategori tak dikenal di {column}: {', '.join(invalid)}")
    return normalized.map(aliases).astype("string")


def deduplicate(frame, key, sheet):
    frame[key] = frame[key].astype("string").str.strip()
    if frame[key].isna().any() or frame[key].eq("").any():
        raise ValueError(f"Ada ID kosong pada {sheet}.{key}.")
    duplicate_mask = frame.duplicated(key, keep=False)
    duplicate_rows = frame.loc[duplicate_mask]
    if duplicate_rows.drop_duplicates().duplicated(key).any():
        raise ValueError(f"Ada ID duplikat dengan isi bertentangan di {sheet}.{key}.")
    cleaned = frame.drop_duplicates(key).copy()
    return cleaned, len(frame) - len(cleaned)


def as_wib(series, context):
    def convert(value):
        stamp = pd.to_datetime(value, errors="coerce")
        if pd.notna(stamp) and stamp.tzinfo is not None:
            return stamp.tz_convert("Asia/Jakarta").tz_localize(None)
        return stamp

    stamps = pd.Series((convert(v) for v in series), index=series.index, dtype="datetime64[ns]")
    if (series.astype("string").fillna("").str.strip().ne("") & stamps.isna()).any():
        raise ValueError(f"Ada tanggal yang tidak dapat dibaca di {context}.")
    return stamps


def anonymize_accounts(posts, comments):
    values_by_table = []
    for frame, fields in ((comments, ("kode_akun_komentar", "comment_owner")),
                          (posts, ("kode_pemilik_akun", "post_owner"))):
        source = next((frame[field] for field in fields if field in frame), None)
        if source is None:
            names = pd.Series(pd.NA, index=frame.index, dtype="string")
        else:
            names = source.astype("string").str.strip().str.lstrip("@").str.casefold()
            names = names.replace("", pd.NA)
        values_by_table.append((frame, names))
    distinct = dict.fromkeys(name for _, names in values_by_table for name in names.dropna())
    codes = {name: f"U{i:04d}" for i, name in enumerate(distinct, 1)}
    for frame, names in values_by_table:
        frame["kode_akun_anonim"] = names.map(codes).astype("string")


def load_workbook(path, label_source, start, end):
    post_label = f"jenis_konten_{label_source}"
    response_label = f"kategori_respons_{label_source}"
    with pd.ExcelFile(path, engine="openpyxl") as book:
        posts = book.parse("Postingan", keep_default_na=False)
        comments = book.parse("Komentar", keep_default_na=False)
    check_columns(posts, (*POST_COLUMNS, post_label), "Postingan")
    check_columns(comments, (*COMMENT_COLUMNS, response_label), "Komentar")
    counts = {"baris_postingan_workbook": len(posts), "baris_komentar_workbook": len(comments)}
    posts, counts["duplikat_id_postingan_dihapus"] = deduplicate(posts, "id_postingan", "Postingan")
    comments, counts["duplikat_id_komentar_dihapus"] = deduplicate(comments, "id_komentar", "Komentar")
    comments["id_postingan"] = comments["id_postingan"].astype("string").str.strip()
    unknown = set(comments["id_postingan"]) - set(posts["id_postingan"])
    if unknown:
        raise ValueError(f"{len(unknown)} ID postingan pada komentar tidak ditemukan.")
    for frame, name in ((posts, "Postingan"), (comments, "Komentar")):
        frame["timestamp_wib"] = as_wib(frame["timestamp_wib"], name)
    if posts["timestamp_wib"].isna().any():
        raise ValueError("Waktu unggah postingan wajib ada agar periode dapat ditentukan.")
    posts["jenis_konten"] = normalize_labels(
        posts[post_label], {x.casefold(): x for x in CONTENT_CLASSES}, post_label
    )
    comments["kategori_respons"] = normalize_labels(
        comments[response_label], LABEL_ALIASES, response_label
    )
    for col in ("likes_count", "comments_count_IG"):
        values = pd.to_numeric(posts[col], errors="coerce")
        invalid = (
            posts[col].astype("string").fillna("").str.strip().ne("") & values.isna()
        ) | ((values < 0) & ~((col == "likes_count") & values.eq(-1)))
        if invalid.any():
            raise ValueError(f"Ada jumlah yang tidak valid di Postingan.{col}.")
        posts[col] = values.mask(values.lt(0)).astype("Int64")
    for col in ("like_count", "reply_count"):
        if col in comments:
            comments[col] = pd.to_numeric(comments[col], errors="coerce").astype("Int64")
    anonymize_accounts(posts, comments)
    counts["postingan_unik_sebelum_filter"] = len(posts)
    counts["komentar_unik_sebelum_filter"] = len(comments)
    all_posts = posts.copy()
    all_comments = comments.copy()
    posts = posts.loc[posts["timestamp_wib"].ge(start) & posts["timestamp_wib"].lt(end)].copy()
    if posts.empty:
        raise ValueError("Periode yang dipilih tidak memuat postingan.")
    comments = comments.loc[comments["id_postingan"].isin(posts["id_postingan"])].copy()
    counts.update(
        postingan_periode=len(posts), komentar_dari_postingan_periode=len(comments),
        postingan_tanpa_label=int(posts["jenis_konten"].isna().sum()),
        komentar_di_luar_jendela_waktu=int(
            (comments["timestamp_wib"].notna() & ~comments["timestamp_wib"].between(
                start, end, inclusive="left"
            )).sum()
        ),
        komentar_tanpa_waktu=int(comments["timestamp_wib"].isna().sum()),
    )
    return posts.reset_index(drop=True), comments.reset_index(drop=True), counts, all_posts, all_comments


def canonical_post_url(value):
    return urlsplit(str(value).strip()).path.rstrip("/")


def audit_raw(post_path, comment_path, posts, comments):
    """Periksa hubungan dan duplikat dari ekspor scraping tanpa mengekspor ID mentah."""
    raw_posts = pd.read_excel(post_path, sheet_name="Data", dtype=str, keep_default_na=False)
    raw_comments = pd.read_excel(comment_path, sheet_name="Data", dtype=str, keep_default_na=False)
    check_columns(raw_posts, ("id", "post_url"), Path(post_path).name)
    check_columns(raw_comments, ("comment_url", "post_url"), Path(comment_path).name)
    raw_post_url = raw_posts["post_url"].map(canonical_post_url)
    raw_comment_post = raw_comments["post_url"].map(canonical_post_url)
    urls = raw_comments["comment_url"].map(canonical_post_url)
    ids = urls.str.extract(r"/c/([^/]+)$", expand=False).replace("", pd.NA)
    if ids.isna().any():
        raise ValueError("Ada URL komentar mentah tanpa ID setelah /c/.")
    post_rows = pd.to_numeric(posts["baris_sumber"], errors="coerce").astype("Int64") - 2
    comment_rows = pd.to_numeric(comments["baris_sumber"], errors="coerce").astype("Int64") - 2
    for positions, raw_table in ((post_rows, raw_posts), (comment_rows, raw_comments)):
        if positions.isna().any() or not positions.between(0, len(raw_table) - 1).all():
            raise ValueError("baris_sumber pada workbook tidak cocok dengan file mentah.")
    by_key = dict(zip(posts["id_postingan"], raw_post_url.iloc[post_rows], strict=True))
    expected = comments["id_postingan"].map(by_key).to_numpy()
    observed = raw_comment_post.iloc[comment_rows].to_numpy()
    if not (expected == observed).all():
        raise ValueError("Hubungan postingan–komentar tidak cocok dengan ekspor mentah.")
    return {
        "baris_postingan_mentah": len(raw_posts),
        "baris_komentar_mentah": len(raw_comments),
        "duplikat_id_postingan_mentah": int(raw_posts["id"].duplicated().sum()),
        "duplikat_id_komentar_mentah": int(ids.duplicated().sum()),
        "komentar_tanpa_postingan_mentah": int((~raw_comment_post.isin(raw_post_url)).sum()),
        "relasi_workbook_dan_data_mentah_terverifikasi": True,
    }


def audits_labels(comments, posts, gold_path, out, cutoff=0.70):
    """Simpan kesepakatan antaranotator bila tersedia pasangan label yang sah."""
    rows = []
    for frame, item_key, prefix, classes, pairs in (
        (comments, "id_komentar", "kategori_respons", RESPONSE_CLASSES,
         (("chatgpt", "claude"), ("chatgpt", "manual"), ("claude", "manual"))),
        (posts, "id_postingan", "jenis_konten", CONTENT_CLASSES, (("chatgpt", "claude"),)),
    ):
        annotations = frame[[item_key]].copy()
        lookup = LABEL_ALIASES if item_key == "id_komentar" else {v.casefold(): v for v in classes}
        for name in ("chatgpt", "claude"):
            column = f"{prefix}_{name}"
            annotations[name] = normalize_labels(frame[column], lookup, column) if column in frame else pd.NA
        if item_key == "id_komentar":
            if gold_path:
                gold = pd.read_excel(gold_path, sheet_name="Sampel", keep_default_na=False)
                check_columns(gold, ("id_komentar", "label_manual"), "Sampel")
                gold, _ = deduplicate(gold, item_key, "Sampel")
                if not gold[item_key].isin(frame[item_key]).all():
                    raise ValueError("Sampel emas memiliki ID di luar workbook berlabel.")
                manual = normalize_labels(gold["label_manual"], lookup, "label_manual")
                annotations["manual"] = annotations[item_key].map(dict(zip(gold[item_key], manual)))
            else:
                annotations["manual"] = pd.NA
        decisions = annotations.dropna(subset=["chatgpt", "claude"]).copy()
        write_csv(
            decisions.loc[decisions["chatgpt"].ne(decisions["claude"])],
            out / f"beda_anotator_{item_key}.csv",
        )
        for first, second in pairs:
            overlap = annotations[[first, second]].dropna()
            value = None
            status = "Belum ada pasangan label" if overlap.empty else "Kappa tidak terdefinisi"
            if len(overlap) >= 2 and len(set(overlap[first]) | set(overlap[second])) > 1:
                value = float(cohen_kappa_score(overlap[first], overlap[second], labels=list(classes)))
                status = "Memenuhi ambang" if value >= cutoff else "Di bawah ambang"
            rows.append((item_key, first, second, len(overlap), value, status))
    write_csv(pd.DataFrame(rows, columns=[
        "unit", "anotator_1", "anotator_2", "n_pasangan", "cohen_kappa", "status"
    ]), out / "kesepakatan_anotator.csv")
