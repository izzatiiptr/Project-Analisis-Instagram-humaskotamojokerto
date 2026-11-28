"""Jalankan analisis Instagram Pemkot Mojokerto dari workbook hasil pelabelan."""

import argparse
import json
from pathlib import Path
import tempfile
from datetime import date, timedelta

import pandas as pd

from mojokerto.data import audit_raw, audits_labels, load_workbook
from mojokerto.duplicates import find_similarity_groups
from mojokerto.preprocess import DEFAULT_SLANG, Normalizer, load_slang, prepare_text

TITLE = "Analisis Respons Publik terhadap Komunikasi Pemerintah Kota Mojokerto di Instagram Menggunakan Support Vector Machine"


def parse_args():
    parser = argparse.ArgumentParser(description=TITLE)
    parser.add_argument("--workbook", type=Path, required=True, help="Workbook dengan lembar Postingan dan Komentar.")
    parser.add_argument("--output", type=Path, default=Path("hasil"), help="Direktori keluaran baru.")
    parser.add_argument("--label", choices=("chatgpt", "final", "claude"), default="chatgpt",
                        help="Sumber label untuk analisis dan model. Bawaan: chatgpt.")
    parser.add_argument("--mulai", type=date.fromisoformat, default=date(2026, 1, 1), help="Tanggal awal WIB.")
    parser.add_argument("--sampai", type=date.fromisoformat, default=date(2026, 8, 31),
                        help="Tanggal akhir inklusif WIB.")
    parser.add_argument("--pengikut", type=int, dest="followers",
                        help="Jumlah pengikut saat pengambilan data untuk engagement rate.")
    parser.add_argument("--postingan-raw", type=Path, help="Opsional untuk audit: postingan.xlsx.")
    parser.add_argument("--komentar-raw", type=Path, help="Opsional untuk audit: komentar_gabungan.xlsx.")
    parser.add_argument("--sampel-emas", type=Path, help="Opsional: workbook sampel dengan label_manual.")
    parser.add_argument("--kamus", type=Path, default=DEFAULT_SLANG, help="CSV varian,baku untuk slang Indonesia/Jawa.")
    parser.add_argument("--koreksi-typo", action="store_true",
                        help="Izinkan koreksi konservatif jarak Levenshtein satu edit.")
    parser.add_argument("--ambang-cosine", type=float, default=0.90)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--grid", choices=("ringkas", "luas"), default="ringkas")
    parser.add_argument("--jobs", type=int, default=1, help="Jumlah proses GridSearchCV. -1 untuk semua inti.")
    parser.add_argument("--top-kata", type=int, default=25)
    parser.add_argument("--min-grup", type=int, default=10,
                        help="Jumlah observasi minimum untuk peringkat di ringkasan.")
    parser.add_argument("--eda-saja", action="store_true", help="Lewati pelatihan enam skenario SVM.")
    args = parser.parse_args()
    if args.mulai > args.sampai:
        parser.error("--mulai harus sama dengan atau sebelum --sampai.")
    if args.followers is not None and args.followers <= 0:
        parser.error("--pengikut harus lebih dari nol.")
    if bool(args.postingan_raw) != bool(args.komentar_raw):
        parser.error("Untuk audit sumber, isi --postingan-raw dan --komentar-raw bersama.")
    if not 0 < args.ambang_cosine <= 1:
        parser.error("--ambang-cosine harus lebih dari nol dan maksimal satu.")
    if args.folds < 2 or args.jobs == 0 or args.top_kata < 1 or args.min_grup < 1:
        parser.error("Gunakan folds ≥ 2, jobs ≠ 0, top-kata ≥ 1, dan min-grup ≥ 1.")
    if not 0 <= args.seed <= 2**32 - 525:
        parser.error("--seed di luar rentang yang didukung.")
    args.start = pd.Timestamp(args.mulai)
    args.end = pd.Timestamp(args.sampai + timedelta(days=1))
    return args


def run(config, out):
    from mojokerto.analysis import compile_analysis, write_findings

    for sub in ("audit", "analisis", "kesamaan"):
        (out / sub).mkdir()
    posts, comments, audit, all_posts, all_comments = load_workbook(
        config.workbook, config.label, config.start, config.end
    )
    print(f"Data periode: {len(posts)} postingan, {len(comments)} komentar.", flush=True)
    if config.postingan_raw:
        audit["ekspor_mentah"] = audit_raw(config.postingan_raw, config.komentar_raw, all_posts, all_comments)
    audits_labels(all_comments, all_posts, config.sampel_emas, out / "audit")
    normalizer = Normalizer(load_slang(config.kamus), correction=config.koreksi_typo)
    comments, posts = prepare_text(comments, posts, normalizer)
    groups, similar = find_similarity_groups(comments, config.ambang_cosine, out / "kesamaan")
    comments, stats, engagement, content, keywords = compile_analysis(
        posts, comments, groups, config, out / "analisis"
    )
    summary = {
        "konfigurasi": {
            "mulai_wib": config.mulai.isoformat(), "sampai_wib_inklusif": config.sampai.isoformat(),
            "sumber_label": config.label, "pengikut": config.followers,
            "seed": config.seed, "grid": config.grid, "koreksi_typo": config.koreksi_typo,
        },
        "data": audit, "kesamaan": similar, "analisis": stats,
    }
    if not config.eda_saja:
        from mojokerto.model import run_models

        model_dir = out / "model"
        model_dir.mkdir()
        summary["model"] = run_models(comments, config, model_dir, normalizer)
    write_findings(out, config, summary, engagement, content, keywords)
    (out / "ringkasan_run.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main():
    config = parse_args()
    target = config.output.absolute()
    if target.exists():
        raise SystemExit(f"Direktori keluaran sudah ada: {target}. Pilih --output baru.")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".proses_svm_") as temporary:
            stage = Path(temporary) / "hasil"
            stage.mkdir()
            run(config, stage)
            if target.exists():
                raise ValueError(f"Direktori keluaran dibuat proses lain: {target}. Pilih --output baru.")
            stage.rename(target)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error
    print(f"Hasil tersimpan di {target}")


if __name__ == "__main__":
    main()
