"""Prediksi satu atau beberapa komentar menggunakan model lokal hasil main.py."""

import argparse
from pathlib import Path

from joblib import load

from mojokerto.preprocess import Normalizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="model_terbaik.joblib dari hasil proyek.")
    parser.add_argument("--teks", nargs="+", required=True, help="Satu atau beberapa komentar di dalam tanda kutip.")
    args = parser.parse_args()
    bundle = load(args.model)
    normalizer = Normalizer(bundle["kamus_slang"], correction=bundle["koreksi_typo"])
    cleaned = [normalizer.normalize(text) for text in args.teks]
    valid = [text for text in cleaned if text]
    predictions = iter(bundle["model"].predict(valid) if valid else ())
    for i, text in enumerate(cleaned, 1):
        print(f"{i}\t{next(predictions) if text else 'Teks kosong'}")


if __name__ == "__main__":
    main()
