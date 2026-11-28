"""Pengelompokan teks mirip untuk memisahkan latih dan uji berdasarkan kelompok."""

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data import write_csv

PAIR_COLUMNS = ("id_komentar_1", "id_komentar_2", "cosine_similarity")


def find_similarity_groups(comments, threshold, out, block_size=256):
    valid = comments.loc[comments["teks_bersih"].ne(""), ["id_komentar", "teks_bersih"]]
    ids = valid["id_komentar"].to_numpy(dtype=str)
    parent = list(range(len(valid)))
    sizes = [1] * len(valid)
    pairs = []

    def root(pos):
        while parent[pos] != pos:
            parent[pos] = parent[parent[pos]]
            pos = parent[pos]
        return pos

    def unite(left, right):
        left, right = root(left), root(right)
        if left != right:
            if sizes[left] < sizes[right]:
                left, right = right, left
            parent[right] = left
            sizes[left] += sizes[right]

    if len(valid):
        matrix = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), dtype=np.float64
        ).fit_transform(valid["teks_bersih"])
        for begin in range(0, len(ids), block_size):
            sims = cosine_similarity(
                matrix[begin:begin + block_size], matrix, dense_output=False
            ).tocoo()
            left_positions = begin + sims.row
            # Nilai sedikit di atas 1 dapat muncul akibat pembulatan floating point.
            mask = (left_positions < sims.col) & (sims.data >= threshold - 1e-12)
            for i, j, score in zip(left_positions[mask], sims.col[mask], sims.data[mask]):
                unite(i, j)
                pairs.append((ids[i], ids[j], round(float(np.clip(score, 0, 1)), 8)))

    components = defaultdict(list)
    for i, identifier in enumerate(ids):
        components[root(i)].append(identifier)
    rows = []
    for members in sorted(components.values(), key=min):
        group_id = "G-" + min(members)
        rows.extend((identifier, group_id, len(members)) for identifier in members)
    group_table = pd.DataFrame(rows, columns=["id_komentar", "grup_cosine", "ukuran_grup"])
    write_csv(group_table, out / "grup_komentar.csv")
    write_csv(pd.DataFrame(pairs, columns=PAIR_COLUMNS), out / "pasangan_mirip.csv")
    summary = {
        "ambang_cosine": threshold,
        "komentar_non_kosong": len(ids),
        "pasangan_melewati_ambang": len(pairs),
        "jumlah_grup": len(components),
        "grup_dengan_lebih_dari_satu_komentar": sum(len(x) > 1 for x in components.values()),
        "grup_terbesar": max(map(len, components.values()), default=0),
    }
    return group_table, summary
