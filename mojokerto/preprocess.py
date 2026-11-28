"""Normalisasi komentar Indonesia dan Jawa dari statistik tetap dan kamus lokal."""

from functools import lru_cache
from pathlib import Path
import csv
import re
import unicodedata

import emoji
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from Sastrawi.Stemmer.Stemmer import Stemmer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}")
MENTION = re.compile(r"@\s*[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)*")
LINK = re.compile(
    r"(?:https?://|www\.|(?:wa\.me|t\.me|bit\.ly|linktr\.ee|instagram\.com|facebook\.com)/)"
    r"[^\s<>]+|(?<![\w@])(?:[a-z0-9][a-z0-9-]*\.)+"
    r"(?:com|org|net|id|co|me|io)(?:/[^\s<>]*)?(?![\w-])", re.IGNORECASE
)
MASK = re.compile(r"\[(?:TAUTAN|EMAIL|TELEPON|NAMA|ALAMAT)\]", re.IGNORECASE)
TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)
HASHTAG = re.compile(r"(?<!\w)#\w+")
REPEAT = re.compile(r"(.)\1{2,}")
STOPWORDS = frozenset("""
yang dan di ke dari untuk dengan pada itu ini tersebut oleh sebagai agar supaya atau
adalah ialah karena tetapi namun juga lalu serta sangat sekali lebih sudah saja lagi
""".split())
PLACEHOLDERS = frozenset(("hanyasebutakun", "tanpafitur"))
KEEP = frozenset("""
tidak belum bukan jangan kapan mana bagaimana mengapa siapa apa berapa boleh
tolong maaf min admin pemkot asn wfh wfa wfo mbg pbb bansos wa dm qr cp ikd umkm
mojokerto moker majapahit perduli
""".split())
EMOJI_WORDS = {
    "👍": "jempol", "👎": "jempol turun", "👏": "tepuk tangan", "🙌": "angkat tangan",
    "🙏": "terima kasih emoji", "❤": "hati", "😍": "kagum", "🥰": "sayang", "🔥": "semangat",
    "😂": "tertawa", "🤣": "tertawa", "😅": "senyum canggung", "😢": "sedih",
    "😭": "menangis", "🤔": "berpikir", "😡": "marah", "🤬": "marah", "💚": "hati",
    "🤍": "hati", "❤️‍🔥": "hati semangat", "🤲": "doa", "💪": "semangat", "😮": "terkejut",
    "♥": "hati", "😉": "kedip", "🚴": "sepeda",
}
DEFAULT_SLANG = Path(__file__).resolve().parent.parent / "kamus_slang.csv"


def has_contents(text):
    return any(not c.isspace() and unicodedata.category(c) != "Cf" for c in text)


def strip_identifiers(text):
    text = LINK.sub(" ", EMAIL.sub(" ", text))
    return MENTION.sub(" ", MASK.sub(" ", text))


def emoji_label(symbol, _data):
    base = re.sub(r"[\ufe0e\ufe0f\U0001f3fb-\U0001f3ff]", "", symbol)
    if symbol in EMOJI_WORDS or base in EMOJI_WORDS:
        return " " + EMOJI_WORDS.get(symbol, EMOJI_WORDS.get(base)) + " "
    # Nama emoji yang belum dipetakan mengikuti nama standar pustaka emoji.
    return " " + emoji.demojize(symbol, delimiters=(" ", " ")).replace("_", " ") + " "


def load_slang(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"varian", "baku"}.issubset(rows.fieldnames or []):
            raise ValueError("Kamus slang harus berisi kolom varian dan baku.")
        result = {}
        for row in rows:
            variant = row["varian"].strip().casefold()
            standard = row["baku"].strip().casefold()
            if TOKEN.fullmatch(variant) is None or not standard or " ".join(TOKEN.findall(standard)) != standard:
                raise ValueError(f"Entri kamus slang tidak valid: {variant!r}.")
            if variant in result and standard != result[variant]:
                raise ValueError(f"Varian slang punya dua target berbeda: {variant!r}.")
            result[variant] = standard
    return result


class StemDictionary:
    """Gunakan daftar kata dasar Sastrawi dengan pencarian berbasis set."""

    def __init__(self):
        self.words = frozenset(word for word in StemmerFactory().get_words() if word.strip())

    def contains(self, word):
        return word in self.words


class Normalizer:
    def __init__(self, slang, correction=False):
        self.slang = dict(slang)
        self.correction = correction
        candidates = set(word for phrase in slang.values() for word in phrase.split())
        self.spell_vocab = sorted(word for word in candidates if len(word) >= 5)
        self._stemmer = Stemmer(StemDictionary())

    @lru_cache(maxsize=100_000)
    def token(self, word):
        if word in self.slang:
            return self.slang[word]
        if word in KEEP or word in self.spell_vocab:
            return word
        reduced = REPEAT.sub(r"\1", word)
        if reduced in self.slang:
            return self.slang[reduced]
        if reduced in KEEP or reduced in self.spell_vocab:
            return reduced
        if self.correction and len(reduced) >= 5:
            matches = process.extract(
                reduced, self.spell_vocab, scorer=Levenshtein.distance,
                score_cutoff=1, limit=2
            )
            if len(matches) == 1:
                return matches[0][0]
        return reduced

    @lru_cache(maxsize=100_000)
    def stem(self, word):
        if word in KEEP or word in PLACEHOLDERS or len(word) <= 3:
            return word
        return self._stemmer.stem(word)

    def normalize(self, text):
        if not has_contents(text):
            return ""
        text = unicodedata.normalize("NFKC", text).casefold()
        text = "".join(c for c in text if unicodedata.category(c) != "Cf" or c == "\u200d")
        mention_only = bool(
            MENTION.search(text) and not EMAIL.search(text) and not LINK.search(text)
            and not re.search(r"\w", MENTION.sub("", text)) and not emoji.emoji_count(text)
        )
        if mention_only:
            return "hanyasebutakun"
        demojized = emoji.replace_emoji(strip_identifiers(text), replace=emoji_label)
        tokens = (part for raw in TOKEN.findall(demojized) for part in self.token(raw).split())
        result = [self.stem(word) for word in tokens if word not in STOPWORDS]
        return " ".join(word for word in result if word) or "tanpafitur"


def prepare_text(comments, posts, normalizer):
    comments = comments.copy()
    posts = posts.copy()
    source = comments["teks_anonim"].fillna("").astype(str)
    caption = posts["caption_anonim"].fillna("").astype(str)
    comments["teks_kosong"] = ~source.map(has_contents)
    comments["panjang_komentar_kata"] = source.str.split().str.len()
    comments["jumlah_emoji"] = source.map(emoji.emoji_count)
    comments["ada_mention"] = source.map(lambda text: bool(MENTION.search(EMAIL.sub("", text))))
    comments["teks_bersih"] = source.map(normalizer.normalize)
    posts["panjang_caption_kata"] = caption.str.split().str.len()
    posts["jumlah_hashtag"] = caption.map(lambda text: len(HASHTAG.findall(text)))
    comments["polaritas_turunan"] = comments["kategori_respons"].map({
        "Apresiasi": "Positif", "Keluhan atau kritik": "Negatif",
        "Pertanyaan": "Netral", "Saran": "Netral", "Lainnya": "Netral",
    }).astype("string")
    return comments, posts
