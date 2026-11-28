
# Analisis Respons Publik terhadap Komunikasi Pemerintah Kota Mojokerto di Instagram Menggunakan Support Vector Machine

Proyek Python ini membaca workbook hasil pelabelan penelitian, mengukur karakteristik dan engagement postingan, membandingkan enam skenario SVM, lalu merangkum pola respons publik. Periode analisis bawaan adalah **1 Januari–31 Agustus 2026 (WIB)**.

## Instalasi dan data masukan

Ekstrak arsip, lalu buka terminal di direktori `proyek_svm_mojokerto`. Gunakan Python 3.10 atau lebih baru. Proyek diuji dengan Python 3.12.

```bash
python -m pip install -r requirements.txt
```

Salin **Hasil_Pelabelan_IG_Mojokerto.xlsx** ke direktori proyek atau berikan path lengkapnya. Workbook harus memiliki lembar `Postingan` dan `Komentar` dengan ID anonim yang saling terhubung dan kolom label hasil anotasi. Pengumpulan data memakai ekspor scraping yang sudah tersedia. Pengujian menggunakan 282 postingan dan 2.092 komentar.

```bash
python main.py --workbook Hasil_Pelabelan_IG_Mojokerto.xlsx --output hasil_awal
```

Direktori `--output` dibuat oleh program. Pilih nama baru pada setiap pengujian agar hasil dari konfigurasi berbeda tetap dapat ditelusuri.

### Menjalankan analisis penelitian

- `--label chatgpt` adalah bawaan untuk workbook yang sudah tersedia. Skor SVM dalam mode ini mengukur kecocokan dengan anotasi awal ChatGPT.
- Gunakan `--label final` setelah kolom `jenis_konten_final` dan `kategori_respons_final` diisi hasil verifikasi. Pada mode ini, baris tanpa label final dicatat sebagai belum berlabel.
- Tambahkan `--sampel-emas Sampel_Emas_200_Komentar.xlsx` untuk mencocokkan kolom `label_manual` melalui `id_komentar`. Laporan audit menghitung Cohen’s Kappa ketika pasangan label tersedia dan menerapkan ambang 0,70 sesuai rancangan penelitian.
- Tambahkan `--postingan-raw postingan.xlsx --komentar-raw komentar_gabungan.xlsx` untuk mengaudit ID sumber, duplikat, dan keterkaitan baris dengan workbook. File mentah tetap lokal. Keluaran EDA hanya menyertakan kode akun anonim, tanpa tabel padanan username.
- Masukkan `--pengikut` dengan angka pengikut saat pengambilan data jika diketahui. Rumus engagement rate adalah `100 × (jumlah suka + jumlah komentar Instagram) / jumlah pengikut`. Postingan dengan suka tersembunyi atau jumlah komentar kosong memiliki engagement total dan rate yang kosong. Jumlah komentar Instagram mencakup balasan.
- Tambahkan `--eda-saja` untuk menjalankan audit, preprocessing, pengukuran kesamaan, dan analisis respons sebelum label lengkap. Gunakan `python main.py --help` untuk opsi periode, ambang cosine, seed, dan grid.

Contoh menjalankan hasil yang sudah diverifikasi, disertai audit dan sampel manual:

```bash
python main.py --workbook Hasil_Pelabelan_IG_Mojokerto.xlsx --label final --sampel-emas Sampel_Emas_200_Komentar.xlsx --postingan-raw postingan.xlsx --komentar-raw komentar_gabungan.xlsx --output hasil_final
```

Model terbaik bisa digunakan ulang untuk prediksi dengan kamus dan pengaturan preprocessing dari pelatihan:

```bash
python predict.py --model hasil_awal/model/model_terbaik.joblib --teks "Kapan pendaftaran dibuka?" "Tautannya tidak bisa dibuka"
```

## Metode dan pemetaan RPS

| Tahap | Implementasi | Analitik Media Sosial | Pengenalan Pola |
| --- | --- | --- | --- |
| 1 | Pemuatan hasil scraping dan pemeriksaan hubungan sumber | SCPMK2 | SCPMK07 |
| 2 | Audit ID duplikat, ID anonim, penyamaran URL dan mention, EDA | SCPMK3, etika dan privasi | |
| 3 | Label konten dan respons dari workbook, perbandingan anotator dengan Kappa saat label tersedia | | SCPMK07 |
| 4 | Case folding, pembersihan URL, mention dan angka, emoji jadi teks, kamus slang Indonesia–Jawa, penyaringan stopword, stemming Sastrawi | SCPMK3, SCPMK4 | |
| 5 | TF-IDF unigram dan bigram dengan Chi-square, dibandingkan dengan rata-rata vektor Word2Vec | | SCPMK02 |
| 6 | Cosine similarity pada TF-IDF karakter dan pengelompokan komentar yang hampir sama | | SCPMK03 |
| 7 | SVM multikelas dengan kernel linear, polinomial, dan RBF serta bobot kelas seimbang | SCPMK4 | SCPMK04, SCPMK05 |
| 8 | Holdout sekitar 80:20, stratified group k-fold, confusion matrix, precision, recall, F1, ROC dan AUC | | SCPMK06 |
| 9 | Engagement dan proporsi respons per jenis konten, format dan periode, serta kata kunci keluhan | SCPMK4, evaluasi kampanye digital | |

### Ketentuan preprocessing dan pemodelan

1. Target SVM terdiri dari **Apresiasi**, **Pertanyaan**, **Keluhan atau kritik**, **Saran**, dan **Lainnya**. Promosi dan spam tetap tercatat dalam rekap cakupan dan kesamaan, di luar target lima kelas. Komentar kosong dan baris dengan label kosong tidak masuk SVM. Token `hanyasebutakun` mempertahankan informasi bahwa komentar hanya menandai akun, setelah nama akun dihapus.
2. Kamus lokal `kamus_slang.csv` dapat ditinjau atau diganti melalui `--kamus`. Negasi dan kata tanya dipertahankan. `--koreksi-typo` mengaktifkan pencocokan Levenshtein dengan paling banyak satu edit terhadap kandidat kamus yang unik. Emoji yang belum ada di pemetaan memakai nama standar dari pustaka emoji.
3. Cosine similarity menggunakan TF-IDF n-gram karakter (3–5) dengan ambang bawaan 0,90. Pasangan di atas ambang membentuk komponen terhubung. Matriks kesamaan dipakai untuk menentukan grup dan audit. Pembuatan fitur klasifikasi dimulai lagi dari bagian latih tiap fold, termasuk pembobotan IDF, seleksi Chi-square, pembelajaran Word2Vec, dan penskalaan.
4. Grup komentar mirip tetap berada di partisi yang sama pada holdout dan validasi. Semua skenario memakai partisi dan fold yang sama. Karena ukuran grup bervariasi, proporsi uji aktual dicatat bersama jumlah komentar dan grup. CV bawaan menggunakan lima fold.
5. GridSearchCV memilih parameter dengan **macro F1**. Pilihan akhir di antara enam skenario juga menggunakan macro F1 CV. Akurasi, metrik per kelas, dan ROC/AUC One-vs-Rest pada data uji mengukur evaluasi akhir. AUC memakai skor keputusan SVM. Word2Vec dilatih ulang di tiap fold pada korpus latih dan dirata-ratakan untuk tiap komentar. Seleksi fitur Chi-square diterapkan pada TF-IDF yang bernilai nonnegatif.
6. Untuk analisis jenis konten dan model, respons diambil dari semua komentar yang berkaitan dengan postingan dalam periode unggah. Tren bulan komentar memakai waktu komentar sendiri dan hanya mencakup bulan dalam jendela analisis. Ringkasan mencatat jumlah komentar yang berada di luar jendela tersebut.
7. Proporsi lima kelas menggunakan komentar berlabel pada kelompok yang sama sebagai penyebut. Tabel cakupan menyajikan jumlah kosong, belum berlabel, dan spam agar penyebut dapat diperiksa. Ranking dalam ringkasan hanya mengambil kelompok dengan observasi yang memadai menurut `--min-grup`.

## Hasil setiap eksekusi

| Keluaran | Isi |
| --- | --- |
| `Ringkasan.md` dan `ringkasan_run.json` | Temuan yang dihitung dari data, cakupan periode, konfigurasi, dan model terpilih |
| `audit/` | Kesepakatan Cohen’s Kappa dan daftar perbedaan anotator berdasarkan ID |
| `kesamaan/` | Pasangan dengan cosine similarity di atas ambang serta ID grup |
| `analisis/` | Data EDA, komentar bersih, engagement, cakupan dan komposisi respons, tren bulanan, kata kunci keluhan, serta grafik |
| `model/` | Pembagian latih/uji, distribusi fold, perbandingan enam skenario, metrik per kelas, ROC, confusion matrix, prediksi uji, dan model terbaik |

**Rumusan masalah 1.** Gunakan `postingan_eda.csv` dan `engagement_per_*.csv` untuk melihat jenis, format, waktu unggah, dan keterlibatan. Gunakan `n_engagement_valid` untuk menafsirkan peringkat tiap kelompok.

**Rumusan masalah 2.** Buka `perbandingan_svm.csv`, `metrik_per_kelas.csv`, dan confusion matrix. Bandingkan macro F1 serta recall tiap kelas, termasuk kelas minoritas seperti Saran.

**Rumusan masalah 3.** Buka `komposisi_respons_per_jenis_konten.csv`, `tren_komentar_bulanan.csv`, dan `kata_kunci_keluhan.csv`. Kata kunci diambil dari kata dan frasa yang lebih sering muncul dalam keluhan, menurut kehadiran pada komentar dan skor Chi-square. Cek konteks dan jumlah kasus sebelum memilih topik FAQ atau prioritas penanganan.
