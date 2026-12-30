# Klasifikasi Genre Musik

Project ini membangun model deep learning untuk mengklasifikasikan genre musik dari file audio. Model dilatih menggunakan PyTorch dan dapat dicoba melalui aplikasi Streamlit yang menerima unggahan audio.

## Ringkasan Project

Model yang digunakan adalah Convolutional Neural Network (CNN). Model menerima representasi Mel spectrogram dari audio dan memprediksi salah satu dari 10 genre:

- Blues
- Classical
- Country
- Disco
- Hip-hop
- Jazz
- Metal
- Pop
- Reggae
- Rock

Alur preprocessing yang dipakai saat training dan inference:

1. Audio diubah menjadi mono dan di-resample ke 22.050 Hz.
2. Audio dipotong menjadi 30 detik. Audio yang lebih pendek diberi padding.
3. Audio diubah menjadi Mel spectrogram dengan 128 Mel bins, lalu dikonversi ke skala dB.
4. Nilai spectrogram dinormalisasi menggunakan statistik dari data training.
5. CNN menghasilkan skor prediksi untuk setiap genre.

Persentase pada aplikasi adalah probabilitas hasil softmax model. Angka tersebut menunjukkan tingkat keyakinan relatif model untuk tiap kelas, bukan ukuran objektif seberapa mirip lagu dengan suatu genre.

## Struktur Project

```text
.
├── app.py                         # Aplikasi Streamlit untuk inference
├── code.ipynb                     # Notebook preprocessing, training, dan evaluasi
├── dataset/                       # Audio training, dikelompokkan per genre
├── models/
│   └── best_model.pth             # Checkpoint model yang dipakai aplikasi
├── results/                       # Plot dan hasil training/evaluasi
├── pyproject.toml                 # Konfigurasi project dan dependency notebook
├── requirements.txt               # Dependency aplikasi Streamlit
└── README.md
```

Aplikasi hanya membutuhkan `models/best_model.pth`; folder `dataset/` dibutuhkan jika ingin menjalankan training ulang.

## Menjalankan Aplikasi Secara Lokal

### Prasyarat

- Python 3.14 atau versi yang memenuhi `requires-python` pada `pyproject.toml`.
- File checkpoint `models/best_model.pth`.

### Instalasi dan menjalankan

Buka terminal pada folder project, lalu buat dan aktifkan virtual environment.

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS atau Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Pasang dependency aplikasi dan jalankan Streamlit:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Setelah server berjalan, buka alamat lokal yang ditampilkan di terminal (umumnya `http://localhost:8501`). Pilih file audio, dengarkan preview jika diperlukan, lalu tekan **Analisis musik**.

Aplikasi menerima file WAV, MP3, FLAC, OGG, dan M4A. Model menganalisis 30 detik pertama untuk audio yang lebih panjang.

## Menjalankan Notebook dan Training Ulang

Notebook `code.ipynb` berisi proses pemuatan dataset, preprocessing, training, dan evaluasi. Dependency untuk notebook tercantum di `pyproject.toml` dan `uv.lock`. Dengan [uv](https://docs.astral.sh/uv/), siapkan environment project dari folder utama:

```bash
uv sync
uv run --with jupyterlab jupyter lab
```

Buka `code.ipynb` dan jalankan cell secara berurutan. Dataset training diharapkan memiliki struktur berikut, dengan file audio WAV di dalam setiap folder genre:

```text
dataset/
├── blues/
├── classical/
├── country/
├── disco/
├── hiphop/
├── jazz/
├── metal/
├── pop/
├── reggae/
└── rock/
```

Di notebook, model terbaik disimpan ke `models/best_model.pth`. Aplikasi Streamlit membaca checkpoint tersebut dari lokasi itu.

## Catatan Deployment

Untuk menjalankan aplikasi pada layanan deployment, sertakan `app.py`, `requirements.txt`, dan `models/best_model.pth` dalam repository deployment. Gunakan `app.py` sebagai entry point aplikasi.
