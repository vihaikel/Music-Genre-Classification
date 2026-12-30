# Music Genre Classification

Aplikasi Streamlit untuk menjalankan model klasifikasi genre musik yang dilatih di project ini.

## Menjalankan secara lokal

Pastikan file checkpoint `models/best_model.pth` tersedia, lalu pasang dependency di environment project dan jalankan:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi menerima audio WAV, MP3, FLAC, OGG, dan M4A. Model memproses audio mono pada 22,05 kHz selama 30 detik. Audio yang lebih pendek diberi padding, sedangkan audio yang lebih panjang dipotong ke 30 detik pertama.

Hasil menampilkan genre dengan skor tertinggi dan persentase probabilitas model untuk semua genre: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, dan rock. Persentase adalah keluaran softmax model, sehingga dibaca sebagai skor keyakinan prediksi, bukan ukuran objektif kemiripan.

## Deploy

Commit `app.py`, `requirements.txt`, dan `models/best_model.pth` ke repository yang dipakai deployment Streamlit. Pilih `app.py` sebagai entry point aplikasi.
