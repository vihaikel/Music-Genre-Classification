from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.pth"
SAMPLE_RATE = 22_050
DURATION_SECONDS = 30
NUM_SAMPLES = SAMPLE_RATE * DURATION_SECONDS
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
TOP_DB = 80
# Values printed by the training notebook from the training split.
MEL_MEAN = 4.90
MEL_STD = 15.64


class MusicCNN(nn.Module):
    """CNN architecture used to train models/best_model.pth."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


@st.cache_resource
def load_model() -> tuple[MusicCNN, list[str], torch.device]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint model tidak ditemukan: {MODEL_PATH}. "
            "Pastikan models/best_model.pth ikut di-deploy."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    class_to_idx = checkpoint["class_to_idx"]
    genres = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]

    model = MusicCNN(num_classes=len(genres)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, genres, device


def prepare_audio(audio_bytes: bytes, filename: str) -> torch.Tensor:
    """Decode audio and reproduce the notebook's mono, resample, mel, and norm steps."""
    suffix = Path(filename).suffix.lower() or ".audio"
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as audio_file:
            audio_file.write(audio_bytes)
            temp_path = audio_file.name

        waveform, source_rate = torchaudio.load(temp_path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    if waveform.numel() == 0:
        raise ValueError("File audio kosong atau tidak berisi sampel suara.")

    # The training pipeline converts every recording to mono.
    waveform = waveform.mean(dim=0, keepdim=True)
    if source_rate != SAMPLE_RATE:
        waveform = T.Resample(source_rate, SAMPLE_RATE)(waveform)

    # The model was trained on 30-second clips: pad short audio, trim long audio.
    if waveform.shape[1] < NUM_SAMPLES:
        waveform = nn.functional.pad(waveform, (0, NUM_SAMPLES - waveform.shape[1]))
    else:
        waveform = waveform[:, :NUM_SAMPLES]

    mel = T.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        f_min=0,
        f_max=SAMPLE_RATE // 2,
        power=2.0,
    )(waveform)
    mel_db = T.AmplitudeToDB(stype="power", top_db=TOP_DB)(mel)
    return (mel_db.float() - MEL_MEAN) / MEL_STD


st.set_page_config(
    page_title="Klasifikasi Genre Musik",
    page_icon="🎧",
    layout="centered",
)

st.title("🎧 Klasifikasi Genre Musik")
st.write(
    "Unggah potongan audio untuk melihat prediksi genre musik dan distribusi "
    "skor dari model."
)

with st.sidebar:
    st.header("Tentang model")
    st.write("Model CNN dilatih untuk mengenali 10 genre musik.")
    st.caption("Input diproses sebagai audio mono 22,05 kHz selama 30 detik.")
    st.caption("Audio lebih panjang memakai 30 detik pertama; audio pendek diberi padding.")

uploaded_audio = st.file_uploader(
    "Pilih file audio",
    type=["wav", "mp3", "flac", "ogg", "m4a"],
    help="Format yang dapat dicoba: WAV, MP3, FLAC, OGG, atau M4A.",
)

if uploaded_audio is not None:
    audio_bytes = uploaded_audio.getvalue()
    audio_key = hashlib.sha256(audio_bytes).hexdigest()
    st.audio(audio_bytes)

    if st.button("Analisis musik", type="primary", use_container_width=True):
        try:
            with st.spinner("Menyiapkan audio dan menjalankan model..."):
                model, genres, device = load_model()
                mel = prepare_audio(audio_bytes, uploaded_audio.name).unsqueeze(0).to(device)
                with torch.inference_mode():
                    probabilities = torch.softmax(model(mel), dim=1)[0].cpu().tolist()

                st.session_state["genre_analysis"] = {
                    "audio_key": audio_key,
                    "genres": genres,
                    "probabilities": probabilities,
                }
        except Exception as error:
            st.session_state.pop("genre_analysis", None)
            st.error(f"Audio belum bisa dianalisis. Detail: {error}")

    analysis = st.session_state.get("genre_analysis")
    if analysis and analysis["audio_key"] == audio_key:
        scores = pd.DataFrame(
            {
                "Genre": [genre.title() for genre in analysis["genres"]],
                "Persentase": [score * 100 for score in analysis["probabilities"]],
            }
        ).sort_values("Persentase", ascending=False, ignore_index=True)

        best = scores.iloc[0]
        st.subheader("Hasil analisis")
        st.metric("Genre dengan skor tertinggi", best["Genre"], f"{best['Persentase']:.2f}%")
        st.caption(
            "Persentase menunjukkan probabilitas prediksi model setelah softmax; "
            "ini merupakan skor keyakinan model, bukan ukuran objektif kemiripan audio."
        )

        st.markdown("#### Skor untuk setiap genre")
        st.bar_chart(scores.set_index("Genre"), horizontal=True)
        st.dataframe(
            scores,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Persentase": st.column_config.NumberColumn(
                    "Persentase",
                    format="%.2f%%",
                )
            },
        )
else:
    st.info("Unggah file audio terlebih dahulu untuk memulai analisis.")
