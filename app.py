import streamlit as st
import librosa
import numpy as np
import soundfile as sf

st.set_page_config(
    page_title="Emotion Recognition from Speech",
    page_icon="🎤"
)

st.title("🎤 Emotion Recognition from Speech")

st.write(
    "Upload a speech audio file (.wav) and the application will predict a simple emotion based on the audio energy."
)

uploaded_file = st.file_uploader(
    "Upload a WAV file",
    type=["wav"]
)

if uploaded_file is not None:

    audio, sr = sf.read(uploaded_file)

    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)

    rms = np.mean(librosa.feature.rms(y=audio))

    if rms > 0.15:
        emotion = "😄 Happy"
    elif rms > 0.08:
        emotion = "😐 Neutral"
    else:
        emotion = "😢 Sad"

    st.audio(uploaded_file)

    st.success(f"Predicted Emotion: {emotion}")

    st.metric("Audio Energy (RMS)", f"{rms:.4f}")

    st.info("This is a simple demonstration project using audio energy for emotion estimation.")