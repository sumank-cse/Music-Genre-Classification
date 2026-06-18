# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import librosa

# =========================
# Page configuration
# =========================
st.set_page_config(
    page_title="🎵 Music Genre Classifier",
    page_icon="🎶",
    layout="centered",
    initial_sidebar_state="expanded"
)

# =========================
# Sidebar Navigation
# =========================
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio("Go to", ["Home", "About Project", "Genre Classification"])

# =========================
# Load trained pipeline
# =========================
@st.cache_resource
def load_pipeline(pipeline_path=r"D:\PROJECT\music_genre_ml\full_pipeline.pickle"):
    pipeline = joblib.load(pipeline_path)
    feature_columns = pipeline.named_steps['scaler'].feature_names_in_
    return pipeline, feature_columns

pipeline, feature_columns = load_pipeline()

# =========================
# Mapping: numeric code → genre name
# =========================
lookup_genre_names = {
    0: "blues",
    1: "classical",
    2: "country",
    3: "disco",
    4: "hiphop",
    5: "jazz",
    6: "metal",
    7: "pop",
    8: "reggae",
    9: "rock"
}

# =========================
# Feature extraction
# =========================
def extract_features(file):
    y, sr = librosa.load(file, sr=None, duration=3)
    filename = file.name

    features = {}
    features['length'] = y.shape[0] / sr
    chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr)
    features['chroma_stft_mean'] = np.mean(chroma_stft)
    features['chroma_stft_var'] = np.var(chroma_stft)
    rms = librosa.feature.rms(y=y)
    features['rms_mean'] = np.mean(rms)
    features['rms_var'] = np.var(rms)
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features['spectral_centroid_mean'] = np.mean(spec_centroid)
    features['spectral_centroid_var'] = np.var(spec_centroid)
    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    features['spectral_bandwidth_mean'] = np.mean(spec_bw)
    features['spectral_bandwidth_var'] = np.var(spec_bw)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features['rolloff_mean'] = np.mean(rolloff)
    features['rolloff_var'] = np.var(rolloff)
    zcr = librosa.feature.zero_crossing_rate(y)
    features['zero_crossing_rate_mean'] = np.mean(zcr)
    features['zero_crossing_rate_var'] = np.var(zcr)
    harmony = librosa.effects.harmonic(y)
    features['harmony_mean'] = np.mean(harmony)
    features['harmony_var'] = np.var(harmony)
    perceptr = librosa.effects.percussive(y)
    features['perceptr_mean'] = np.mean(perceptr)
    features['perceptr_var'] = np.var(perceptr)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    features['tempo'] = tempo
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    for i in range(20):
        features[f'mfcc{i+1}_mean'] = np.mean(mfcc[i])
        features[f'mfcc{i+1}_var'] = np.var(mfcc[i])

    features_df = pd.DataFrame([features])
    features_df['filename'] = filename
    return features_df

# =========================
# Prediction
# =========================
def predict_genre(df_input):
    X_input = df_input[feature_columns]
    preds_numeric = pipeline.predict(X_input)
    genre = lookup_genre_names[preds_numeric[0]]
    return genre

# =========================
# Pages
# =========================
if app_mode == "Home":
    st.markdown(''' 
    ## 🎵 Music Genre Classification
    ## 🎧 Drop the Beat, We’ll Name the Genre! 🎵
    ''')
    image_path = "music_genre_home.jpg"  # homepage image
    st.image(image_path, use_column_width=True)
    st.markdown("""
**Our goal is to help in identifying music genres from audio tracks efficiently. Upload an audio file, and our system will analyze it to detect its genre. Discover the power of AI in music analysis!**

### How It Works
1. **Upload Audio:** Go to the **Genre Classification** page and upload an audio file.
2. **Analysis:** Our system will process the audio using advanced algorithms to classify it into one of the predefined genres.
3. **Results:** View the predicted genre along with related information.

### Why Choose Us?
- **Accuracy:** Our system leverages state-of-the-art models for accurate genre prediction.
- **User-Friendly:** Simple and intuitive interface for a smooth user experience.
- **Fast and Efficient:** Get results quickly, enabling faster music categorization and exploration.

### Get Started
Click on the **Genre Classification** page in the sidebar to upload an audio file and explore the magic of our Music Genre Classification System!

### About Us
Learn more about the project, our team, and our mission on the **About Project** page.
""")

elif app_mode == "About Project":
    st.markdown("""
### About Project
Music experts have been trying for a long time to understand sound and what differentiates one song from another. How to visualize sound. What makes a tone different from another.

This data hopefully can give the opportunity to do just that.

### About Dataset
#### Content
1. **genres original** - A collection of 10 genres with 100 audio files each, all having a length of 30 seconds (the famous GTZAN dataset, the MNIST of sounds)
2. **List of Genres** - blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock
3. **images original** - Visual representation for each audio file. Audio converted to Mel Spectrograms for neural network input.
4. **2 CSV files** - Features for each audio file (mean & variance). One file is full 30s, the other is split into 3s segments.
""")

elif app_mode == "Genre Classification":
    uploaded_file = st.file_uploader("Upload a .wav or .mp3 file", type=["wav", "mp3"])

    if uploaded_file:
        st.audio(uploaded_file, format='audio/wav')
        if st.button("Predict Genre"):
            try:
                with st.spinner("Analyzing audio... 🎧"):
                    features_df = extract_features(uploaded_file)
                    genre = predict_genre(features_df)
                st.success(f"🎶 Predicted Genre: **{genre}**")
                st.balloons()  # 🎈 Fun balloon animation
            except Exception as e:
                st.error(f"Error: {e}")
