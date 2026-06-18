# 🎵 Music Genre Classification Using Machine Learning & Python

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=flat-square&logo=scikit-learn)
![Librosa](https://img.shields.io/badge/Librosa-Audio%20Processing-green?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?style=flat-square&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=flat-square)

> A machine learning–based system that automatically classifies music audio files
> into predefined genres using extracted audio features and a KNN classifier,
> deployed via a real-time Streamlit web application.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Demo](#-demo)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Features Extracted](#-features-extracted)
- [Models Used](#-models-used)
- [Model Accuracy Comparison](#-model-accuracy-comparison)
- [Results](#-results)
- [Installation](#️-installation)
- [Usage](#-usage)
- [Tech Stack](#️-tech-stack)
- [Future Scope](#-future-scope)
- [Author](#-author)
- [Acknowledgements](#-acknowledgements)
- [References](#-references)
- [License](#-license)

---

## 🎯 Overview

With millions of songs being released every day on platforms like **Spotify**,
**Apple Music**, and **YouTube**, manually categorizing music into genres is no
longer feasible. This project addresses that challenge by building an **automated
music genre classification system** using classical machine learning algorithms.

The system:
- Extracts **58 audio features + track length** from raw `.wav`/`.mp3` files using **Librosa**
- Trains and evaluates **4 ML models**: KNN, SVM, Random Forest, and Decision Tree
- Deploys the best-performing model (**KNN — 94.49% accuracy**) via a **Streamlit web app**
- Supports **real-time audio upload and genre prediction**

### 🎼 Supported Genres

| Blues | Classical | Country | Disco | Hip-Hop |
|-------|-----------|---------|-------|---------|
| Jazz  | Metal     | Pop     | Reggae | Rock   |

---

## 🖥️ Demo

> Upload any `.wav` or `.mp3` audio file → Get instant genre prediction!

**Streamlit App Workflow:**

 
**App Pages:**
- 🏠 **Home Page** — Project overview with waveform, spectrogram & chromagram visuals
- 📖 **About Page** — Dataset description and methodology
- 🎧 **Genre Classification Page** — Upload audio, play it back, view prediction

---

## 🗂️ Project Structure

MUSIC_GENRE_ML/ │ ├── dataset/Data/ │ ├── .ipynb_checkpoints/ │ ├── genres_original/ # GTZAN raw .wav audio files │ │ └── blues.00000.wav # Sample audio files per genre │ ├── images_original/ # Spectrogram/waveform images │ ├── .gitignore │ ├── blues.00000.wav # Sample audio files │ ├── classical.00003.wav │ ├── features_3_sec.csv # Features extracted from 3-sec segments │ ├── features_30_sec.csv # Features extracted from full 30-sec tracks │ ├── knn_best.joblib # Saved best KNN model │ ├── music_genre.ipynb # 🔑 Main Jupyter Notebook │ ├── pop.00001.wav │ ├── rf_model.joblib # Saved Random Forest model │ ├── svm_model.joblib # Saved SVM model │ ├── X_test.npy # Test features array │ ├── X_train.npy # Train features array │ ├── y_test.npy # Test labels array │ └── y_train.npy # Train labels array │ ├── temp/ │ └── classical-piano-9316.mp3 # Temporary audio files for testing │ ├── Test_Music/ # Additional test audio samples │ ├── blues.00000.wav # Root-level sample audio ├── full_pipeline.pickle # 🔑 Complete ML pipeline (scaler+encoder+model) ├── label_encoder.pickle # Fitted LabelEncoder ├── music_genre_app.py # 🔑 Streamlit web application ├── music_genre_home.jpg # Home page banner image ├── requirements.txt # Python dependencies ├── temp_audio_file # Temp upload buffer ├── temp_audio.mp3 # Temp MP3 file └── temp_audio.wav # Temp WAV file

---

## 📂 Dataset

The project uses the **GTZAN Music Genre Dataset** — one of the most widely
adopted benchmarks in Music Information Retrieval (MIR).

| Property        | Details                                                                                                                                     |
|-----------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| Total Tracks    | 1,000 audio files                                                                                                                           |
| Genres          | 10 (100 tracks each)                                                                                                                        |
| Track Duration  | 30 seconds per track                                                                                                                        |
| Audio Format    | `.wav`                                                                                                                                      |
| Sampling Rate   | 22,050 Hz                                                                                                                                   |
| Feature Files   | `features_3_sec.csv` & `features_30_sec.csv`                                                                                               |
| Source          | [GTZAN on Kaggle](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification)                                  |

**Preprocessing Steps Applied:**
- ✅ Resampling all tracks to **22,050 Hz**
- ✅ **Stereo → Mono** conversion
- ✅ First **30 seconds** used per track
- ✅ Amplitude normalization
- ✅ File integrity verification

---

## 🔊 Features Extracted

A total of **58 features + track length** were extracted per audio track
using [Librosa](https://librosa.org) and saved into `features_30_sec.csv`:

| Feature Category          | Features                                                                        |
|---------------------------|---------------------------------------------------------------------------------|
| **Chroma STFT**           | `chroma_stft_mean`, `chroma_stft_var`                                           |
| **RMS Energy**            | `rms_mean`, `rms_var`                                                           |
| **Spectral Centroid**     | `spectral_centroid_mean`, `spectral_centroid_var`                               |
| **Spectral Bandwidth**    | `spectral_bandwidth_mean`, `spectral_bandwidth_var`                             |
| **Spectral Rolloff**      | `rolloff_mean`, `rolloff_var`                                                   |
| **Zero-Crossing Rate**    | `zero_crossing_rate_mean`, `zero_crossing_rate_var`                             |
| **Harmony & Percussive**  | `harmony_mean`, `harmony_var`, `perceptr_mean`, `perceptr_var`                  |
| **Tempo**                 | `tempo`                                                                         |
| **MFCCs (20 coeffs)**     | `mfcc1_mean` … `mfcc20_mean`, `mfcc1_var` … `mfcc20_var`                       |
| **Track Length**          | `length`                                                                        |

---

## 🤖 Models Used

Four classical ML classifiers were trained, tuned, and saved:

| Model              | Saved File           | Train Accuracy | Test Accuracy | Gap      |
|--------------------|----------------------|----------------|---------------|----------|
| **KNN ✅**         | `knn_best.joblib`    | 99.91%         | **94.49%**    | 5.42%    |
| **Random Forest**  | `rf_model.joblib`    | 99.91%         | 88.44%        | 11.47%   |
| **SVM**            | `svm_model.joblib`   | 89.44%         | 84.83%        | 4.61%    |
| **Decision Tree**  | _(in notebook)_      | 98.91%         | 67.42%        | 31.49%   |

> 🔑 The full inference pipeline including scaler, label encoder, and KNN model
> is bundled together in **`full_pipeline.pickle`** for the Streamlit app.

**Best KNN Configuration:**

```python
KNeighborsClassifier(
    n_neighbors=4,
    metric='manhattan',
    weights='distance'
)
Training Pipeline:

80/20 stratified train-test split → saved as X_train.npy, X_test.npy, y_train.npy, y_test.npy
Feature scaling with StandardScaler
Hyperparameter tuning via GridSearchCV
Evaluation: accuracy, precision, recall, F1-score, confusion matrix
📊 Model Accuracy Comparison
Train Accuracy vs Test Accuracy vs Overfitting Gap
Model	Train Accuracy	Test Accuracy	Overfitting Gap	Verdict
KNN ✅	99.91%	94.49%	5.42%	✅ Best overall — low gap
Random Forest	99.91%	88.44%	11.47%	⚠️ Moderate overfitting
SVM	89.44%	84.83%	4.61%	✅ Best gap — lower accuracy
Decision Tree	98.91%	67.42%	31.49%	❌ Severe overfitting
Per-Model Detailed Breakdown
Metric	KNN	Random Forest	SVM	Decision Tree
Train Accuracy	99.91%	99.91%	89.44%	98.91%
Test Accuracy	94.49%	88.44%	84.83%	67.42%
Overfitting Gap	5.42%	11.47%	4.61%	31.49%
Generalizes Well?	✅ Yes	⚠️ Moderate	✅ Yes	❌ No
Used in Deployment?	✅ Yes	❌ No	❌ No	❌ No
📝 Analysis & Insights
KNN achieves the highest test accuracy at 94.49% with only a 5.42% gap from its train accuracy — confirming excellent generalization on unseen data. This combination of high accuracy and low overfitting makes it the clear winner for deployment inside full_pipeline.pickle.

Random Forest scores 88.44% on test data but carries an 11.47% gap, suggesting that despite ensemble averaging across multiple decision trees, some degree of overfitting is still present on the GTZAN dataset at this scale.

SVM records the smallest train-test gap of just 4.61%, demonstrating the strongest regularization behavior of all four models. However, its absolute test accuracy of 84.83% falls short of KNN, making it the second-most reliable model but not the best choice for production deployment.

Decision Tree suffers the most severe overfitting with a 31.49% gap — training at 98.91% but collapsing to just 67.42% on unseen data. This is a classic symptom of unpruned decision trees memorizing training samples rather than learning generalizable patterns, especially on datasets as small as GTZAN's 1,000 tracks.

💡 Key Insight: KNN wins not just because of its highest test accuracy but because it achieves this with one of the smallest overfitting gaps — confirming it as the most reliable and well-generalized model for the full_pipeline.pickle deployment in the Streamlit app.

📈 Results
Genre-Level Performance (KNN — Best Model)
Genre	Performance Note
🎼 Classical	Near-perfect — unique harmonic structure
🎤 Hip-Hop	High accuracy — very distinct rhythm
🎸 Rock vs Metal	Minor confusion — similar instrumentation
🕺 Disco vs Pop	Slight overlap — rhythmic similarity
🎷 Jazz & Blues	Occasional confusion — melodic improvisation overlap
🤠 Country	Sometimes confused with Pop/Blues
Comparison with Previous Works
Study / Approach	Technique	Accuracy
Tzanetakis & Cook (2002)	Gaussian Classifiers	61.0%
Scaringella et al. (2006)	Neural Networks	78.0%
Li et al. (2010)	SVM with MFCC + Spectral Features	82.3%
Proposed System	KNN — 58 features + length	94.49%
⚙️ Installation
1. Clone the Repository
Copygit clone https://github.com/your-username/MUSIC_GENRE_ML.git
cd MUSIC_GENRE_ML
2. Create a Virtual Environment
Copypython -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
3. Install Dependencies
Copypip install -r requirements.txt
requirements.txt
Copylibrosa>=0.10.0
numpy>=1.23.0
pandas>=1.5.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
seaborn>=0.12.0
joblib>=1.2.0
streamlit>=1.22.0
soundfile>=0.12.1
4. Download the GTZAN Dataset
Download from Kaggle and place audio files inside dataset/Data/genres_original/.

🚀 Usage
▶️ Option 1: Run the Streamlit Web App
Copystreamlit run music_genre_app.py
Open http://localhost:8501 in your browser, then:

Go to Genre Classification page via the sidebar
Upload a .wav or .mp3 audio file
Click "Predict Genre"
View your result with 🎈 balloon animation
▶️ Option 2: Run the Jupyter Notebook
Copycd dataset/Data
jupyter notebook music_genre.ipynb
The notebook covers the complete pipeline:

📊 EDA & visualizations (waveform, spectrogram, chromagram, MFCC heatmap)
🔊 Feature extraction → features_30_sec.csv
🤖 Model training (KNN, RF, SVM, DT) with GridSearchCV
📈 Evaluation (accuracy, classification report, confusion matrix)
💾 Saving models → knn_best.joblib, rf_model.joblib, svm_model.joblib
📦 Exporting full pipeline → full_pipeline.pickle
▶️ Option 3: Predict Genre for a Single File
Copyimport pickle
import librosa
import numpy as np

# Load pipeline
with open("full_pipeline.pickle", "rb") as f:
    pipeline = pickle.load(f)

# Load audio
y, sr = librosa.load("your_audio.wav", duration=30)

# Extract features (must match training pipeline feature order)
features = []  # add your feature extraction here

# Predict
genre = pipeline.predict([features])
print(f"Predicted Genre: {genre[0]}")
🛠️ Tech Stack
Category	Tools & Libraries
Language	Python 3.8+
Audio Processing	Librosa
Data Handling	NumPy, Pandas
Machine Learning	Scikit-learn (KNN, SVM, RF, DT)
Visualization	Matplotlib, Seaborn
Model Persistence	Joblib, Pickle
Web App	Streamlit (music_genre_app.py)
IDE	VS Code / Jupyter Notebook / Anaconda
OS Support	Windows / Linux / macOS
🔮 Future Scope
🗄️ Expanded Dataset — Include larger datasets with sub-genres and regional/fusion music
🧠 Deep Learning — CNNs on mel-spectrograms or LSTMs for temporal modeling
📡 Real-Time Streaming — Live audio stream classification
💡 Personalized Recommendations — Mood & preference-based music engine
☁️ Cloud Deployment — AWS / GCP / Azure + companion mobile app
🎭 Emotion Detection — Extend pipeline for mood-based playlist generation
👩‍💻 Author
Sumanpreet Kaur B.Tech CSE (Batch 2023–2027) | Section 5-C Registration No.: GU-2023-3539 GNA University, Phagwara

🏢 Developed during a 45-day Summer Internship (June–August 2025) at TechCadd Jalandhar, under the mentorship of Mr. Ritish.

🙏 Acknowledgements
Mr. Ritish — Internship Mentor, TechCadd Jalandhar
Dr. Hitesh Marwaha — HOD, CSE Dept., GNA University
Dr. Vikrant Sharma — Dean SEDA-E, GNA University
📚 References
G. Tzanetakis and P. Cook, "Musical genre classification of audio signals," IEEE Transactions on Speech and Audio Processing, vol. 10, no. 5, 2002.
N. Scaringella, G. Zoia, and D. Mlynek, "Automatic genre classification of music content: a survey," IEEE Signal Processing Magazine, 2006.
T. Li, M. Ogihara, and Q. Li, "A comparative study on content-based music genre classification," ACM SIGIR, 2003.
F. Pedregosa et al., "Scikit-learn: Machine learning in Python," JMLR, vol. 12, pp. 2825–2830, 2011.
Streamlit Developers — https://streamlit.io
S. Stevens, Librosa: Audio and Music Signal Analysis in Python — https://librosa.org
📄 License
This project is licensed under the MIT License — see the LICENSE file for details.

Made with ❤️ by Sumanpreet Kaur
GNA University × TechCadd Jalandhar — Summer Internship 2025
```
