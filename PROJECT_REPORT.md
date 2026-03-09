# PROJECT REPORT

---

## Speech Emotion Recognition System

### A Web-Based Application for Detecting Human Emotions from Speech Using Machine Learning

---

## 1. Title

**Speech Emotion Recognition Using Machine Learning with an Interactive Glassmorphic Web Interface**

---

## 2. Abstract

Human speech carries rich emotional information beyond the literal meaning of words. This project presents a **Speech Emotion Recognition (SER) system** that automatically identifies human emotions from audio recordings using machine learning. The system extracts acoustic features — including **MFCC (Mel-Frequency Cepstral Coefficients)**, **Chroma**, and **Mel Spectrogram** — from speech signals and feeds them into a **Support Vector Machine (SVM)** classifier trained on multiple emotion-labeled speech datasets. The trained model classifies speech into five emotion categories: **Happy, Sad, Angry, Neutral, and Fear**.

A modern, animated **glassmorphism-styled web interface** built with **Flask** (Python) allows users to upload audio files via drag-and-drop, receive real-time emotion predictions with probability scores, and view rich visual outputs including audio waveforms, mel spectrograms, and interactive probability charts. The web application features dynamic background wave animations that shift color based on the detected emotion, providing an immersive and intuitive user experience.

The system achieves reliable accuracy across multiple benchmark speech datasets and demonstrates the practical viability of machine learning for real-time emotion detection from voice.

---

## 3. Project Description

The Speech Emotion Recognition system is designed to analyze human speech audio and predict the speaker's emotional state. It combines signal processing, feature engineering, and machine learning to classify emotions automatically.

### Problem Statement

Understanding human emotions from speech is crucial in applications such as customer service automation, mental health monitoring, human-computer interaction, and security systems. Manual emotion identification is subjective, time-consuming, and inconsistent. An automated system can provide objective, fast, and scalable emotion analysis.

### Objective

- To build a machine learning model that accurately classifies emotions from speech audio.
- To extract meaningful acoustic features from raw audio signals.
- To provide a user-friendly web interface for real-time emotion prediction.
- To visualize audio characteristics and prediction confidence through interactive charts and plots.

### Workflow

```
Audio Upload → Feature Extraction (MFCC, Chroma, Mel) → SVM Classification → Emotion Prediction
                                                                             ↓
                                                          Waveform + Spectrogram + Probability Chart
```

1. **User uploads an audio file** via the web interface (supports WAV, MP3, OGG, FLAC, M4A).
2. **Audio features are extracted** using the `librosa` library — specifically MFCC, Chroma, and Mel Spectrogram features.
3. **The SVM model predicts** the emotion and outputs probability scores for each emotion class.
4. **Visual outputs** (waveform plot, mel spectrogram, probability bar chart) are generated and displayed.
5. **The background dynamically changes** color and wave animation based on the detected emotion.

---

## 4. Technologies Used

| Category              | Technology / Library         | Purpose                                          |
|-----------------------|------------------------------|--------------------------------------------------|
| Programming Language  | **Python 3.6+**              | Core backend and ML logic                        |
| Web Framework         | **Flask**                    | REST API and web server                          |
| ML Library            | **scikit-learn (sklearn)**   | SVM classifier, model training, grid search      |
| Deep Learning         | **TensorFlow / Keras**       | Optional deep learning models (LSTM, GRU)        |
| Audio Processing      | **librosa**                  | Audio loading, feature extraction (MFCC, Mel, Chroma) |
| Audio I/O             | **soundfile, pyaudio**       | Reading and writing audio files                  |
| Data Handling         | **NumPy, Pandas**            | Numerical operations and dataset management      |
| Visualization         | **Matplotlib**               | Waveform and spectrogram plot generation          |
| Frontend Charting     | **Chart.js 4.4.7**           | Interactive emotion probability bar charts       |
| Frontend              | **HTML5, CSS3, JavaScript**  | Glassmorphism UI with animations                 |
| Audio Conversion      | **FFmpeg** (optional)         | Audio format and sample rate conversion          |

---

## 5. About the System

### 5.1 Datasets Used

The model is trained on a combination of four speech emotion datasets:

| Dataset     | Description                                                                                  |
|-------------|----------------------------------------------------------------------------------------------|
| **RAVDESS** | Ryerson Audio-Visual Database of Emotional Speech and Song — 24 actors (12M, 12F), neutral North American accent |
| **TESS**    | Toronto Emotional Speech Set — 200 target words by 2 actresses (ages 26 and 64)              |
| **EMO-DB**  | Berlin Database of Emotional Speech — recorded in anechoic chamber, German language           |
| **Custom**  | User-added recordings in `data/train-custom` and `data/test-custom`                          |

### 5.2 Feature Extraction

Three primary acoustic features are extracted from each audio sample:

- **MFCC (Mel-Frequency Cepstral Coefficients):** Captures the short-term power spectrum of sound, closely representing human auditory perception. 40 coefficients are extracted and averaged.
- **Chroma:** Represents the 12 pitch classes (C, C#, D, ... B), useful for capturing tonal content.
- **Mel Spectrogram:** A time-frequency representation that applies the Mel scale to the spectrogram, reflecting how humans perceive frequency.

### 5.3 Machine Learning Model

- **Algorithm:** Support Vector Machine (SVM) with Radial Basis Function (RBF) kernel
- **Configuration:** `SVC(kernel="rbf", probability=True)` — probability estimation enabled for confidence scores
- **Training:** Model trains on 4,000+ labeled audio samples at startup
- **Classification:** 5 emotion classes — Sad, Neutral, Happy, Angry, Fear
- **Dataset Balancing:** Applied to handle class imbalance across datasets

### 5.4 Web Interface

The frontend is a single-page glassmorphism-design dashboard featuring:

- **Left Panel:** Audio upload (drag-and-drop + file browser), detect button, emotion result badge with glow animation, probability bars
- **Right Panel:** Three stacked visual cards — Audio Waveform, Mel Spectrogram, Emotion Probability Chart
- **Background:** Animated wave canvas that smoothly transitions color based on detected emotion, floating particle effects
- **Animations:** Slide-in panels, pop-in badges, glow pulse, bar-grow effects, card reveal transitions, shimmer topbar

### 5.5 System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Web Browser (Client)                      │
│  ┌──────────┐  ┌──────────────┐  ┌───────────────────────┐  │
│  │ Upload   │  │ Emotion      │  │ Visuals               │  │
│  │ Drop Zone│  │ Badge + Bars │  │ Waveform / Mel / Chart│  │
│  └────┬─────┘  └──────▲───────┘  └──────────▲────────────┘  │
│       │               │                     │                │
│       │         POST /predict          JSON Response         │
│       └───────────────┼─────────────────────┘                │
└───────────────────────┼──────────────────────────────────────┘
                        │
┌───────────────────────▼──────────────────────────────────────┐
│                   Flask Server (Backend)                      │
│  ┌────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │ Save Audio │→ │ Extract      │→ │ SVM Predict          │  │
│  │ File       │  │ Features     │  │ + Probabilities      │  │
│  └────────────┘  │ (librosa)    │  │ (scikit-learn)       │  │
│                  └──────────────┘  └──────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────┐ │
│  │ Generate Waveform + Mel Spectrogram (matplotlib → PNG)  │ │
│  └──────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

---

## 6. Features

### Core Features

| # | Feature                          | Description                                                        |
|---|----------------------------------|--------------------------------------------------------------------|
| 1 | **Emotion Detection**            | Classifies speech into 5 emotions: Happy, Sad, Angry, Neutral, Fear |
| 2 | **Probability Scores**           | Displays confidence percentage for each emotion class              |
| 3 | **Audio Waveform Visualization** | Plots the time-domain waveform of the uploaded audio               |
| 4 | **Mel Spectrogram Display**      | Shows the frequency-over-time Mel spectrogram                      |
| 5 | **Interactive Probability Chart**| Horizontal bar chart (Chart.js) with color-coded emotion bars      |
| 6 | **Drag & Drop Upload**           | Intuitive file upload via drag-and-drop or file browser            |
| 7 | **Multi-Format Audio Support**   | Accepts WAV, MP3, OGG, FLAC, M4A audio formats                    |
| 8 | **Dynamic Theme Waves**          | Background wave canvas smoothly shifts color per detected emotion  |
| 9 | **Glassmorphism UI**             | Frosted-glass design with blur, transparency, and light reflections|
| 10| **Animated Transitions**         | Slide-in panels, pop-in badges, bar-grow effects, card reveals     |

### Additional Capabilities

- **Grid Search Optimization:** Pre-computed hyperparameter tuning for multiple classifiers (stored in `grid/` folder)
- **Deep Learning Support:** Optional LSTM/GRU models via TensorFlow for advanced classification
- **Custom Dataset Support:** Users can add their own audio recordings for training
- **Dataset Balancing:** Automatic class balancing to handle uneven emotion distribution
- **Model Flexibility:** Supports any scikit-learn classifier (SVM, MLP, Random Forest, etc.)

---

## 7. How to Run

### Prerequisites

- Python 3.6 or higher
- pip (Python package manager)
- FFmpeg (optional, for audio format conversion)

### Installation & Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the web application
python app.py

# 3. Open browser at
# http://127.0.0.1:5000
```

The model will train automatically on startup (takes a few minutes), then the web interface will be accessible.

---

## 8. Limitations

| # | Limitation                                | Description                                                                      |
|---|-------------------------------------------|----------------------------------------------------------------------------------|
| 1 | **Language Dependency**                   | Trained primarily on English (RAVDESS, TESS) and German (EMO-DB) datasets; accuracy may vary for other languages |
| 2 | **Controlled Recording Conditions**       | Training data is mostly recorded in studio/lab conditions; real-world noisy audio may reduce accuracy |
| 3 | **Actor-Performed Emotions**              | Datasets use acted emotions rather than spontaneous natural speech, which may differ from genuine emotion expression |
| 4 | **Limited Emotion Classes**               | Currently classifies 5 emotions; more nuanced emotional states (e.g., sarcasm, excitement, anxiety) are not covered |
| 5 | **No Real-Time Streaming**                | Requires complete audio file upload; does not support live microphone streaming   |
| 6 | **Single Speaker Assumption**             | Designed for single-speaker audio; multi-speaker or overlapping speech is not handled |
| 7 | **No Speaker Identification**             | Cannot identify who is speaking — only what emotion is expressed                  |
| 8 | **Startup Training Time**                 | Model trains on every application start; no persistent model caching              |
| 9 | **Cross-Cultural Variance**               | Emotional expression varies across cultures; the model may have cultural bias     |
| 10| **Short Audio Clips**                     | Optimized for short utterances (1–10s); very long audio files may not be well handled |

---

## 9. Future Enhancements

| # | Enhancement                             | Description                                                          |
|---|-----------------------------------------|----------------------------------------------------------------------|
| 1 | **Real-Time Microphone Input**          | Enable live speech recording and real-time emotion detection         |
| 2 | **Model Persistence**                   | Save trained model to disk to avoid retraining on every startup      |
| 3 | **More Emotion Classes**                | Add disgust, surprise, calm, boredom, and other nuanced emotions     |
| 4 | **Deep Learning Models**                | Deploy LSTM/GRU models for higher accuracy on complex patterns       |
| 5 | **Multi-Language Support**              | Train on datasets from multiple languages for broader applicability  |
| 6 | **Noise Reduction**                     | Add audio preprocessing to handle noisy real-world recordings        |
| 7 | **Mobile-Responsive UI**                | Adapt the dashboard layout for tablets and mobile devices             |
| 8 | **Emotion History & Analytics**         | Track emotion predictions over time and show trends                  |
| 9 | **Speaker Diarization**                 | Identify and separate different speakers in multi-speaker audio      |
| 10| **API Integration**                     | Expose a REST API for integration with chatbots, call centers, etc.  |

---

## 10. Conclusion

This project successfully demonstrates the application of machine learning for automatic speech emotion recognition. By combining robust feature extraction techniques (MFCC, Chroma, Mel Spectrogram) with an SVM classifier trained on multiple benchmark datasets, the system achieves reliable emotion classification from speech audio. The interactive glassmorphism web interface provides an intuitive and visually appealing user experience, complete with real-time visual feedback through waveform plots, spectrograms, probability charts, and emotion-driven dynamic themes. The project serves as a practical foundation for more advanced emotion-aware applications in healthcare, customer service, education, and human-computer interaction.

---

## 11. References

1. Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). *PLOS ONE*, 13(5).
2. Dupuis, K., & Pichora-Fuller, M. K. (2010). Toronto Emotional Speech Set (TESS). University of Toronto.
3. Burkhardt, F., Paeschke, A., Rolfes, M., Sendlmeier, W., & Weiss, B. (2005). A Database of German Emotional Speech. *Interspeech 2005*.
4. McFee, B., et al. (2015). librosa: Audio and Music Signal Analysis in Python. *Proceedings of the 14th Python in Science Conference*.
5. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
6. Davis, S. B., & Mermelstein, P. (1980). Comparison of Parametric Representations for Monosyllabic Word Recognition. *IEEE Transactions on ASSP*.

---

**Project Type:** College Academic Project  
**Domain:** Machine Learning / Audio Signal Processing / Web Development  
**Language:** Python  
**Interface:** Web Application (Flask + HTML/CSS/JS)

---
