import os
import uuid
import base64
import io
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from emotion_recognition import EmotionRecognizer
from sklearn.svm import SVC
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"wav", "mp3", "ogg", "flac", "m4a"}

# ── Load model once at startup ──────────────────────────────────────
print("[*] Training emotion recognition model, please wait...")
rec = EmotionRecognizer(
    model=SVC(kernel="rbf", probability=True),
    emotions=["sad", "neutral", "happy", "angry", "fear"],
    balance=True,
    verbose=1,
)
rec.train()
print("[✓] Model ready!")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def generate_visuals(filepath):
    """Generate waveform and mel spectrogram as base64 PNG strings."""
    y, sr = librosa.load(filepath, sr=None)

    # ── Waveform ───────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 2.2))
    fig.patch.set_facecolor("#0a1628")
    ax.set_facecolor("#0a1628")
    times = np.linspace(0, len(y) / sr, num=len(y))
    ax.plot(times, y, color="#22d3ee", linewidth=0.4)
    ax.set_xlabel("Time (s)", color="#aaa", fontsize=9)
    ax.set_ylabel("Amplitude", color="#aaa", fontsize=9)
    ax.set_title("Audio Waveform", color="#fff", fontsize=11, pad=8)
    ax.tick_params(colors="#888", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#333")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    waveform_b64 = base64.b64encode(buf.getvalue()).decode()

    # ── Mel Spectrogram ────────────────────────
    fig, ax = plt.subplots(figsize=(7, 2.8))
    fig.patch.set_facecolor("#0a1628")
    ax.set_facecolor("#0a1628")
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(S_dB, sr=sr, x_axis="time", y_axis="mel", ax=ax, cmap="viridis")
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.ax.yaxis.set_tick_params(color="#aaa")
    cbar.outline.set_edgecolor("#333")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#aaa", fontsize=8)
    ax.set_title("Mel Spectrogram", color="#fff", fontsize=11, pad=8)
    ax.set_xlabel("Time (s)", color="#aaa", fontsize=9)
    ax.set_ylabel("Hz", color="#aaa", fontsize=9)
    ax.tick_params(colors="#888", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#333")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    mel_b64 = base64.b64encode(buf.getvalue()).decode()

    return waveform_b64, mel_b64


@app.route("/")
def index():
    return send_from_directory("templates", "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file uploaded"}), 400

    file = request.files["audio"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": f"File type not allowed. Use: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    # Save with a unique name to avoid collisions
    ext = secure_filename(file.filename).rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    try:
        # Predict emotion
        emotion = rec.predict(filepath)

        # Predict probabilities
        probabilities = rec.predict_proba(filepath)
        # Convert numpy floats to Python floats for JSON
        probabilities = {k: round(float(v) * 100, 2) for k, v in probabilities.items()}

        # Generate visual outputs
        waveform_b64, mel_b64 = generate_visuals(filepath)

        return jsonify({
            "emotion": emotion,
            "probabilities": probabilities,
            "waveform": waveform_b64,
            "melSpectrogram": mel_b64,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        # Clean up uploaded file
        if os.path.exists(filepath):
            os.remove(filepath)


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
