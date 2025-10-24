# Are You Sleepy? - Eye Detection MLOps with MLflow

![Sleepy](/images/sleepy.png)

Aplikasi real-time untuk mendeteksi apakah mata pengguna terbuka atau tertutup menggunakan model machine learning yang diintegrasikan dengan MLflow untuk tracking dan model registry.

## Fitur

- Real-time eye state detection (Open/Closed)
- Confidence score untuk setiap prediksi
- MLflow integration untuk model tracking dan versioning
- Web interface yang user-friendly
- FastAPI backend dengan CORS support

## Tech Stack

- Backend: FastAPI, PyTorch, Transformers
- Frontend: HTML5, JavaScript
- ML Tracking: MLflow
- Model: MobileNetV2 dari HuggingFace (Michal Mlodawski)

## Prerequisites

- Python 3.8+
- pip atau uv
- MLflow tracking server (berjalan di localhost:5000)

## Installation

### Menggunakan pip

```bash
pip install -r requirements.txt
```

### Menggunakan astral/uv

```bash
uv pip install -r requirements.txt
```

Atau jika menggunakan uv venv:

```bash
uv venv
source .venv/bin/activate  # Linux/Mac
# atau
.venv\Scripts\activate  # Windows
# lalu
uv sync
```

## Penggunaan

1. Start MLflow tracking server (jika belum berjalan):
```bash
./start_mlflow.sh
# atau
mlflow server \
    --backend-store-uri sqlite:///mlflow-data/mlflow.db \
    --default-artifact-root ./mlflow-artifacts \
    --host 0.0.0.0 \
    --port 5050 \
    --serve-artifacts
```
Server dan UI MLflow akan berjalan di http://localhost:5050

2. Start FastAPI backend:
```bash
./start_api.sh
# atau
python app/server.py
```
Backend akan berjalan di http://localhost:8080

3. Buka file index.html secara langsung di browser

4. Gunakan aplikasi:
   - Klik "Take Photo" untuk menangkap frame dari webcam
   - Klik "Retake" untuk mengambil foto ulang
   - Klik "Predict" untuk menjalankan prediksi
   - Hasil akan menampilkan eye state (Open/Closed) dan confidence score

## Struktur Project

```
are-you-sleepy-mlops/
├── app/
│   └── server.py           # FastAPI backend
├── index.html              # Frontend web interface
├── requirements.txt        # Python dependencies
└── README.md              # Dokumentasi ini
```

## Model

Model yang digunakan adalah MobileNetV2 yang dilatih untuk klasifikasi open/closed eyes dari HuggingFace:
- Model Name: MichalMlodawski/open-closed-eye-classification-mobilev2
- Output: Binary classification (0=Closed, 1=Open)
- Confidence: Probability score 0-1

## Troubleshooting

### Kamera tidak bisa diakses
- Pastikan browser memiliki permission untuk akses kamera
- Gunakan HTTPS atau localhost
- Cek apakah aplikasi lain sudah menggunakan kamera

### MLflow connection error
- Pastikan MLflow server sudah berjalan dengan `mlflow ui`
- Cek apakah server berjalan di http://localhost:5000

### Model loading error
- Pastikan internet connection stabil (model diunduh dari HuggingFace)
- Cek disk space yang cukup untuk model (~25MB)
- Pastikan PyTorch dan Transformers sudah terinstall

## API Endpoints

### POST /predict
Menjalankan prediksi pada image yang dikirim.

Request:
```json
{
  "image": "base64_encoded_image"
}
```

Response:
```json
{
  "prediction": 1,
  "confidence": 0.95,
  "confidence_percent": 95.0,
  "state": "Open"
}
```

### GET /health
Health check endpoint.

Response:
```json
{
  "status": "healthy",
  "model_loaded": true
}
```