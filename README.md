# ⚗️ BiogasAI — AI-Powered Biogas Prediction System

> A production-ready, full-stack AI application for predicting biogas production using machine learning. Built with Python, Streamlit, scikit-learn, and MongoDB.

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Tech Stack](#tech-stack)
4. [Project Structure](#project-structure)
5. [Quick Start](#quick-start)
6. [MongoDB Atlas Setup](#mongodb-atlas-setup)
7. [Configuration](#configuration)
8. [Running the Application](#running-the-application)
9. [FastAPI (Optional)](#fastapi-optional)
10. [Deployment](#deployment)
11. [Scaling Guide](#scaling-guide)
12. [API Reference](#api-reference)

---

## 🌿 Overview

BiogasAI predicts **biogas production (m³)** from a biodigester given three operating parameters:

| Input | Range | Optimal |
|-------|-------|---------|
| Temperature (°C) | 15 – 70 | 35 – 42 |
| pH Level | 4.0 – 10.0 | 6.8 – 7.4 |
| Waste Quantity (kg) | 1 – 10,000 | Any |

**Key features:**
- 🤖 Gradient Boosting ML model (R² > 0.97)
- 📊 Interactive Streamlit dashboard with Plotly charts
- 🗄️ MongoDB integration with automatic in-memory fallback
- ⚠️ Smart alerts & actionable recommendations
- 🚀 Optional FastAPI REST backend
- 📥 CSV export of prediction history

---

## 🏗️ Architecture

```
User Browser
     │
     ▼
┌─────────────────────────┐
│   Streamlit Frontend    │  ← frontend/app.py
│   (Interactive UI)      │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│   BiogasPredictor       │  ← backend/predictor.py
│   (Business Logic)      │
└──────┬──────────┬───────┘
       │          │
       ▼          ▼
┌───────────┐  ┌─────────────────┐
│ ML Model  │  │   DB Manager    │  ← database/db_manager.py
│ (sklearn) │  │ MongoDB / Mem   │
└───────────┘  └─────────────────┘
```

**Optional API path:**
```
Client → FastAPI (backend/api.py) → BiogasPredictor → Model + DB
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit 1.35+ |
| ML Model | scikit-learn (Gradient Boosting) |
| Data | Pandas, NumPy |
| Charts | Plotly |
| Database | MongoDB (PyMongo) |
| API | FastAPI + Uvicorn |
| Serialisation | Joblib |
| Config | python-dotenv |

---

## 📁 Project Structure

```
biogas_predictor/
│
├── frontend/
│   ├── __init__.py
│   └── app.py              # Streamlit dashboard (main UI)
│
├── backend/
│   ├── __init__.py
│   ├── predictor.py        # Core prediction service
│   └── api.py              # FastAPI REST endpoints
│
├── models/
│   ├── __init__.py
│   ├── train_model.py      # Dataset generation + model training
│   ├── biogas_model.pkl    # Trained model (auto-generated)
│   ├── scaler.pkl          # Feature scaler (auto-generated)
│   ├── model_meta.json     # Metrics + metadata (auto-generated)
│   └── sample_data.csv     # 30-row seed dataset (auto-generated)
│
├── database/
│   ├── __init__.py
│   └── db_manager.py       # MongoDB + in-memory abstraction
│
├── assets/                 # Static assets (logos, screenshots)
│
├── requirements.txt
├── setup.py                # One-time setup script
├── .env.example            # Environment variable template
└── README.md
```

---

## ⚡ Quick Start

### Prerequisites
- Python 3.9 or higher
- pip

### 1. Clone / extract the project

```bash
cd biogas_predictor
```

### 2. Run the setup script (recommended)

```bash
python setup.py
```

This installs all dependencies and trains the ML model automatically.

### 3. Or install manually

```bash
pip install -r requirements.txt
python models/train_model.py
```

### 4. Launch the app

```bash
streamlit run frontend/app.py
```

Open your browser at **http://localhost:8501**

---

## 🍃 MongoDB Atlas Setup

Follow these steps to connect a free cloud MongoDB database:

### Step 1 — Create a free cluster

1. Go to [https://cloud.mongodb.com](https://cloud.mongodb.com)
2. Sign up / log in
3. Click **"Build a Database"** → choose **"M0 Free"**
4. Select a cloud provider & region → click **"Create"**

### Step 2 — Create a database user

1. In the left sidebar → **Database Access**
2. Click **"Add New Database User"**
3. Choose **"Password"** authentication
4. Enter a username and a **strong password** (save these!)
5. Set role to **"Read and Write to Any Database"**
6. Click **"Add User"**

### Step 3 — Whitelist your IP

1. In the left sidebar → **Network Access**
2. Click **"Add IP Address"**
3. For development: click **"Allow Access from Anywhere"** (`0.0.0.0/0`)
4. For production: enter your server's specific IP
5. Click **"Confirm"**

### Step 4 — Get your connection string

1. In the left sidebar → **Database** → click **"Connect"**
2. Choose **"Drivers"** → select **Python** → version **3.12 or later**
3. Copy the connection string — it looks like:
   ```
   mongodb+srv://<username>:<password>@cluster0.xxxxx.mongodb.net/
   ```
4. Replace `<username>` and `<password>` with your credentials

### Step 5 — Configure the app

```bash
cp .env.example .env
```

Edit `.env`:
```env
MONGO_URI=mongodb+srv://myuser:mypassword@cluster0.xxxxx.mongodb.net/?retryWrites=true&w=majority
```

### Step 6 — Verify connection

```python
from database.db_manager import get_db_manager
db = get_db_manager()
print("Connected:", db.health_check())  # Should print: Connected: True
```

> **💡 Tip:** If MongoDB is unavailable, the app automatically uses an in-memory store — perfect for demos without a live database.

---

## ⚙️ Configuration

All settings live in `.env` (copy from `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `MONGO_URI` | `mongodb://localhost:27017/` | MongoDB connection string |
| `DB_NAME` | `biogas_db` | Database name |
| `COLLECTION_NAME` | `predictions` | Collection name |
| `API_HOST` | `0.0.0.0` | FastAPI host |
| `API_PORT` | `8000` | FastAPI port |

---

## 🖥️ Running the Application

### Streamlit Frontend

```bash
streamlit run frontend/app.py
# → http://localhost:8501
```

### Retrain the model

```bash
python models/train_model.py
```

---

## 🚀 FastAPI (Optional)

```bash
uvicorn backend.api:app --reload --host 0.0.0.0 --port 8000
```

Interactive docs available at: **http://localhost:8000/docs**

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | DB & API health check |
| POST | `/predict` | Run a prediction |
| GET | `/history?n=50` | Fetch recent predictions |

### Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"temperature": 38, "ph": 7.0, "waste_quantity": 200}'
```

---

## ☁️ Deployment

### Streamlit Cloud (Free)

1. Push the project to a public GitHub repository
2. Go to [https://share.streamlit.io](https://share.streamlit.io)
3. Click **"New app"** → select your repo
4. Set **Main file path**: `frontend/app.py`
5. Under **Advanced settings → Secrets**, add:
   ```toml
   MONGO_URI = "mongodb+srv://..."
   ```
6. Click **"Deploy"**

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt && python models/train_model.py
EXPOSE 8501
CMD ["streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0"]
```

```bash
docker build -t biogasai .
docker run -p 8501:8501 -e MONGO_URI="your_uri" biogasai
```

### Heroku / Railway / Render

Add a `Procfile`:
```
web: streamlit run frontend/app.py --server.port=$PORT --server.address=0.0.0.0
```

---

## 📈 Scaling Guide

### Swap MongoDB → PostgreSQL

Only `database/db_manager.py` needs changes:

```python
class PostgreSQLManager(BaseDB):
    def __init__(self, dsn: str):
        import psycopg2
        self.conn = psycopg2.connect(dsn)
        # ... implement insert_prediction, get_all_predictions etc.
```

Then in `get_db_manager()`:
```python
def get_db_manager(uri=None):
    if os.getenv("DB_TYPE") == "postgres":
        return PostgreSQLManager(os.getenv("DATABASE_URL"))
    return MongoDBManager(uri=uri)
```

No changes needed in `backend/predictor.py` or `frontend/app.py`.

### Swap ML Model

Only `models/train_model.py` needs a new `train_and_save()` — the `predict()` function signature stays the same.

---

## 📡 API Reference

### POST /predict

**Request body:**
```json
{
  "temperature": 38.0,
  "ph": 7.0,
  "waste_quantity": 200.0
}
```

**Response:**
```json
{
  "predicted_gas": 38.421,
  "efficiency_pct": 42.7,
  "status": "good",
  "alerts": [],
  "recommendations": []
}
```

---

## 📄 License

MIT — free to use, modify, and distribute.

---

*Built with ❤️ using Python, Streamlit, scikit-learn, and MongoDB.*
