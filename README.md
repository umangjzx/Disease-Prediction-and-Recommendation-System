# 🧠 Disease Prediction and Recommendation System

> An intelligent AI-powered web application for early disease detection and personalized health recommendations using user symptoms.

---

## 📌 Overview

This project leverages **machine learning** and **NLP** techniques to predict probable diseases based on user symptoms and provides actionable health suggestions. Designed with **FastAPI**, a self-contained HTML/CSS/JavaScript page, and **scikit-learn**, it offers a user-friendly interface for fast and reliable diagnosis support.

---

## 🚀 Features

- 🧠 AI/ML-powered disease prediction
- 📊 Trained on generated synthetic data (a demo, not real clinical data)
- 🔎 Symptom-based input with intelligent suggestions
- 📋 Dynamic health recommendations
- 📱 Single-page UI with custom CSS, embedded in the FastAPI app
- 🔐 Secure and efficient backend (Python + FastAPI)
- 💾 Model loading from `.pkl` for fast predictions

---

## 🛠️ Tech Stack

| Category        | Technologies Used                                   |
|-----------------|-----------------------------------------------------|
| **Frontend**    | HTML, custom CSS (embedded in `disease_prediction.py`), JavaScript |
| **Backend**     | Python, FastAPI + uvicorn                           |
| **ML Model**    | Scikit-learn, Pandas, NumPy                         |
| **Visualization**| Matplotlib, Seaborn                                |
| **Database (Optional)** | PostgreSQL (via psycopg2; falls back to in-memory mode) |
| **Deployment Ready** | GitHub + Docker + CI                             |

---

## 🧪 How It Works

1. **User selects symptoms** via a checkbox interface.
2. The input is processed and vectorized.
3. A pre-trained model (`disease_model.pkl`) predicts the most probable disease.
4. The system then returns:
   - 🩺 Disease name
   - 📝 Precautionary advice
   - 🧬 Additional resources or next steps

---

## Architecture

One FastAPI process (`disease_prediction.py`) serves an embedded HTML page, the prediction endpoints and the triage agent. The classifier is trained on synthetic data and PostgreSQL is optional (the app falls back to in-memory mode).

```mermaid
flowchart LR
    User["Browser: embedded HTML page"]
    subgraph apisg["FastAPI: disease_prediction.py"]
        Index["GET /"]
        Predict["POST /predict"]
        Chat["POST /agent/chat"]
        Status["GET /agent/status"]
        Train["POST /train"]
        Stats["GET /stats"]
    end
    subgraph mlsg["ML: DiseasePredictor"]
        Synth["generate_synthetic_data"]
        Models["Naive Bayes / Decision Tree / Random Forest"]
        Shap["SHAP explanation"]
    end
    Pkl[("disease_model.pkl")]
    Agent["TriageAgent: triage_agent.py"]
    Rules["Red-flag rules and symptom extraction"]
    LLM["Optional LLM: Groq / Gemini / OpenRouter / Ollama"]
    PG[("PostgreSQL (optional): treatments, patient_records")]

    User --> Index
    User --> Predict
    User --> Chat
    Predict --> Models
    Predict --> Shap
    Predict -->|"fetch treatments, store record"| PG
    Chat --> Agent
    Agent -->|"emergency rules run first"| Rules
    Agent -->|"predict_conditions, explain_prediction"| Models
    Agent -.->|"if LLM_PROVIDER set"| LLM
    Status --> Agent
    Train --> Synth
    Synth --> Models
    Models -->|"save or load"| Pkl
    Stats --> PG
```

- **API and UI**: `disease_prediction.py` (routes `/`, `/predict`, `/agent/chat`, `/agent/status`, `/train`, `/stats`; the page is the `HTML_TEMPLATE` string)
- **Model**: `DiseasePredictor` in `disease_prediction.py` (synthetic data, three candidate classifiers, SHAP explanations, pickle save/load of `disease_model.pkl`; trained on first start or at Docker build)
- **Triage agent**: `triage_agent.py` (`TriageAgent`, tools `list_symptoms`, `check_red_flags`, `predict_conditions`, `explain_prediction`, offline fallback when no LLM is configured)
- **Database**: `DatabaseManager` in `disease_prediction.py` (PostgreSQL tables `symptoms`, `diseases`, `treatments`, `patient_records`, `disease_symptoms`; configured with `DB_*` env vars, disabled with `DB_ENABLED=0`)

## 🖥️ Installation

### ✅ Prerequisites

- Python 3.7+
- Git
- pip


---

## 🤖 Agentic triage assistant (new)

`POST /agent/chat` runs a small **tool-calling agent** over the trained model:
`check_red_flags → predict_conditions → explain_prediction`, replying in plain language.

```bash
curl -X POST localhost:5000/agent/chat -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"fever, chills, tired and a dry cough"}]}'
```

- **Safety first:** deterministic emergency rules (chest pain + breathlessness, stroke signs, seizure, self-harm…) run *before* any model and always override it. Every reply carries a disclaimer. This is **not** a diagnosis; the model is trained on **synthetic** data and is a demo.
- **Free LLM options** (set in `.env`, see `.env.example`): `LLM_PROVIDER=groq | gemini | openrouter | ollama`
  - [Groq](https://console.groq.com) / [Google AI Studio (Gemini)](https://aistudio.google.com) / [OpenRouter](https://openrouter.ai) have free tiers; [Ollama](https://ollama.com) runs fully local with no key.
  - Any OpenAI-compatible endpoint works via `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`.
- **No key? Still works:** an offline agent extracts symptoms from plain language and ranks conditions deterministically. If the LLM errors, it falls back automatically. `GET /agent/status` shows the active mode.

## ⚙️ Configuration, tests, Docker

```bash
cp .env.example .env            # optional: PostgreSQL + LLM settings
pip install -r requirements-dev.txt
python -m pytest                # 11 tests, no database or API key needed
docker build -t disease-prediction . && docker run -p 5000:5000 disease-prediction
```

The API is now built on **FastAPI** (was Flask) and served by uvicorn: typed request models, automatic interactive docs at **`/docs`**, and blocking ML/DB work runs in a threadpool. It binds to `127.0.0.1` by default (set `HOST` / `PORT` / `DEBUG` to change). Database credentials come from `DB_*` environment variables instead of source code. CI runs the tests on every push.
