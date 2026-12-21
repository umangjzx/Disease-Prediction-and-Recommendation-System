# 🧠 Disease Prediction and Recommendation System

> An intelligent AI-powered web application for early disease detection and personalized health recommendations using user symptoms.

---

## 📌 Overview

This project leverages **machine learning** and **NLP** techniques to predict probable diseases based on user symptoms and provides actionable health suggestions. Designed with **FastAPI**, **Tailwind CSS**, and **scikit-learn**, it offers a user-friendly interface for fast and reliable diagnosis support.

---

## 🚀 Features

- 🧠 AI/ML-powered disease prediction
- 📊 Trained on real-world health datasets
- 🔎 Symptom-based input with intelligent suggestions
- 📋 Dynamic health recommendations
- 📱 Responsive & modern UI with Tailwind CSS
- 🔐 Secure and efficient backend (Python + FastAPI)
- 💾 Model loading from `.pkl` for fast predictions

---

## 🛠️ Tech Stack

| Category        | Technologies Used                                   |
|-----------------|-----------------------------------------------------|
| **Frontend**    | HTML, Tailwind CSS, JavaScript                      |
| **Backend**     | Python, FastAPI + uvicorn                           |
| **ML Model**    | Scikit-learn, Pandas, NumPy                         |
| **Visualization**| Matplotlib, Seaborn                                |
| **Database (Optional)** | SQLite / PostgreSQL                         |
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
