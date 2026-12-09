# Bolo Hisaab (बोलो हिसाब): Voice-First Payroll & Ledger Assistant

```
  ____        _         _   _ _                 _     
 | __ )  ___ | | ___   | | | (_)___  __ _  __ _| |__  
 |  _ \ / _ \| |/ _ \  | |_| | / __|/ _` |/ _` | '_ \ 
 | |_) | (_) | | (_) | |  _  | \__ \ (_| | (_| | |_) |
 |____/ \___/|_|\___/  |_| |_|_|___/\__,_|\__,_|_.__/ 
```

> **Zero-key, voice-first salary, leave, and advance tracking PWA for Indian households and small shops — powered by a deterministic multilingual Hinglish/Marathi/Devanagari NLU engine.**

---

## 🎯 Overview & Problem Statement

Managing domestic help and small-shop staff payroll (attendance, half-day leaves, mid-month salary advances, and carry-forward balances) typically relies on scattered notebooks or ad-hoc chat messages. Off-the-shelf voice AI tools often require paid cloud API keys, struggle with Hindi/Marathi/Hinglish code-switching and Indian fractional number idioms (`dedh`, `dhai`, `sawa`, `paune`), and risk hallucinated financial math.

**Bolo Hisaab (बोलो हिसाब)** — built solo (*Team Ek Awaaz*) for *India Runs on Voice (Scaler × Wispr Flow)* in November 2026 — solves this with a mobile-first **PWA** backed by **FastAPI** and **Pydantic** that runs completely out-of-the-box with zero API keys while supporting optional Wispr Flow STT and LLM extraction fallbacks. All payroll arithmetic and read-back confirmations remain strictly deterministic.

---

## 🏗️ System Architecture & Data Flow

```
                      +---------------------------------------------+
                      |      Mobile Web UI & PWA (web/)             |
                      |  Web Speech API (hi-IN / en-IN)             |
                      |  SpeechSynthesis TTS (hi/mr/pa/en-IN)       |
                      |  2-Failure Touch Keypad + Bolo/Likho/Hisaab |
                      +----------------------+----------------------+
                                             |
                               JSON Turn / Ledger HTTP
                                             v
                      +---------------------------------------------+
                      |      FastAPI Service (backend/app/main.py)  |
                      |  /api/turn · /api/ledger · /api/transcribe  |
                      +----------------------+----------------------+
                                             |
                                             v
                      +---------------------------------------------+
                      |   8-State Dialog State Machine (dialog.py)  |
                      |  Read-back · Inline Patch · Soft Undo       |
                      +-------+--------------+--------------+-------+
                              |              |              |
                              v              v              v
                  +---------------+  +---------------+  +---------------+
                  | Rule NLU      |  | Pure Payroll  |  | Store         |
                  | Parser        |  | Engine        |  | Protocol      |
                  | (Devanagari   |  | (Carry-fwd    |  | SQLiteStore / |
                  |  + Idioms)    |  |  & Daily Rate)|  | ClientStore   |
                  +---------------+  +---------------+  +---------------+
```

---

## ⚡ Key Features & Engineering Innovations

- **Deterministic Multilingual NLU Parser**: Handles Devanagari-to-Roman transliteration with Hindi schwa deletion, Hinglish/Marathi ASR mishearings, Indian fractional number idioms (`dedh sau`, `dhai hazaar`, `sawa do sau`, `paune teen sau`), tense-aware dates, phonetic/fuzzy staff disambiguation, and multi-entry command splitting.
- **Stateless 8-State Dialog Machine & Pure Payroll Engine**: Enforces explicit spoken/text read-back before saving, inline single-field correction (`"Nahi, 1500 tha"`), duplicate same-day leave prevention, double confirmation for large advances (>₹5,000 or >50% salary), soft undo, and multi-month advance carry-forward (`Pichla Baaki` / `Agle Mahine Baaki`).
- **Zero-Key Default + Optional Adapters**: Works locally via browser **Web Speech API** STT and **SpeechSynthesis** TTS, with optional server-side `POST /api/transcribe` Wispr Flow proxy and OpenAI-compatible/Ollama extraction fallback for unrecognized phrasing.
- **4-Language Worker Voice-Note Preview**: Generates WhatsApp-style audio ledger summaries in **Hindi, Marathi, Punjabi, and English**.
- **Dual Persistence Backends**: Implements a unified `Store` protocol supporting `SQLiteStore` on Docker volumes and stateless browser-held `ClientStore` for serverless Vercel deployment.

---

## 📊 Benchmark Metrics & Performance

| Metric | Measured Value | Scope / Verification |
| :--- | :--- | :--- |
| **Rule NLU Parser Benchmark** | **64 / 64 (100.0%)** | Evaluated across 9 categories in `cases.yaml` (zero LLM keys) |
| **Backend Automated Test Suite** | **94 / 94 Passing (~85% cov)** | Verified via `pytest -v` and Ruff lint checks |
| **Supported Output Languages** | **4 Languages** | Hindi (`hi-IN`), Marathi (`mr-IN`), Punjabi (`pa-IN`), English (`en-IN`) |
| **Dialog State Machine** | **8 Stateless Turn States** | Read-back, disambiguation, missing-field ask, 2-failure keypad |
| **CI/CD Verification** | **Zero-Key Docker Smoke Test** | Automated HTTP smoke test in GitHub Actions CI |

---

## 🛠️ Tech Stack & Badges

- **Backend & Validation**: `Python`, `FastAPI`, `Pydantic`, `SQLite`
- **Frontend & Voice**: `JavaScript`, `HTML/CSS`, `PWA`, `Web Speech API`, `SpeechSynthesis`
- **NLU & Architecture**: `Deterministic Rule NLU`, `8-State Dialog Machine`, `Optional Wispr Flow / LLM Fallback`
- **Testing & DevOps**: `Pytest`, `Ruff`, `Docker Compose`, `Vercel`, `GitHub Actions CI`

---

## 🔗 Repository & Deployment

- **GitHub Repository**: [https://github.com/ladsad/Bolo-Hisaab](https://github.com/ladsad/Bolo-Hisaab)
- **Quick Start**: `docker compose up --build` (serves zero-key mode on `http://localhost:8000` with SQLite persistence)
