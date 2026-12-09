# OP-06: Triage the Inbox

```
   ___  ____         ___   __     _____     _                   
  / _ \|  _ \       / _ \ / /_   |_   _| __(_) __ _  __ _  ___  
 | | | | |_) |____ | | | | '_ \    | || '__| |/ _` |/ _` |/ _ \ 
 | |_| |  __/_____|| |_| | (_) |   | || |  | | (_| | (_| |  __/ 
  \___/|_|          \___/ \___/    |_||_|  |_|\__,_|\__, |\___| 
                                                    |___/       
```

> **Production-grade, four-layer customer-support conversation triage service (`POST /triage`) passing all 6 qualification bars on the ABCD benchmark at 1.27 ms p95 latency and $0.00 fast-path cost.**

---

## 🎯 Overview & Problem Statement

Customer support triage services must classify multi-turn conversation prefixes into accurate intents and policy-compliant next actions, return well-calibrated confidence scores for `needs_human` escalation, handle noisy ASR/typo inputs, and remain immune to prompt-injection or hostile character attacks—all under tight latency and cost budgets.

Built for the **Deployment.inc Hiring Challenge (OP-06: Triage the Inbox)** on the ABCD dataset, this FastAPI service (`POST /triage`) combines deterministic input sanitization, a fast TF-IDF + Action State Tracking classifier, a budget-capped Groq LLM router with automatic quota failover, and 6-feature Platt scaling calibration.

---

## 🏗️ System Architecture & Data Flow

```
[ Inbound Request (Conversation Prefix <= 8 turns) ]
        |
        v
+----------------------------------------------+
| Layer 1: Input Boundary (src/boundary.py)    |
|  - Unicode NFC normalization                 |
|  - Zero-width & RTL/bidi stripping           |
|  - Control char removal & fail-safe envelope |
+----------------------+-----------------------+
                       |
                       v
+----------------------------------------------+
| Layer 2: Fast Path (src/fast_path.py)        |
|  - Opening customer turn weighting           |
|  - Sublinear TF-IDF (unigram + bigram)       |
|  - Logistic Regression (96 intent classes)   |
|  - Action State Tracking (AST) transitions   |
+----------------------+-----------------------+
                       |
                       v
+----------------------------------------------+
| Layer 3: Router & Budget LLM (src/router.py) |
|  - Heuristic noise & margin confidence check |
|  - Groq budget path (groq/compound-mini)     |
|  - Instant failover on rate/quota limits     |
+----------------------+-----------------------+
                       |
                       v
+----------------------------------------------+
| Layer 4: Policy & Calibration                |
|  - Hot-reloadable policy table (src/policy)  |
|  - 6-feature Platt scaling (src/calibration) |
|  - Calibrated threshold for `needs_human`    |
+----------------------------------------------+
```

---

## ⚡ Key Features & Engineering Innovations

- **Adversarial Input Boundary (`src/boundary.py`)**: Enforces Unicode NFC normalization, zero-width character stripping, RTL/bidi neutralization, and payload truncation, maintaining **100.00% schema validity** across hostile payloads (`hostile.jsonl`).
- **Sub-2ms Fast Path with Action State Tracking (`src/fast_path.py`)**: Pairs customer-opening-turn weighting and sublinear unigram+bigram TF-IDF + Logistic Regression (96 intents) with empirical `(intent, last_action_observed)` state transitions.
- **Budget-Aware LLM Routing (`src/router.py`, `src/llm_path.py`)**: Routes only low-margin or noisy conversations to `groq/compound-mini` with client-side failover so upstream rate limits never cause downtime.
- **Policy Enforcement & Platt Calibration (`src/policy.py`, `src/calibration.py`)**: Validates actions against a hot-reloadable policy table (`config/policy_table.json`) and maps raw model signals via 6-feature Platt scaling to empirical accuracy probabilities.

---

## 📊 Benchmark Metrics & Performance

Evaluated via official `grader.py` across 2,000 clean dev (`dev.jsonl`), 300 noisy dev (`dev_noisy.jsonl`), and 9 hostile inputs (`hostile.jsonl`):

| Metric | Published Baseline | Required Bar | Measured Result |
| :--- | :--- | :--- | :--- |
| **Intent Accuracy (clean+noisy)** | `0.3748` | `>= 0.55` | **0.6391 (PASS)** |
| **Action Accuracy (clean+noisy)** | `0.3913` | `>= 0.55` | **0.6926 (PASS)** |
| **Intent Macro-F1** | `0.4508` | `>= 0.50` | **0.6220 (PASS)** |
| **Clean-to-Noisy Action Gap** | `0.0743` | `<= 0.10` | **0.0873 (PASS)** |
| **Schema Validity (incl. hostile)** | `100.0%` | `100.0%` | **100.00% (PASS)** |
| **Confidence Error Ratio (top 70%)** | `1.0000` | `<= 0.85` | **0.6890 (PASS)** |
| **p95 Request Latency** | — | Reported | **1.27 ms** |
| **Cost per Message (Fast Path)** | — | Reported | **$0.00** |

---

## 🛠️ Tech Stack & Badges

- **Language & API**: `Python`, `FastAPI`, `Pydantic`, `Uvicorn`
- **ML & Calibration**: `Scikit-Learn (TF-IDF, Logistic Regression)`, `Action State Tracking`, `6-Feature Platt Scaling`
- **Routing & Guardrails**: `Groq (groq/compound-mini)`, `Unicode NFC / Bidi Sanitization`, `Hot-Reloadable Policy Table`
- **Verification**: `Official Grader (grader.py)`, `Pytest`, `Latency Benchmark CLI`

---

## 🔗 Repository & Deployment

- **GitHub Repository**: [https://github.com/ladsad/deployment.inc-OP-06](https://github.com/ladsad/deployment.inc-OP-06)
- **CLI Commands**: `scripts/reproduce.sh serve|eval|grade|bench|test`
