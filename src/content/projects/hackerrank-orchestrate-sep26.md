# HackerRank Orchestrate: AI Financial Affordability Agent

```
  ____                   ___       __        __    _ _   ___ 
 | __ ) _   _ _   _     / _ \ _ __ \ \      / /_ _(_) |_|__ \
 |  _ \| | | | | | |   | | | | '__| \ \ /\ / / _` | | __| / /
 | |_) | |_| | |_| |   | |_| | |     \ V  V / (_| | | |_ |_| 
 |____/ \__,_|\__, |    \___/|_|      \_/\_/ \__,_|_|\__(_) 
              |___/                                          
```

> **Multimodal AI financial affordability agent combining deterministic cashflow forecasting with Gemini 3.8 Flash OCR extraction and Gemini 3.1 Pro grounded explanations — securing Top 150 globally.**

---

## 🎯 Overview & Problem Statement

Deciding whether a consumer can safely afford a major expense ("Can I afford this laptop?") requires far more than checking a current bank balance. A reliable advisor must project recurring bills, pending transactions, confirmed future income, multi-currency conversions, available installment plans, and unstructured evidence buried in chat messages, receipts, payroll letters, and bills—while never hallucinating arithmetic.

Built for the **HackerRank Orchestrate 24-hour Hackathon (September 2026: Buy or Wait?)**, this Python agent earned a **Top 150 global placement**, processing **275** complex multi-currency requests (`INR`, `ZAR`, `IDR`, `USD`, `EUR`) with zero hallucinations.

---

## 🏗️ System Architecture & Data Flow

```
+-------------------------------------------------------------------+
| Multi-Source Financial Inputs (dataset/)                          |
|  - financial_profiles.csv · financial_events.csv · exchange_rates |
|  - messages.csv (user/request context)                            |
|  - media/images/ (payroll letters, bills, receipts, statements)   |
+----------------+--------------------------------+-----------------+
                 |                                |
                 v                                v
+----------------------------------+   +----------------------------+
| Multimodal Extraction Layer      |   | Persistent Inference Cache |
|  - Gemini 3.8 Flash (OCR/Vision) |<->|  - Eliminates redundant    |
|  - Message & Image Reconciliation|   |    LLM calls across runs   |
+----------------+-----------------+   +----------------------------+
                 |
                 v
+-------------------------------------------------------------------+
| Deterministic Financial Forecasting Engine                        |
|  - Projects dated cashflows & multi-currency conversions          |
|  - Protects essential spending & preferred minimum balance floor  |
|  - Selects optimal plan: full | partial | installments | wait | no|
|  - Identifies minimal spending_changes_needed (stop / reduce_to)  |
+----------------------------------+--------------------------------+
                                   |
                                   v
+-------------------------------------------------------------------+
| Grounded Explanation Synthesis (Gemini 3.1 Pro)                   |
|  - Synthesizes human-readable rationale strictly from exact math  |
+-------------------------------------------------------------------+
```

---

## ⚡ Key Features & Engineering Innovations

- **Deterministic Cashflow Forecasting Engine**: Models day-by-day forward balances across historical, pending, and confirmed events, computing `amount_safe_to_pay`, `earliest_date_for_full_payment`, and actionable `spending_changes_needed` (`stop:<event_id>`, `reduce_to:<event_id>:<amount>`) while strictly enforcing minimum balance floors.
- **Dual-Model Gemini Pipeline**: Uses **Gemini 3.8 Flash** for high-speed OCR extraction from financial document images (payroll letters, receipts, bills) and message reconciliation, paired with **Gemini 3.1 Pro** to synthesize grounded decision explanations from deterministic math outputs.
- **Persistent Caching Layer**: Caches extracted multimodal evidence and model calls to maximize throughput across large request batches, avoiding redundant inferences.
- **Multi-Currency & Personalized Recommendation Logic**: Supports `INR`, `ZAR`, `IDR`, `USD`, and `EUR` dated exchange rates alongside user-specific payment preferences and priority rules (`full_payment`, `partial_payment`, `installments`, `wait`, `not_recommended`).

---

## 📊 Benchmark Metrics & Performance

| Metric | Measured Value | Scope / Context |
| :--- | :--- | :--- |
| **Global Ranking** | **Top 150 Worldwide** | HackerRank Orchestrate 24-Hr Hackathon (Sept 2026) |
| **Complex Requests Processed** | **275 Requests** | `250` evaluation + `25` sample requests |
| **Arithmetic Hallucinations** | **0 (Zero)** | Deterministic math decoupled from LLM synthesis |
| **Supported Currencies** | **5 Currencies** | `INR`, `ZAR`, `IDR`, `USD`, `EUR` dated conversion |
| **Decision Classes** | **4 Statuses / 5 Methods** | Full, partial, installments, wait, or not recommended |

---

## 🛠️ Tech Stack & Badges

- **Languages & Core**: `Python`, `CSV / Relational Data Joins`, `Persistent Caching`
- **Multimodal & LLMs**: `Gemini 3.8 Flash (OCR & Extraction)`, `Gemini 3.1 Pro (Synthesis)`
- **Domain Engine**: `Deterministic Financial Forecasting`, `Multi-Currency Cashflow Modeling`, `Constraint Optimization`

---

## 🔗 Repository & Competition

- **GitHub Repository**: [https://github.com/ladsad/hackerrank-orchestra](https://github.com/ladsad/hackerrank-orchestra)
- **Competition**: HackerRank Orchestrate Hackathon (September 2026)
