# Turn Detector: Hinglish Voice AI Turn Detection

```
  _____                   ____       _            _             
 |_   _|   _ _ __ _ __   |  _ \  ___| |_ ___  ___| |_ ___  _ __ 
   | || | | | '__| '_ \  | | | |/ _ \ __/ _ \/ __| __/ _ \| '__|
   | || |_| | |  | | | | | |_| |  __/ ||  __/ (__| || (_) | |   
   |_| \__,_|_|  |_| |_| |____/ \___|\__\___|\___|\__\___/|_|   
```

> **Lightweight audio-based end-of-utterance turn-detection model optimized for Hinglish (Hindi-English code-switched) voice AI conversations, complete with a custom Hinglish eval benchmark and Gradio live demo.**

---

## 🎯 Overview & Problem Statement

Voice AI agents rely on accurate turn detection (endpointing) to know when a speaker has finished their turn versus pausing mid-thought. Standard VAD timers or English-only turn detectors frequently interrupt Hindi-English code-switched (**Hinglish**) speakers mid-clause due to distinct prosody, filler words, and multilingual phrasing.

**Turn Detector** provides a compact, audio-based sequence classification model tailored specifically for Hinglish conversational turn-taking, paired with a custom hand-sourced Hinglish evaluation benchmark and an interactive Gradio demo for live inference testing.

---

## 🏗️ System Architecture & Pipeline

```
+-------------------------------------------------------------------+
| Audio Stream & Dataset Preparation (data/, splits.py, segment.py) |
|  - Download, audio segmentation, and train/val split generation   |
|  - Custom hand-sourced Hinglish eval dataset (hinglish_data/)     |
+-----------------------------------+-------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------+
| Lightweight Audio Turn-Detection Model (models/, train.py)        |
|  - Configured via configs/default.yaml                            |
|  - Binary/sequence end-of-utterance classification                |
+-----------------------------------+-------------------------------+
                                    |
              +---------------------+---------------------+
              |                                           |
              v                                           v
+-----------------------------+             +-----------------------+
| Evaluation Harness (eval.py)|             | Live Gradio Demo      |
|  - Validation & Hinglish    |             |  - demo/app.py        |
|    code-switched benchmarks |             |  - Interactive audio  |
+-----------------------------+             +-----------------------+
```

---

## ⚡ Key Features & Engineering Innovations

- **Hinglish Code-Switched Optimization**: Built specifically to address prosodic pauses and end-of-utterance cues in mixed Hindi-English speech rather than monolingual English datasets.
- **Custom Hinglish Evaluation Set (`hinglish_data/`)**: Hand-sourced and audited Hinglish conversational examples (`audit_dataset.py`, `hinglish_seed.py`) to rigorously measure endpointing quality beyond generic benchmarks.
- **Config-Driven Training & Evaluation**: Reproducible YAML-configured pipeline (`configs/default.yaml`, `train.py`, `eval.py`, `segment.py`, `splits.py`) logging experiment results under `results/`.
- **Interactive Gradio Demo (`demo/app.py`)**: Real-time web testing interface allowing users and researchers to upload or record Hinglish audio clips and inspect turn-completion predictions.

---

## 📊 Pipeline Components & Workflow

| Component | Entrypoint / Path | Responsibility |
| :--- | :--- | :--- |
| **Data & Segmentation** | `download.py`, `segment.py`, `splits.py` | Audio ingestion, utterance segmentation, split hygiene |
| **Dataset Auditing** | `audit_dataset.py`, `hinglish_seed.py` | Custom Hinglish evaluation set curation & checks |
| **Model Training** | `train.py --config configs/default.yaml` | Lightweight PyTorch audio turn-detection training |
| **Evaluation** | `eval.py --eval_set val` | Quantitative evaluation on val and Hinglish splits |
| **Interactive Demo** | `demo/app.py` | Live Gradio testing interface |

---

## 🛠️ Tech Stack & Badges

- **ML & Audio**: `PyTorch`, `Audio ML`, `Sequence Classification`, `Turn Detection / Endpointing`
- **NLP & Data**: `Hinglish (Code-Switched Hindi-English)`, `Custom Hinglish Evaluation Benchmark`
- **Tooling & Demo**: `Python`, `Gradio`, `YAML Configs`

---

## 🔗 Project Status

- **Scope**: Local Voice AI / Audio ML Project (`ShipRocket-DS-Model/`)
