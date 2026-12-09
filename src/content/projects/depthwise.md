# Depthwise: Market Microstructure Learning Platform

```
  ____             _   _            _          
 |  _ \  ___ _ __ | |_| |__ __      _(_)___  ___ 
 | | | |/ _ \ '_ \| __| '_ \\ \ /\ / / / __|/ _ \
 | |_| |  __/ |_) | |_| | | |\ V  V /| \__ \  __/
 |____/ \___| .__/ \__|_| |_| \_/\_/ |_|___/\___|
            |_|                                  
```

> **Dual-mode market microstructure platform pairing a deterministic Go order-matching & OFI signal engine with a real-time React/TypeScript WebSocket debugger and evidence-first LLM explainer.**

---

## 🎯 Overview & Problem Statement

Understanding market microstructure—how limit order books match via price-time priority, how Order Flow Imbalance (OFI) drives price discovery, and how liquidity shocks propagate—is difficult using static charts alone. Conversely, passing raw market ticks directly to an LLM produces ungrounded speculation.

**Depthwise** bridges deterministic quantitative simulation and interactive visualization across two modes over shared **WebSockets**: **Learning Lab** (synthetic scenarios with known ground truth) and **Live Pulse** (real-time IEX trade/quote streams via Alpaca and Finnhub). The LLM never receives raw market feeds to guess verdicts; it only translates pre-computed deterministic engine evidence into plain-language explanations.

---

## 🏗️ System Architecture & Data Flow

```
+-----------------------------------+     +-----------------------------------+
| Learning Lab Scenarios            |     | Live Pulse Market Feeds           |
| (FIFO, Partial Fills, OFI Skew)   |     | Alpaca IEX (Primary) / Finnhub    |
+-----------------+-----------------+     +-----------------+-----------------+
                  |                                         |
                  +--------------------+--------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| Go Deterministic Engine & Signal Layer (engine/)                            |
|  - Single-symbol matching event loop (sub-microsecond latency)              |
|  - Cont-Kukanov-Stoikov Order Flow Imbalance (OFI) rolling accumulator      |
+--------------------------------------+--------------------------------------+
                                       |
                        Structured Evidence via WebSockets
                       (Cloudflare Workers + Durable Objects)
                                       |
         +-----------------------------+-----------------------------+
         |                                                           |
         v                                                           v
+------------------------------------------+      +---------------------------+
| React + TypeScript Frontend              |      | Evidence-First LLM Layer  |
|  - Level-2 FIFO Order Book Ladder        |      | Cloudflare Workers AI     |
|  - Single-Tick Step Debugger & Scrubbing |      | (Explains pre-computed    |
|  - Quantitative OFI Signal HUD           |      |  structured signals only) |
|  - Bookmap-Style Depth Waterfall Heatmap |      +---------------------------+
+------------------------------------------+
```

---

## ⚡ Key Features & Engineering Innovations

- **Deterministic Go Matching Engine**: Single-symbol price-time priority (FIFO) event loop written in **Go** with sub-microsecond execution latency and Go unit test verification (`go test -v ./...`).
- **Cont-Kukanov-Stoikov OFI Signal Engine**: Computes rolling-window Order Flow Imbalance directional pressure gauges with equilibrium centerlines and threshold flags (e.g., `>= 3.0x` buy skew).
- **Evidence-First AI Architecture**: Market data is strictly processed by the Go matching and signal engines before reaching **Cloudflare Workers AI**—guaranteeing the LLM explains verified quantitative evidence rather than fabricating price-move verdicts.
- **Interactive Microstructure UI**: Features a live Level-2 bid/ask depth ladder with FIFO queue slots, single-tick step debugger (`0.5x` to `Fast` playback and scrubbing), Bookmap-style 2D depth-over-time waterfall heatmap, and plain-English event inspector.
- **Edge-Native Deployment**: Designed for **Cloudflare Workers + Durable Objects** (real-time WebSocket state) and **Vercel / Cloudflare Pages** (frontend).

---

## 📊 Benchmark Metrics & Performance

| Component / Capability | Specification | Verification / Mode |
| :--- | :--- | :--- |
| **Matching Engine Loop** | **Sub-microsecond latency** | Deterministic Go single-symbol event loop |
| **Quantitative Signal** | **Cont-Kukanov-Stoikov OFI** | Rolling-window ratio accumulator (`>= 3.0x` skew flags) |
| **Transport Protocol** | **Shared WebSockets** | Unified protocol for Learning Lab & Live Pulse |
| **Live Market Data** | **Alpaca IEX + Finnhub backup** | Real-time trade & quote feeds |
| **AI Guardrail Principle** | **Zero Raw-Feed Reasoning** | LLM strictly explains pre-computed structured evidence |

---

## 🛠️ Tech Stack & Badges

- **Backend & Engine**: `Go`, `WebSockets`, `Cont-Kukanov-Stoikov OFI`, `go test`
- **Frontend & UI**: `React`, `TypeScript`, `TailwindCSS`
- **Cloud & Edge AI**: `Cloudflare Workers`, `Cloudflare Durable Objects`, `Cloudflare Workers AI`, `Vercel / Cloudflare Pages`
- **Market Data**: `Alpaca IEX API`, `Finnhub API`

---

## 🔗 Repository & Deployment

- **GitHub Repository**: [https://github.com/ladsad/depthwise](https://github.com/ladsad/depthwise)
- **Local Run**: `cd engine && go run ./cmd/server` (`:8080`) + `cd frontend && npm run dev` (`:5173`).
