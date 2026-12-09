# StreamFlow: Concurrent REST & Data Mapping Engine

```
  ____  _                             _____ _               
 / ___|| |_ _ __ ___  __ _ _ __ ___  |  ___| | _____      __
 \___ \| __| '__/ _ \/ _` | '_ ` _ \ | |_  | |/ _ \ \ /\ / /
  ___) | |_| | |  __/ (_| | | | | | ||  _| | | (_) \ V  V / 
 |____/ \__|_|  \___|\__,_|_| |_| |_||_|   |_|\___/ \_/\_/  
```

> **Zero-runtime-dependency TypeScript orchestration engine delivering a 7.35x (+635%) throughput speedup via bounded priority worker pools and declarative JSON schema mapping.**

---

## 🎯 Overview & Problem Statement

Integrating data across heterogeneous REST APIs often runs into three bottlenecks: sequential async loops starving throughput, brittle glue scripts handling mismatched vendor JSON schemas, and unmanaged concurrency causing socket exhaustion or HTTP 429 failures.

**StreamFlow** solves all three in **TypeScript (Node.js 20+)** with **zero runtime dependencies**, relying strictly on native Node primitives (`node:http`, built-in `fetch`, `node:events`, and a custom binary max-heap). It pairs a bounded priority worker pool with resilient HTTP fetch workers and a declarative `SchemaMapper`.

---

## 🏗️ System Architecture & Data Flow

```
+-----------------------+     +------------------------------------------+
|     Data Sources      |     |   Bounded Priority Worker Pool           |
| MemorySource / REST   +---->|   - Binary Max-Heap + FIFO Tie-Break     |
+-----------------------+     |   - Backpressure (maxQueueSize)          |
                              |   - Cooperative AbortSignal Cancellation |
                              +--------------------+---------------------+
                                                   |
                                                   v
                              +------------------------------------------+
                              |   Resilient REST Fetch Workers           |
                              |   - Equal-Jitter Exponential Backoff     |
                              |   - RFC 2822 & Numeric Retry-After       |
                              |   - Configurable Timeout Gates           |
                              +--------------------+---------------------+
                                                   |
                                                   v
+-----------------------+     +------------------------------------------+
|   Destination Sinks   |<----+   Declarative SchemaMapper               |
| MemorySink / Streams  |     |   - Cached Selector Parsing              |
+-----------------------+     |   - Nested Paths & Wildcards (items[*])  |
                              |   - Composable Transform Pipelines       |
                              +------------------------------------------+
```

---

## ⚡ Key Features & Engineering Innovations

- **Zero Runtime Dependencies**: Built entirely on Node.js 18+/20+ native primitives—no external queue, HTTP, or transformation libraries required.
- **Bounded Priority Worker Pool**: Backed by a custom binary max-heap with stable FIFO tie-breaking, `maxQueueSize` backpressure controls, and cooperative `AbortSignal` cancellation to prevent socket exhaustion and event-loop starvation.
- **Declarative Schema Mapping (`SchemaMapper`)**: Compiles and caches JSON path selectors, resolving deeply nested objects, array indices, and wildcard collections (`items[*].id`) through composable `Transforms` without imperative glue code.
- **Resilient REST Execution**: Handles transient failures with equal-jitter exponential backoff, RFC 2822 / numeric HTTP 429 `Retry-After` compliance, and per-request timeout gates.
- **Built-In Load Harness & Docs**: Ships with an automated benchmarking harness (`npm run bench`) and contributor specifications (`architecture.md`, custom connector guides).

---

## 📊 Benchmark Metrics & Performance

Measured via `npm run bench` (80 concurrent requests, 8 workers vs. sequential baseline):

| Metric | Sequential Baseline | StreamFlow (8 Workers) | Improvement |
| :--- | :--- | :--- | :--- |
| **Duration (80 requests)** | `2,319.56 ms` | `315.40 ms` | **-86.4% time reduction** |
| **Request Throughput** | `34.49 req/sec` | `253.65 req/sec` | **+635.43% increase** |
| **Data Throughput** | `34.05 KB/sec` | `250.43 KB/sec` | **7.35x speedup** |
| **Automated Test Suite** | — | **57 Vitest Tests Passed** | Unit & integration verified |

---

## 🛠️ Tech Stack & Badges

- **Language & Runtime**: `TypeScript 5.0+`, `Node.js 20+`, `Zero Runtime Dependencies`
- **Concurrency & Networking**: `Binary Max-Heap Priority Queue`, `Worker Pool`, `Native Fetch / node:http`, `AbortSignal`
- **Data Transformation**: `Declarative SchemaMapper`, `Cached Path Selectors`, `Wildcard Extraction`
- **Testing & Benchmarking**: `Vitest (57 tests)`, `Built-in Load Benchmark Harness`

---

## 🔗 Repository & Deployment

- **GitHub Repository**: [https://github.com/ladsad/StreamFlow](https://github.com/ladsad/StreamFlow)
- **Commands**: `npm install && npm run build && npm test && npm run bench`
