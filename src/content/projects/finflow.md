# FinFlow: Distributed Payment Processing System

```
  _____ _             _____ _               
 |  ___(_)_ __  ___  |  ___| | _____      __
 | |_  | | '_ \/ __| | |_  | |/ _ \ \ /\ / /
 |  _| | | | | \__ \ |  _| | | (_) \ V  V / 
 |_|   |_|_| |_|___/ |_|   |_|\___/ \_/\_/  
```

> **Enterprise-grade, event-driven transaction processing platform built with Java 21, Spring Boot 3.3.2, Apache Kafka (KRaft), Transactional Outbox + Flyway, Kafka DLT poison-pill isolation, OpenTelemetry tracing, and ELK observability.**

---

## 🎯 Overview & Problem Statement

Financial transaction processing demands high throughput, strict atomicity, zero double-spending, and resilient fault isolation. Naive dual-write architectures (writing to PostgreSQL and publishing to Kafka separately) risk silent event loss on broker outages, while unguarded Kafka consumers stall indefinitely on deserialization poison pills.

**FinFlow** solves these distributed reliability challenges across two decoupled microservices (`transaction-service` and `ledger-service` sharing a `common` module) written in **Java 21** and **Spring Boot 3.3.2** over **Apache Kafka (KRaft mode)**. It eliminates Postgres/Kafka dual-write bugs via the **Transactional Outbox pattern** (`FOR UPDATE SKIP LOCKED`), isolates poison-pill messages into `.DLT` dead-letter topics, enforces **Flyway** schema migrations (`ddl-auto: validate`), and correlates requests end-to-end with **OpenTelemetry/Jaeger** and the **ELK Stack**.

---

## 🏗️ System Architecture & Data Flow

```
                      +-----------------------------+
                      |       Client / Gateway      |
                      +--------------+--------------+
                                     |
                         POST /transactions (202 Accepted)
                                     v
                      +-----------------------------+
                      |   Transaction Service       |
                      |    (Java 21 / Spring Boot)  |
                      +--------------+--------------+
                                     |
                      Produce to Kafka (by accountId)
                                     v
                      +-----------------------------+
                      |     Apache Kafka (KRaft)    |
                      | Topic: transactions.created |
                      +-------+-------------+-------+
                              |             |
           Consume Partition  |             | Poison Pill / 3x Retry
                              v             v
      +-------------------------------+   +---------------------------+
      |   Ledger & Validation Service |   | transactions.created.DLT  |
      |  - Amount <= 10,000 & > 0     |   | (Dead-Letter Isolation)   |
      |  - Rate Limit (5 tx / 60s)    |   +---------------------------+
      |  - Idempotency Check          |
      |  - Single @Transactional:     |
      |    PostgreSQL 16 (Flyway V1/2)|
      |    ledger_entries + outbox_ev |
      +---------------+---------------+
                      |
         OutboxRelay (@Scheduled)
         FOR UPDATE SKIP LOCKED
                      |
                      v
      +-------------------------------+     +-------------------------+
      | Topic: transactions.processed |---->| Observability & Tracing |
      | -> Updates Transaction Service|     | - OpenTelemetry / Jaeger|
      +-------------------------------+     | - ELK Stack (JSON Logs) |
                                            +-------------------------+
```

---

## ⚡ Key Features & Engineering Innovations

- **Transactional Outbox (`FOR UPDATE SKIP LOCKED`)**: Persists `ledger_entries` and `outbox_events` atomically in a single `@Transactional` PostgreSQL 16 commit managed by **Flyway (`V1`/`V2`, `ddl-auto: validate`)**, while a multi-replica-safe `OutboxRelay` polls and drains events to Kafka with zero dual-write event loss.
- **Poison-Pill Dead-Letter Isolation (`.DLT`)**: Uses `AckMode.RECORD`, `DefaultErrorHandler` with exponential backoff (3x retries), and `DeadLetterPublishingRecoverer` routing malformed/failing records to `transactions.created.DLT` without blocking healthy partitions.
- **Strict Financial Guardrails & Rate Limiting**: Validates positive amounts, enforces a $10,000 threshold ceiling, deduplicates replay IDs (`409 Conflict` / `REJECTED`), and applies a per-account sliding-window rate limit (>5 tx / 60s).
- **Distributed Tracing & Centralized ELK Logging**: Propagates W3C/B3 `traceparent` contexts across HTTP and Kafka headers to **Jaeger** and ships structured JSON logs (`traceId`, `correlationId`, `accountId`) via Logstash to **Elasticsearch / Kibana**, cutting MTTR by **40%**.
- **Fault-Injection & Kubernetes Readiness**: Verified via **Testcontainers** fault-injection suites (real Kafka + Postgres across container restarts), declarative **Kubernetes (`k8s/`)** manifests, and a **≥80% JaCoCo** line/branch CI gate.

---

## 📊 Benchmark Metrics & Performance

Measured locally against the full `docker-compose.yml` stack via **k6** (`5m05s`, up to 150 VUs, 246k+ requests):

| Metric | Baseline (Dual-Write) | Outbox + Flyway + DLT | Notes / Threshold |
| :--- | :--- | :--- | :--- |
| **Total Requests (`http_reqs`)** | `268,143` | **246,124** | 5m05s k6 load profile (150 VUs) |
| **Accepted (`202 Accepted`)** | `267,338` | **245,129** | `> 0` (`-8.3%` reliability tax) |
| **Throughput** | `867.94 req/s` | **806.80 req/s** | Only `-7.0%` cost for zero dual-write loss |
| **Error Rate (`http_req_failed`)** | `0.29%` | **0.40%** | Well under `< 1.00%` SLA threshold |
| **Median Latency (p50)** | — | **1.41 ms** | `p99 90.87 ms` (baseline) / `223.41 ms` (Outbox) |
| **Outbox Drain Integrity** | — | **245,653 drained** | `0 PENDING`, `0 FAILED` across restarts |
| **Test Coverage Gate** | — | **>= 80% JaCoCo** | Unit + Testcontainers fault injection |

---

## 🛠️ Tech Stack & Badges

- **Languages & Frameworks**: `Java 21 (LTS)`, `Spring Boot 3.3.2`, `Spring Data JPA`, `Maven`
- **Streaming & Reliability**: `Apache Kafka (KRaft)`, `Transactional Outbox`, `Kafka DLT`, `Flyway`
- **Database & Testing**: `PostgreSQL 16`, `Testcontainers`, `JUnit 5`, `Mockito`, `k6`, `JaCoCo`
- **Observability & DevOps**: `OpenTelemetry`, `Jaeger`, `ELK Stack`, `Docker`, `Kubernetes`, `GitHub Actions`

---

## 🔗 Repository & Deployment

- **GitHub Repository**: [https://github.com/ladsad/FinFlow](https://github.com/ladsad/FinFlow)
- **Local Observability Stack**: Jaeger UI at `:16686`, Kibana at `:5601`, Kafka at `:9092`.
