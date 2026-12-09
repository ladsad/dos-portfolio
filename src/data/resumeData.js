export const resumeData = {
  "header": {
    "name": "Shaurya Kumar",
    "location": "New Delhi, India",
    "email": "emailofshauryak@gmail.com",
    "phone": "+91 9971153775",
    "linkedin": "https://www.linkedin.com/in/shaurya-kumar-22262b236",
    "github": "https://github.com/ladsad",
    "leetcode": "https://leetcode.com/u/shaurya23july/"
  },
  "education": [
    {
      "institution": "Vellore Institute of Technology (VIT), Chennai",
      "degree": "B.Tech. Computer Science (Artificial Intelligence & Machine Learning)",
      "dates": "Sept 2022 – July 2026",
      "details": [
        "CGPA: 8.93 / 10.0 (Graduated July 2026 | Zero Academic Backlogs)",
        "Coursework: Operating Systems, DSA, OOP (C++/Java/C#), Computer Architecture, Computer Networks, Distributed Systems, Database Systems, Software Engineering, Statistics, Machine/Deep Learning, NLP"
      ]
    }
  ],
  "experience": [
    {
      "role": "Data Engineer Intern",
      "company": "Data Mavericks",
      "dates": "Feb 2026 – May 2026",
      "points": [
        "Designed and implemented scalable ETL/ELT pipelines across heterogeneous OLTP sources using AWS Glue and Kinesis; integrated CDC streams, SCD Type 1/2 dimensional models, and schema validation into Snowflake, maintaining SLA adherence above 98% with full audit lineage.",
        "Operated and optimized internal data warehouse environments through clustering key tuning, materialized view strategies, and query plan analysis — improving analytical query performance by up to 50% and reducing compute costs.",
        "Re-architected an LLM-powered NL-to-SQL analytics accelerator (AWS Bedrock, Secrets Manager, Redis, Layered Lambda Architecture) serving enterprise Snowflake warehouses; slashed cold-start latency by ~40% and eliminated credential rotation incidents."
      ]
    },
    {
      "role": "Computer Vision & Data Engineering Intern",
      "company": "Bidaal",
      "dates": "June 2025 – July 2025",
      "points": [
        "Deployed YOLO-based safety detection pipeline on construction site edge devices via NVIDIA DeepStream; monitored PPE compliance across multiple sites, reducing manual safety inspections by 60%.",
        "Designed and operated event-driven streaming data pipelines for real-time ML inference workloads; implemented automated data quality validation frameworks, reducing bad-data incidents by ~80% and raising downstream model accuracy by 6pp.",
        "Optimized edge inference latency (25% reduction) and edge scalability (40% improvement) through model quantization, batching, and distributed stream processing."
      ]
    },
    {
      "role": "Software Engineer Intern (Data Infrastructure)",
      "company": "eMudhra",
      "dates": "June 2024 – July 2024",
      "points": [
        "Engineered batch ETL workflows and RESTful data services (Java Servlets, Apache Tomcat, MySQL clustering); elevated analytics throughput by 10–100× for enterprise reporting workloads.",
        "Restructured relational warehouse schemas and rewrote SQL query execution plans, reducing average query latency by 30% and enabling real-time self-service analytics for 50+ cross-functional business stakeholders."
      ]
    }
  ],
  "projects": [
    {
      "name": "Bolo Hisaab (बोलो हिसाब): Voice-First Payroll & Ledger Assistant",
      "link": "https://github.com/ladsad/Bolo-Hisaab",
      "type": "Multilingual Voice AI / PWA",
      "points": [
        "Architected a zero-key, voice-first salary, leave, and advance tracking PWA (FastAPI, Pydantic, Web Speech API, SpeechSynthesis) with optional Wispr Flow STT and LLM extraction fallback while keeping payroll math strictly deterministic",
        "Engineered a deterministic multilingual NLU parser supporting Devanagari-to-Roman transliteration, Hinglish/Marathi ASR mishearings, Indian fractional number idioms (dedh, dhai, sawa, paune), and fuzzy staff disambiguation — 64/64 (100.0%) benchmark accuracy",
        "Built an 8-state dialog machine, pure carry-forward payroll engine, 4-language worker voice notes (Hindi/Marathi/Punjabi/English), and SQLiteStore/ClientStore dual backends backed by 94/94 passing Pytest tests (~85% coverage)"
      ]
    },
    {
      "name": "FinFlow: Distributed Payment Processing System",
      "link": "https://github.com/ladsad/FinFlow",
      "type": "Distributed Systems & FinTech",
      "points": [
        "Architected an event-driven transaction processing engine in Java 21 & Spring Boot 3.3.2 over Apache Kafka (KRaft), eliminating Postgres/Kafka dual-write bugs via Transactional Outbox (FOR UPDATE SKIP LOCKED) and Flyway schema migrations",
        "Built ledger validation, sliding-window rate limiting (>5 tx/60s), and Kafka .DLT poison-pill isolation (AckMode.RECORD), sustaining 806.80 req/s across 246k k6 requests (0.40% error rate, 1.41 ms p50, 245,653 outbox events drained)",
        "Integrated OpenTelemetry/Jaeger distributed tracing, ELK centralized logging (-40% MTTR), Kubernetes manifests, and Testcontainers fault-injection suites (>=80% JaCoCo gate)"
      ]
    },
    {
      "name": "RiskShield: Real-Time Fraud Detection Platform",
      "link": "https://github.com/ladsad/RiskShield",
      "type": "Stream Processing & ML Infrastructure",
      "points": [
        "Architected an event-driven fraud detection platform in Go and Python across four microservices processing streams end-to-end via Redpanda",
        "Engineered dual-path ML scoring: primary Cloudflare Workers AI with local scikit-learn IsolationForest circuit breaker fallback (<5ms latency)",
        "Built sliding-window velocity & Haversine geo-distance enrichment with Redis and configurable rules engine with PostgreSQL audit ledger"
      ]
    },
    {
      "name": "Kestrel: Distributed Key-Value Store",
      "link": "https://github.com/ladsad/kestrel",
      "type": "Distributed Systems & Storage Engines",
      "points": [
        "Built a distributed, fault-tolerant key-value store from scratch in Go, implementing a RESP2 TCP server compatible with redis-cli",
        "Engineered strict AOF durability (always/everysec/no) and background snapshotting, replaying 367,000 writes in ~318ms with zero data loss",
        "Implemented Raft consensus for leader election (~1.5s failover) and consistent hashing proxy for horizontal sharding"
      ]
    },
    {
      "name": "SyncDocs: Zero-Knowledge E2EE Collaborative Editor",
      "link": "https://github.com/ladsad/SyncDocs",
      "type": "Zero-Knowledge Security & Collaboration",
      "points": [
        "Built a zero-knowledge, end-to-end encrypted real-time collaborative editor (Next.js 15, Yjs CRDTs, Web Crypto API, Supabase Realtime) supporting Rich Text (Tiptap), Markdown + KaTeX, and LaTeX (pdf-lib)",
        "Implemented per-document AES-256-GCM encryption, ECDH P-256 collaborator key wrapping, PBKDF2-SHA256 (600,000 iterations), and URL-fragment invite secrets over encrypted SupabaseYjsProvider sync handshakes",
        "Verified via 5/5 passing Node smoke tests covering AES-256-GCM round-trips, wrong-key rejection, ECDH/PBKDF2 wrapping, encrypted Yjs convergence, and Tier 1 LaTeX-to-PDF compilation"
      ]
    },
    {
      "name": "OmniSync: Dual-Runtime SaaS Integration Framework",
      "link": "https://github.com/ladsad/OmniSync",
      "type": "Enterprise SaaS Integration",
      "points": [
        "Architected a dual-runtime SaaS integration framework in Java 17 & Python 3.10+ (Jira, HubSpot connectors) with pluggable OAuth2 refresh-token lifecycle management and unified pagination iterables",
        "Implemented enterprise resilience featuring exponential backoff with full jitter, native HTTP 429 Retry-After adherence, and a 3-state Circuit Breaker",
        "Optimized JSON pipelines with Jackson token-level streaming (~1.5x speedup, >70% GC allocation reduction) and Python O(1)-memory lazy generators (+44% throughput) at 95%+ test coverage"
      ]
    },
    {
      "name": "StreamFlow: Concurrent REST & Data Mapping Engine",
      "link": "https://github.com/ladsad/StreamFlow",
      "type": "Concurrency & Data Pipelines",
      "points": [
        "Architected a zero-runtime-dependency TypeScript (Node.js 20+) REST orchestration and declarative SchemaMapper engine using native node:http, fetch, and event primitives",
        "Engineered a bounded binary max-heap priority worker pool with FIFO tie-breaking, maxQueueSize backpressure, cooperative AbortSignal cancellation, and equal-jitter Retry-After retries",
        "Achieved 7.35x speedup (+635.43% throughput: 34.49 -> 253.65 req/sec, -86.4% duration) in load benchmarks across 57 passing Vitest unit and integration tests"
      ]
    },
    {
      "name": "Depthwise: Market Microstructure Learning Platform",
      "link": "https://github.com/ladsad/depthwise",
      "type": "Quant Systems & Real-Time UI",
      "points": [
        "Architected a dual-mode market microstructure platform in Go and React/TypeScript over shared WebSockets connecting synthetic Learning Lab simulations with Live Pulse feeds (Alpaca IEX, Finnhub)",
        "Built a deterministic FIFO order-matching engine, Cont-Kukanov-Stoikov Order Flow Imbalance (OFI) signal HUD, interactive tick stepper, and Bookmap-style depth waterfall heatmap",
        "Designed an evidence-first Cloudflare Workers AI explainer on Cloudflare Workers + Durable Objects so the LLM strictly explains pre-computed deterministic signals"
      ]
    },
    {
      "name": "OP-06: Triage the Inbox",
      "link": "https://github.com/ladsad/deployment.inc-OP-06",
      "type": "Production NLP & API Safety",
      "points": [
        "Built a four-layer FastAPI conversation triage service (POST /triage) passing all 6 ABCD benchmark qualification bars simultaneously",
        "Combined Unicode/RTL adversarial sanitization (100.00% hostile schema validity) with a TF-IDF + Action State Tracking fast path (0.6391 intent acc, 0.6926 action acc, 1.27 ms p95, $0.00 cost)",
        "Added a Groq budget router with instant quota failover and 6-feature Platt scaling confidence calibration (0.6890 top-70% error ratio)"
      ]
    },
    {
      "name": "HackerRank Orchestrate: Ghost Data Deletion-Audit Agent",
      "link": "https://www.hackerrank.com/contests/hackerrank-orchestrate-october26/challenges/ghost-data-still-exists",
      "type": "Hybrid Neural-Symbolic AI",
      "points": [
        "Architected a hybrid neural-symbolic GDPR privacy deletion-audit agent combining Gemini 3.8 Flash multilingual perception (XML sandboxed) with deterministic temporal graph planning",
        "Built a bidirectional IdentityGraph & unified EvidenceManager ingesting 94 artifacts (24 SQLite dumps, trace-correlated logs, manifests, 15 PDF/PNG scans) using modulo-60 worker cadence matching",
        "Achieved 100.0% (32/32) sample exact match (1.0000 composite) and executed all 518 cases with 0 invariant violations in ~5.2s (~10ms/case) at $0.0657 total LLM cost"
      ]
    },
    {
      "name": "HackerRank Orchestrate: AI Financial Affordability Agent",
      "link": "https://github.com/ladsad/hackerrank-orchestra",
      "type": "Agentic AI & Financial Forecasting",
      "points": [
        "Architected a multimodal AI financial agent in Python to evaluate purchase affordability across recurring commitments and multi-currency rates, securing Top 150 globally (Sept 2026)",
        "Engineered a deterministic cashflow forecasting engine enforcing minimum balance floors across full, partial, installment, and wait plans",
        "Integrated Gemini 3.8 Flash (OCR/reconciliation) and Gemini 3.1 Pro (grounded explanations) with persistent caching across 275 requests with zero hallucinations"
      ]
    },
    {
      "name": "HackerRank Orchestrate: Message Notification Router",
      "link": "https://github.com/ladsad/hackerrank-orchestra",
      "type": "Agentic AI & Multimodal Systems",
      "points": [
        "Architected multimodal AI message routing pipeline in Python to classify WhatsApp streams into notify/digest/mute with 93.3% accuracy",
        "Secured Top 200 finish globally using Cloudflare Workers AI (LLaMA 3.1 8B) with Tesseract OCR and FFmpeg transcription",
        "Implemented XML prompt encapsulation and deterministic post-LLM regex scam backstops preventing prompt injection attacks"
      ]
    },
    {
      "name": "Shannon (agy Headless Backend)",
      "link": "https://github.com/ladsad/shannon",
      "type": "AI Security & Agent Tooling",
      "points": [
        "Adapted Keygraph's Shannon autonomous AI web/API pentester to execute locally in Docker via headless Antigravity CLI (agy) without paid Anthropic/OpenAI keys",
        "Built an in-process Streamable HTTP loopback MCP tool bridge (Bearer token + TypeBox validation) and stdin NDJSON streaming avoiding Linux E2BIG limits on 50KB–150KB+ prompts",
        "Integrated across all 6 AI entrypoints with parallel Temporal session isolation and persistent ./shannon agy-login OAuth mounting"
      ]
    },
    {
      "name": "Confoundr: Causal Validity Linter & Diagnostic Platform",
      "link": "https://github.com/ladsad/confoundr",
      "type": "Causal Inference & ML Diagnostics",
      "points": [
        "Architected an open-source Python library for causal validity linting (target leakage, unmeasured confounding, positivity violations)",
        "Engineered a scalable multi-tenant platform with FastAPI, Redis-backed job queue, and sandboxed Docker worker execution",
        "Integrated an LLM-powered explainer layer (Groq / LLaMA 3.1) to translate statistical failures into plain-language triage and fixes"
      ]
    },
    {
      "name": "Pitwall: F1 Race Prediction Analytics Platform",
      "link": "https://github.com/ladsad/pitwall",
      "type": "Big Data Engineering & Deep Learning",
      "points": [
        "Architected Medallion data lakehouse (Bronze/Silver/Gold Parquet) using PySpark over 16GB telemetry dataset across 70+ seasons",
        "Pre-trained 1D PatchTST-style Masked Autoencoder (MAE) in PyTorch achieving 0.996 top-3 accuracy over 199 epochs",
        "Deployed Next.js dashboard on Vercel backed by Supabase PostgreSQL with client-side caching and dynamic occlusion sensitivity"
      ]
    },
    {
      "name": "Fin-MAE: Financial Masked Autoencoder",
      "link": null,
      "type": "Quantitative Deep Learning",
      "points": [
        "Designed a self-supervised Vision Transformer (ViT) pre-trained with a 75% patch-masked MAE objective on 2D financial chart images (Gramian Angular Fields + Wavelet Spectrograms)",
        "Built a multi-channel rolling-window transformation pipeline over 10+ years of 15-minute OHLCV bars for all S&P 500 components",
        "Evaluated downstream 4-hour directional forecasting and volatility regime tasks via walk-forward cross-validation against LSTM, GRU, PatchTST, and ResNet-50"
      ]
    },
    {
      "name": "Turn Detector: Hinglish Voice AI",
      "link": null,
      "type": "Audio ML & Speech Systems",
      "points": [
        "Developed a lightweight PyTorch audio-based end-of-utterance turn-detection model tailored for Hinglish (Hindi-English code-switched) voice AI",
        "Curated a custom hand-sourced Hinglish evaluation benchmark (hinglish_data/) with reproducible YAML-configured training and evaluation scripts",
        "Deployed an interactive Gradio demo (demo/app.py) for real-time audio turn-completion testing"
      ]
    },
    {
      "name": "Churn HTE: Causal Inference System",
      "link": "https://github.com/ladsad/churn-hte",
      "type": "Machine Learning / Data Science",
      "points": [
        "Architected a causal inference system using Causal Forests and Doubly Robust Estimation to target persuadable customers effectively",
        "Developed a FastAPI production service for real-time intervention scoring, achieving ~24% relative churn reduction in simulations",
        "Implemented complex causal estimators (EconML) to identify Heterogeneous Treatment Effects (CATE) across customer segments"
      ]
    },
    {
      "name": "CodeWhisper: Intelligent Documentation Tool",
      "link": "https://github.com/ladsad/codewhisper",
      "type": "Developer Tools",
      "points": [
        "Developed an AI-powered tool for auto-generating documentation and code quality analysis using CodeT5+ and QLoRA",
        "Built a VS Code extension for seamless IDE integration and a FastAPI/Streamlit backend for metrics visualization",
        "Achieved 36.65 BLEU and 62.17 ROUGE-L scores by fine-tuning CodeT5-small on CodeXGLUE dataset"
      ]
    },
    {
      "name": "Mustard Archives: Distributed Analytics Data Platform",
      "link": "https://github.com/ladsad/Mustard-Archives",
      "type": "Big Data / Data Lake",
      "points": [
        "Built a scalable data lake platform on Amazon S3 with a PySpark / SparkSQL processing layer",
        "Migrated 100M+ session records from Pandas to Apache Spark using broadcast joins and Parquet partitioning, reducing query latency 2.1× and storage 4× (3.2 GB CSV → 0.8 GB Parquet)",
        "Orchestrated end-to-end ETL pipelines with Apache Airflow including automated data quality checks and Kimball-style star schema data marts"
      ]
    },
    {
      "name": "AWS Sentiment Analysis Platform",
      "link": "https://github.com/ladsad/AWS-SentimentAnalysisRedit-Frontend",
      "type": "Cloud Architecture",
      "points": [
        "Developed cloud-based sentiment analysis system using AWS services including Lambda, API Gateway, and EC2 for scalable deployment",
        "Designed and implemented RESTful APIs using Amazon API Gateway to facilitate seamless communication between frontend and backend services",
        "Utilized AWS Comprehend for NLP processing and S3 for data storage, demonstrating proficiency with cloud platforms and distributed systems"
      ]
    },
    {
      "name": "MicroSegNet Optimizer: ML Training and Automation",
      "link": "https://github.com/ladsad/Modified-MicroSegNet",
      "type": "Machine Learning Infrastructure",
      "points": [
        "Built automated ML training pipelines with hyperparameter optimization, reducing training time by 40%",
        "Implemented data validation and cross-validation frameworks using TensorFlow and statistical analysis",
        "Deployed scalable model inference infrastructure with performance monitoring and quality assurance"
      ]
    },
    {
      "name": "Attention-Enhanced Recurrent Highway Networks",
      "link": "https://github.com/ladsad/Integrating-Attention-mechanisms-into-Recurrent-Highway-Networks-with-Grouped-Auxiliary-Memory",
      "type": "NLP",
      "points": [
        "Enhanced RHN model with attention mechanisms to improve long term dependency capture in sequence tasks, performed on the Penn TreeBank dataset",
        "Integrated grouped auxiliary memory for effective retention of contextual information in RNNs"
      ]
    },
    {
      "name": "ArtResGAN: Distributed Training for Art Restoration",
      "link": "https://github.com/ladsad/ArtResGAN",
      "type": "Computer Vision",
      "points": [
        "Implemented a hybrid U-Net+ResNet GAN model for restoring degraded artwork on WikiArt dataset",
        "Incorporated classical machine vision techniques to enhance texture and structural detail in restored images",
        "Achieved high fidelity restorations using adversarial, content and style loss functions"
      ]
    }
  ],
  "technicalSkills": {
    "programming": "Python, Java (8/17/21), Go, C/C++, C#, TypeScript, JavaScript, SQL, SparkSQL, PL/SQL, Bash",
    "backend": "FastAPI, Spring Boot 3, Java Servlets, Node.js, RESTful APIs, WebSockets, Yjs CRDT",
    "databases": "Snowflake (SnowPro Core), PostgreSQL, MySQL, SQLite, Redis, Supabase, Pinecone, DynamoDB",
    "toolsCloud": "AWS (Glue, Kinesis, Bedrock, Secrets Manager, Lambda, S3, EC2, MSK), Cloudflare Workers / Durable Objects, Docker, Kubernetes, Terraform, Flyway, Testcontainers, k6, OpenTelemetry, Jaeger, ELK Stack, Prometheus, Grafana, CI/CD",
    "frontend": "React, Next.js, TypeScript, HTML, CSS, PWA, Web Speech API, Streamlit, Gradio",
    "mlAi": "PyTorch, PySpark, TensorFlow, Scikit-Learn, LightGBM, HuggingFace Transformers, LangGraph, Gemini 3.1 Pro / 3.8 Flash, OpenAI API, RAG, QLoRA Fine-Tuning, YOLO, ViT / MAE, Causal Inference, Audio ML"
  },
  "awards": [
    "Certifications: SnowPro Core Certified (Snowflake, 2026), SPN Gen AI Foundation — Snowflake Partner Network",
    "Awards: Top 150 — HackerRank Orchestrate (Sept 2026), Top 200 — HackerRank Orchestrate (Aug 2026), Top 500 — Amazon ML Challenge (2025), First Place — NASSCOM Design Championships: Game Design (2018)",
    "Leadership: Microsoft Innovations Club — Member (2023–2025)"
  ]
};
