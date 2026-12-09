import content_0 from '../content/projects/churn-hte-causal-ml.md?raw';
import content_1 from '../content/projects/codewhisper.md?raw';
import content_2 from '../content/projects/microsegnet-optimizer.md?raw';
import content_3 from '../content/projects/attention-enhanced-rhn.md?raw';
import content_4 from '../content/projects/mustard-archives.md?raw';
import content_5 from '../content/projects/aws-sentiment-analysis.md?raw';
import content_6 from '../content/projects/artresgan.md?raw';
import content_7 from '../content/projects/muse-gan.md?raw';
import content_riskshield from '../content/projects/riskshield.md?raw';
import content_kestrel from '../content/projects/kestrel.md?raw';
import content_confoundr from '../content/projects/confoundr.md?raw';
import content_pitwall from '../content/projects/pitwall.md?raw';
import content_finflow from '../content/projects/finflow.md?raw';
import content_hackerrank_orchestrate from '../content/projects/hackerrank-orchestrate.md?raw';
import content_bolo_hisaab from '../content/projects/bolo-hisaab.md?raw';
import content_syncdocs from '../content/projects/syncdocs.md?raw';
import content_omnisync from '../content/projects/omnisync.md?raw';
import content_streamflow from '../content/projects/streamflow.md?raw';
import content_depthwise from '../content/projects/depthwise.md?raw';
import content_op06 from '../content/projects/op06-triage.md?raw';
import content_hackerrank_oct26 from '../content/projects/hackerrank-orchestrate-oct26.md?raw';
import content_hackerrank_sep26 from '../content/projects/hackerrank-orchestrate-sep26.md?raw';
import content_shannon_agy from '../content/projects/shannon-agy.md?raw';
import content_fin_mae from '../content/projects/fin-mae.md?raw';
import content_turn_detector from '../content/projects/turn-detector.md?raw';

export const projects = [
  {
    name: "Bolo Hisaab (बोलो हिसाब)",
    link: "https://github.com/ladsad/Bolo-Hisaab",
    category: "Multilingual Voice AI & PWA",
    highlights: [
      "Zero-key voice-first salary, leave & advance PWA (FastAPI, Web Speech API, SpeechSynthesis) built for India Runs on Voice (Nov 2026)",
      "Deterministic Hinglish/Marathi/Devanagari NLU parser achieving 64/64 (100.0%) benchmark accuracy with Indian number idioms",
      "8-state dialog machine, pure payroll carry-forward engine, 4-language voice notes, and 94/94 passing Pytest tests (~85% cov)"
    ],
    content: content_bolo_hisaab,
  },
  {
    name: "FinFlow",
    link: "https://github.com/ladsad/FinFlow",
    category: "Distributed Systems & FinTech",
    highlights: [
      "Event-driven Java 21 / Spring Boot 3.3.2 payment platform over Kafka KRaft with Transactional Outbox (FOR UPDATE SKIP LOCKED) & Flyway",
      "Kafka .DLT poison-pill isolation (AckMode.RECORD) + k6 verified 806.80 req/s (246k reqs, 0.40% error rate, 1.41 ms p50, 0 PENDING outbox)",
      "OpenTelemetry / Jaeger tracing, ELK logging (-40% MTTR), K8s manifests, and Testcontainers fault-injection (>=80% JaCoCo gate)"
    ],
    content: content_finflow,
  },
  {
    name: "RiskShield",
    link: "https://github.com/ladsad/RiskShield",
    category: "Stream Processing & ML Infrastructure",
    highlights: [
      "High-throughput, event-driven fraud detection platform in Go and Python across 4 microservices via Redpanda",
      "Dual-path ML scoring: Cloudflare Workers AI with local scikit-learn IsolationForest fallback (<5ms latency)",
      "Sliding-window velocity & Haversine geo-distance enrichment with Redis, configurable rules, and PostgreSQL ledger"
    ],
    content: content_riskshield,
  },
  {
    name: "Kestrel",
    link: "https://github.com/ladsad/kestrel",
    category: "Distributed Systems & Storage Engines",
    highlights: [
      "Distributed, fault-tolerant key-value store built in Go with a RESP2 TCP server compatible with redis-cli",
      "Strict AOF durability (always/everysec/no) and background snapshotting (367k writes replayed in ~318ms)",
      "Raft consensus leader failover in ~1.5s (VSR ~1.1s) and horizontal sharding via consistent hashing proxy"
    ],
    content: content_kestrel,
  },
  {
    name: "SyncDocs",
    link: "https://github.com/ladsad/SyncDocs",
    category: "Zero-Knowledge E2EE & Collaboration",
    highlights: [
      "Zero-knowledge E2EE real-time collaborative editor (Next.js 15, Yjs CRDTs, Web Crypto API, Supabase Realtime)",
      "AES-256-GCM document keys, ECDH P-256 key wrapping, PBKDF2-SHA256 (600k iters), and URL-fragment invite secrets",
      "Multi-surface Rich Text (Tiptap), Markdown + KaTeX, and client-side LaTeX PDF compilation (pdf-lib); 5/5 Node smoke tests pass"
    ],
    content: content_syncdocs,
  },
  {
    name: "OmniSync",
    link: "https://github.com/ladsad/OmniSync",
    category: "Enterprise SaaS Integration",
    highlights: [
      "Dual-runtime SaaS integration framework in Java 17 & Python 3.10+ (Jira, HubSpot) with pluggable OAuth2 lifecycle auth",
      "Exponential backoff with full jitter, HTTP 429 Retry-After adherence, and 3-state Circuit Breaker resilience",
      "Jackson token-level streaming (~1.5x speedup, >70% GC reduction) and Python O(1)-memory generators (+44% throughput); 95%+ cov"
    ],
    content: content_omnisync,
  },
  {
    name: "StreamFlow",
    link: "https://github.com/ladsad/StreamFlow",
    category: "Concurrency & Pipeline Engines",
    highlights: [
      "Zero-runtime-dependency TypeScript (Node.js 20+) REST orchestration & declarative SchemaMapper engine",
      "Binary max-heap priority worker pool with backpressure, AbortSignal cancellation, and equal-jitter Retry-After handling",
      "Benchmarked 7.35x speedup (+635.43% throughput: 34.49 -> 253.65 req/s, -86.4% duration) across 57 passing Vitest tests"
    ],
    content: content_streamflow,
  },
  {
    name: "Depthwise",
    link: "https://github.com/ladsad/depthwise",
    category: "Quant Systems & Real-Time UI",
    highlights: [
      "Dual-mode market microstructure platform: Learning Lab simulations & Live Pulse (Alpaca IEX / Finnhub) over WebSockets",
      "Deterministic Go FIFO matching engine (sub-microsecond loop) + Cont-Kukanov-Stoikov OFI signal HUD & Bookmap heatmap",
      "Evidence-first Cloudflare Workers AI explainer (never raw-feed reasoning) hosted on Cloudflare Durable Objects & Vercel"
    ],
    content: content_depthwise,
  },
  {
    name: "Confoundr",
    link: "https://github.com/ladsad/confoundr",
    category: "Causal Inference & ML Diagnostics",
    highlights: [
      "Causal validity linter for ML pipelines evaluating target leakage, unmeasured confounding, and positivity",
      "Scalable, multi-tenant diagnostic platform built with FastAPI, Redis job queue, and sandboxed Docker workers",
      "LLM-powered explainer layer (Groq / LLaMA 3.1) providing plain-language causal violation triage and fixes"
    ],
    content: content_confoundr,
  },
  {
    name: "Pitwall: F1 Race Prediction Platform",
    link: "https://github.com/ladsad/pitwall",
    liveLink: "https://pitwall-f1-six.vercel.app/",
    category: "Big Data Engineering & Deep Learning",
    highlights: [
      "End-to-end Medallion data lakehouse (Bronze/Silver/Gold Parquet) in PySpark ingesting 200 Hz telemetry",
      "1D PatchTST-style Masked Autoencoder (MAE) in PyTorch achieving 0.996 top-3 prediction accuracy over 199 epochs",
      "Live Next.js dashboard on Vercel backed by Supabase with client-side caching and dynamic occlusion sensitivity"
    ],
    content: content_pitwall,
  },
  {
    name: "OP-06: Triage the Inbox",
    link: "https://github.com/ladsad/deployment.inc-OP-06",
    category: "Production NLP & API Safety",
    highlights: [
      "Four-layer FastAPI support triage service (POST /triage) passing all 6 ABCD benchmark qualification bars",
      "TF-IDF + Action State Tracking fast path (0.6391 intent acc, 0.6926 action acc) with 1.27 ms p95 latency at $0.00 cost",
      "Unicode/RTL adversarial boundary (100% hostile schema validity), Groq budget router, and 6-feature Platt calibration (0.6890)"
    ],
    content: content_op06,
  },
  {
    name: "HackerRank Orchestrate: Ghost Data Deletion-Audit Agent",
    link: "https://www.hackerrank.com/contests/hackerrank-orchestrate-october26/challenges/ghost-data-still-exists",
    category: "Hybrid Neural-Symbolic AI",
    highlights: [
      "Hybrid neural-symbolic GDPR erasure audit agent combining Gemini 3.8 Flash perception with temporal graph planning",
      "Bidirectional IdentityGraph & EvidenceManager across 94 artifacts (24 SQLite dumps, logs, manifests, 15 PDF/PNG scans)",
      "100.0% (32/32) sample exact match (1.0000 composite) and 518 eval cases in ~5.2s with 0 invariant violations ($0.0657 cost)"
    ],
    content: content_hackerrank_oct26,
  },
  {
    name: "HackerRank Orchestrate: AI Financial Affordability Agent",
    link: "https://github.com/ladsad/hackerrank-orchestra",
    category: "Agentic AI & Financial Forecasting",
    highlights: [
      "Multimodal financial affordability agent securing Top 150 globally in HackerRank Orchestrate (Sept 2026)",
      "Deterministic multi-currency cashflow forecasting protecting essential expenses and minimum balance floors",
      "Gemini 3.8 Flash OCR extraction + Gemini 3.1 Pro grounded explanations with persistent cache across 275 requests (0 hallucinations)"
    ],
    content: content_hackerrank_sep26,
  },
  {
    name: "HackerRank Orchestrate: Message Notification Router",
    link: "https://github.com/ladsad/hackerrank-orchestra",
    category: "Agentic AI & Multimodal Systems",
    highlights: [
      "Multimodal AI routing pipeline in Python classifying WhatsApp streams into notify/digest/mute with 93.3% accuracy",
      "Top 200 global placement in HackerRank Orchestrate Hackathon with Cloudflare Workers AI (LLaMA 3.1 8B)",
      "Deterministic prompt injection defense with XML tags and regex scam/phishing safety backstops"
    ],
    content: content_hackerrank_orchestrate,
  },
  {
    name: "Shannon (agy Headless Backend)",
    link: "https://github.com/ladsad/shannon",
    category: "AI Security & Agent Tooling",
    highlights: [
      "Headless Antigravity CLI (agy) execution backend for Keygraph's Shannon autonomous AI pentester inside Docker",
      "In-process Streamable HTTP MCP loopback bridge (Bearer token + TypeBox) and stdin NDJSON streaming bypassing E2BIG limits",
      "Integrated across all 6 Shannon AI entrypoints with parallel Temporal session isolation and ./shannon agy-login OAuth flow"
    ],
    content: content_shannon_agy,
  },
  {
    name: "Fin-MAE: Financial Masked Autoencoder",
    link: null,
    category: "Quantitative Deep Learning",
    highlights: [
      "Self-supervised Vision Transformer (ViT) pre-trained with 75% patch-masked MAE objective on 2D financial chart images",
      "Transforms 10+ years of 15-min S&P 500 OHLCV bars into stacked Gramian Angular Fields (GAF) and Wavelet Spectrograms",
      "Walk-forward CV benchmarking for 4-hour directional forecasting & volatility regimes vs. LSTM, GRU, PatchTST, and ResNet-50"
    ],
    content: content_fin_mae,
  },
  {
    name: "Turn Detector: Hinglish Voice AI",
    link: null,
    category: "Audio ML & Speech Systems",
    highlights: [
      "Lightweight PyTorch audio-based end-of-utterance turn-detection model optimized for Hinglish code-switched voice AI",
      "Curated custom hand-sourced Hinglish evaluation set (hinglish_data/) with reproducible YAML training/eval pipeline",
      "Interactive Gradio live testing demo (demo/app.py) for real-time Hinglish endpointing validation"
    ],
    content: content_turn_detector,
  },
  {
    name: "Churn HTE: Causal ML",
    link: "https://github.com/ladsad/churn-hte",
    category: "Causal ML & Production AI",
    highlights: ["Beyond simple churn prediction: Identifies *who* to target using Heterogeneous Treatment Effects (HTE)","Implements Doubly Robust Estimation and Causal Forests for unbiased causal inference","Productionized FastAPI endpoint with real-time recommendations, driving a 24% relative churn reduction in A/B tests."],
    content: content_0,
  },
  {
    name: "CodeWhisper",
    link: "https://github.com/ladsad/codewhisper",
    category: "Developer Tools & AI",
    highlights: ["Full-stack Agentic AI coding assistant integrating a fine-tuned CodeT5+ LLM with a highly responsive web interface and FastAPI backend","Deployed the service via CI/CD pipelines on AWS, improving developer productivity and documentation acceptance by +12%","Fine-tuned CodeT5-small on CodeXGLUE (Python/Java) using QLoRA for efficient model training"],
    content: content_1,
  },
  {
    name: "Mustard Archives",
    link: "https://github.com/ladsad/Mustard-Archives",
    category: "Full Stack Consultancy Platform",
    highlights: ["Developed a centralized consultancy platform connecting clients with skilled professionals","Implemented a robust MySQL database to streamline service delivery and reduce data redundancy","Built a responsive React frontend and Express/Node.js backend for efficient project management"],
    content: content_4,
  },
  {
    name: "MicroSegNet Optimizer",
    link: "https://github.com/ladsad/Modified-MicroSegNet",
    category: "ML Pipeline Engineering",
    highlights: ["Built automated ML training pipelines with hyperparameter tuning, reducing model training time by 40%","Engineered validation and cross-validation systems using TensorFlow and advanced statistics for model integrity"],
    content: content_2,
  },
  {
    name: "Attention-Enhanced RHN",
    link: "https://github.com/ladsad/Integrating-Attention-mechanisms-into-Recurrent-Highway-Networks-with-Grouped-Auxiliary-Memory",
    category: "NLP Architectures",
    highlights: ["Improved sequence modeling by integrating attention mechanisms into RHNs, tested on Penn TreeBank data","Designed global auxiliary memory for effective retention of contextual info—boosting NLP model performance","Working Paper: Integrating Attention mechanisms into Recurrent Highway Networks with Grouped Auxiliary Memory"],
    content: content_3,
  },
  {
    name: "AWS Sentiment Analysis",
    link: "https://github.com/ladsad/AWS-SentimentAnalysisRedit-Frontend",
    category: "Cloud AI Architecture",
    highlights: ["Architected scalable cloud-native NLP solutions leveraging AWS Lambda, EC2, and API Gateway","Designed RESTful APIs and data communication strategies for seamless client-server interaction","Utilized AWS Comprehend for text classification and analytics, S3 for robust cloud data warehousing"],
    content: content_5,
  },
  {
    name: "ArtResGAN",
    link: "https://github.com/ladsad/ArtResGAN",
    category: "Vision & GAN Systems",
    highlights: ["Engineered hybrid U-Net plus ResNet GAN architectures for restoring art images (WikiArt dataset)","Achieved high-fidelity results via adversarial, content, and style loss optimization","Working Paper: ArtResGAN: A GAN-Based Approach for Image Restoration and Style Preservation"],
    content: content_6,
  },
  {
    name: "MUSE-GAN",
    link: "https://github.com/ladsad/MUSE-GAN",
    category: "Satellite Imagery Super Resolution",
    highlights: ["Multi-View Modified GAN architecture for satellite imagery super resolution","Integrates temporal data and structural priors for high-quality results","Trained on WorldStrat dataset"],
    content: content_7,
  },
];
