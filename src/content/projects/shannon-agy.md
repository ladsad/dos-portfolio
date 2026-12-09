# Shannon (`agy` Headless Backend): Autonomous AI Pentester Fork

```
  ____  _                                  __                    __ 
 / ___|| |__   __ _ _ __  _ __   ___  _ __ / /_ _  __ _ _   _    / /
 \___ \| '_ \ / _` | '_ \| '_ \ / _ \| '_ \| | _` |/ _` | | | |  | | 
  ___) | | | | (_| | | | | | | | (_) | | | | | (_| | (_| | |_| |  | | 
 |____/|_| |_|\__,_|_| |_|_| |_|\___/|_| |_|_|\__,_|\__, |\__, |  | | 
                                                    |___/ |___/  \_\
```

> **Headless Antigravity CLI (`agy`) execution backend for Keygraph's Shannon autonomous AI pentester — running full white-box exploit verification in Docker without paid Anthropic/OpenAI API keys.**

---

## 🎯 Overview & Problem Statement

**Shannon** (by Keygraph) is an autonomous AI penetration tester that analyzes source code, maps attack vectors, and executes live browser/CLI exploits to prove real vulnerabilities ("No exploit, no report"). Out of the box, however, Shannon requires paid Anthropic, OpenAI, or xAI API keys and embeds SDK-specific tool execution loops.

This fork adapts Shannon to execute every pipeline phase inside isolated worker containers via inline headless **Antigravity CLI (`agy`)** commands (`SHANNON_AI_MODEL=agy:<model-slug>`), supporting OAuth login (`./shannon agy-login`), Gemini API keys, or Google Cloud ADC while preserving Shannon's read-only `:ro` target mount and `shannon-net` Docker security sandbox.

---

## 🏗️ System Architecture & Data Flow

```
+------------------------------------------------------------------------+
| Shannon CLI & Temporal Orchestrator (./shannon start / agy-login)      |
+-----------------------------------+------------------------------------+
                                    |
                                    v
+------------------------------------------------------------------------+
| Docker Worker Container (pentest user, /app/repos/<name>:ro)           |
|                                                                        |
|  6 AI Entrypoints:                                                     |
|   - runPiPrompt (recon/vuln/exploit/report)                            |
|   - createPiStructuredGenerationPort (agy --json-schema)               |
|   - CapellaAgentExecutor & TaskFormationExecutor                       |
|   - validateCredentials (preflight) & runCyberAccessVerification       |
|                                                                        |
|       +---------------------------+   +-----------------------------+  |
|       | agy-runner.ts             |   | session-env.ts              |  |
|       | - stdin NDJSON streaming  |   | - Isolated HOME per session |  |
|       | - avoids E2BIG arg limits |   | - mcp_config.json           |  |
|       | - fail-fast AUTH_FAILED   |   | - code_path deny rules      |  |
|       +-------------+-------------+   +-----------------------------+  |
|                     |                                                  |
|                     v (Loopback HTTP + Bearer Token)                   |
|       +-------------------------------------------------------------+  |
|       | In-Process Streamable HTTP MCP Tool Bridge (mcp-bridge.ts)  |  |
|       | - 127.0.0.1:<port>/mcp + TypeBox schema validation          |  |
|       | - Stateful tools: set_executive_summary, report_finding, ...|  |
|       | - TraceEmitter audit logging + tool trace deduplication     |  |
|       +-------------------------------------------------------------+  |
+------------------------------------------------------------------------+
```

---

## ⚡ Key Features & Engineering Innovations

- **In-Process Streamable HTTP MCP Tool Bridge (`mcp-bridge.ts`)**: Spins up an ephemeral loopback MCP server (`http://127.0.0.1:<port>/mcp`) per `agy` session secured by a random Bearer token, validating arguments with TypeBox and bridging stateful TypeScript callbacks (`set_executive_summary`, `report_finding`, `submit_result`, Capella/Task Formation tools) to `TraceEmitter` audit logs.
- **Stdin NDJSON Streaming (`agy-runner.ts`)**: Streams prompts over `stdin` (`--input-format stream-json --output-format stream-json`) instead of CLI `-p` arguments to bypass Linux `MAX_ARG_STRLEN` (`E2BIG`) limits on 50KB–150KB+ pentest prompts, with fail-fast stderr OAuth detection (`AUTH_FAILED`).
- **Parallel Temporal Session Isolation (`session-env.ts`)**: Gives each concurrent vulnerability/exploitation lane an isolated `HOME=/tmp/.agy-sessions/session-<uuid>` with scoped `mcp_config.json`, `session-settings.json`, and `code_path` avoid rules translated to `permissions.deny`.
- **Full 6-Entrypoint Coverage & CLI Auth**: Wired across `pi-executor.ts`, `structured-generation.ts`, `capella-agent-executor.ts`, `task-formation-executor.ts`, `preflight.ts`, and `temporal/activities.ts`, paired with `./shannon agy-login` persistent Docker auth mounting (`~/.shannon/agy-auth`).

---

## 📊 Implementation Scope & Verification

| Component / Capability | Implementation Details | Verification |
| :--- | :--- | :--- |
| **AI Entrypoints Adapted** | **All 6 Shannon Entrypoints** | Recon, vuln, exploit, report, structured JSON, preflight |
| **Prompt Size Handling** | **Stdin NDJSON Streaming** | Avoids Linux `E2BIG` on 50KB–150KB+ prompts |
| **Tool Execution Security** | **Loopback MCP + Bearer Token** | Ephemeral `127.0.0.1` server + TypeBox validation |
| **Concurrent Lanes** | **Per-Session Isolated HOME** | Temporal parallel worker safe inside container |
| **Test & Docs Coverage** | **Unit Tests + `agy-headless.md`** | Verified provider, runner, MCP bridge & trace dedup |

---

## 🛠️ Tech Stack & Badges

- **Languages & Runtime**: `TypeScript`, `Node.js`, `Bash`, `Docker`
- **Orchestration & AI**: `Temporal`, `Antigravity CLI (agy)`, `Model Context Protocol (MCP)`, `TypeBox`
- **Security & Tooling**: `White-Box + Dynamic Pentesting`, `Playwright CLI`, `Nmap / Curl`, `Bearer Token Loopback`

---

## 🔗 Repository & Documentation

- **GitHub Repository**: [https://github.com/ladsad/shannon](https://github.com/ladsad/shannon)
- **Documentation**: `docs/agy-headless.md` (`SHANNON_AI_MODEL=agy:<model-slug> ./shannon start ...`)
