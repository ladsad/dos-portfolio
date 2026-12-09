# SyncDocs: Zero-Knowledge E2EE Collaborative Editor

```
  ____                   ____                 
 / ___| _   _ _ __   ___|  _ \  ___   ___ ___ 
 \___ \| | | | '_ \ / __| | | |/ _ \ / __/ __|
  ___) | |_| | | | | (__| |_| | (_) | (__\__ \
 |____/ \__, |_| |_|\___|____/ \___/ \___|___/
        |___/                                 
```

> **Zero-knowledge, end-to-end encrypted (E2EE), real-time collaborative editor for Rich Text, Markdown + KaTeX, and LaTeX — built with Next.js 15, Yjs CRDTs, Web Crypto API, and Supabase.**

---

## 🎯 Overview & Problem Statement

Standard cloud document editors retain plaintext access to user documents, revision histories, and comments on backend servers, creating privacy exposure for sensitive engineering specs and manuscripts. Existing encrypted note apps rarely support conflict-free multi-user editing alongside rich technical authoring formats.

**SyncDocs** enforces a strict zero-knowledge browser boundary: servers never see plaintext document content, titles, comments, or `.tex` source. All **AES-256-GCM** encryption, **ECDH P-256** key exchange, **Yjs CRDT** state merging, Markdown/KaTeX rendering, and client-side PDF generation execute inside the browser.

---

## 🏗️ System Architecture & Data Flow

```
+-------------------------------------------------------------------+
| Browser Client (Zero-Knowledge Boundary — Plaintext Only Here)    |
|                                                                   |
|  Editing Surfaces: Tiptap (Rich Text) | CodeMirror 6 (MD / LaTeX) |
|         |                                                         |
|         v                                                         |
|  Yjs CRDT (Y.Doc + Awareness) <---> Client Pipeline:              |
|         |                           - marked + KaTeX (MD preview) |
|         v                           - pdf-lib (Tier 1 LaTeX/PDF)  |
|  CryptoVault (Web Crypto API)       - Optional 127.0.0.1 Agent    |
|   - AES-256-GCM Document Keys                                     |
|   - ECDH P-256 User Keypairs                                      |
+---------+-----------------------------------+---------------------+
          |                                   |
          | Ciphertext Broadcast              | Ciphertext & Metadata REST
          | (doc-update, sync-step-1/2,       | (encrypted_title,
          |  awareness-update)                |  encrypted_content,
          v                                   |  encrypted_yjs_state,
+-----------------------------+               |  wrapped_dk, permissions)
| Supabase Realtime           |               v
| Channel: syncdocs-room-<id> |     +-------------------------------+
| (Stateless ciphertext relay)|     | Supabase Postgres (RLS)       |
+-----------------------------+     | (or localStorage fallback)    |
                                    +-------------------------------+
```

---

## ⚡ Key Features & Engineering Innovations

- **Zero-Knowledge Client-Side E2EE**: Per-document **AES-256-GCM** Document Keys (DK) encrypt titles, payloads, Yjs binary snapshots, live CRDT deltas, and version snapshots before leaving the browser (`src/lib/crypto/`), paired with **ECDH P-256** asymmetric DK wrapping and **PBKDF2-SHA256** (`600,000` iterations) key wrapping.
- **Encrypted Real-Time CRDT Collaboration (`SupabaseYjsProvider`)**: Encrypts local `Y.Doc` updates via AES-256-GCM and broadcasts over `syncdocs-room-<id>` channels with bidirectional `sync-step-1` / `sync-step-2` state-vector handshakes, pre-subscription queueing, and `y-protocols/awareness` live cursors.
- **Multi-Surface Technical Authoring**:
  - **Rich Text**: Tiptap / ProseMirror WYSIWYG bound via `@tiptap/extension-collaboration`.
  - **Markdown + Math**: CodeMirror 6 (`y-codemirror.next`) with live GFM (`marked`) and **KaTeX** split preview.
  - **LaTeX**: CodeMirror 6 (`stex`) with Tier 1 in-browser PDF compilation (`pdf-lib`) and opt-in Tier 2 local compile agent (`127.0.0.1:4567`).
- **Role-Based Access & URL-Fragment Invites**: Enforces `owner` / `editor` / `viewer` roles (autosave and broadcast suppression for viewers) with URL-fragment invite secrets (`?invite=<token>#inviteKey=<secret>`).
- **Encrypted Snapshots, Comments & Offline Fallback**: Supports encrypted version history rollbacks, CRDT-synced comment threads (`doc_comments`), in-browser exports (PDF, Markdown, HTML, `.tex`, `.txt`), and automatic `localStorage` fallback when Supabase env vars are unset.

---

## 📊 Benchmark Metrics & Performance

| Metric | Measured Value | Verification Scope |
| :--- | :--- | :--- |
| **Smoke / Unit Test Suite** | **5 / 5 Passed (`npm test`)** | `node --test` (`tests/smoke.test.mjs`) |
| **Cipher & Key Wrapping** | **AES-256-GCM + ECDH P-256** | Round-trip encryption, wrong-key rejection, PBKDF2 (`600k` iters) |
| **CRDT Convergence** | **Verified Encrypted Sync** | Multi-client Yjs delta convergence under ciphertext relay |
| **LaTeX Client Export** | **Tier 1 `pdf-lib` Verified** | In-browser PDF generation & error diagnostic reporting |
| **Build & Type Check** | **0 TS Errors / Clean Build** | Verified Next.js 15 production build |

---

## 🛠️ Tech Stack & Badges

- **Framework & UI**: `Next.js 15 (App Router)`, `React 19`, `TypeScript 5`, `Tailwind CSS 3`, `Lucide Icons`
- **Editors & Rendering**: `Tiptap 2`, `CodeMirror 6`, `marked`, `KaTeX`, `pdf-lib`
- **CRDT & Realtime**: `Yjs 13`, `y-protocols`, `y-codemirror.next`, `Supabase Realtime`
- **Cryptography & Storage**: `Web Crypto API (AES-256-GCM, ECDH P-256, PBKDF2-SHA256)`, `Supabase Postgres (RLS)`, `localStorage` fallback

---

## 🔗 Repository & Deployment

- **GitHub Repository**: [https://github.com/ladsad/SyncDocs](https://github.com/ladsad/SyncDocs)
- **Deployment**: Ready for Vercel (`NEXT_PUBLIC_SUPABASE_URL` / `NEXT_PUBLIC_SUPABASE_ANON_KEY`, or zero-config `localStorage` mode).
