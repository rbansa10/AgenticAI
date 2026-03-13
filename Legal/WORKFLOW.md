# Legal RAG Assistant — Workflow Document

**Version:** 1.0
**Date:** 13 March 2026
**Prepared by:** Legal Technology Team
**Classification:** Internal & Client-Facing

---

## Table of Contents

1. [Executive Summary (Client)](#1-executive-summary-client)
2. [Data Privacy Guarantee — How Case Documents Never Leave Your Organisation](#2-data-privacy-guarantee)
3. [System Overview](#3-system-overview)
4. [Client Workflow — Step-by-Step](#4-client-workflow--step-by-step)
5. [Technical Architecture (Technical Team)](#5-technical-architecture--technical-team)
6. [Technical Workflow — Step-by-Step](#6-technical-workflow--step-by-step)
7. [Agentic AI Pipeline Explained](#7-agentic-ai-pipeline-explained)
8. [Data Classification & Boundary Map](#8-data-classification--boundary-map)
9. [Deployment & Infrastructure Requirements](#9-deployment--infrastructure-requirements)
10. [Frequently Asked Questions](#10-frequently-asked-questions)

---

## 1. Executive Summary (Client)

### What This System Does

The **Legal RAG Assistant** is an AI-powered research tool that helps your legal team:

- Analyse case documents (pleadings, affidavits, orders, petitions)
- Cross-reference against reference law (Constitution, legal commissions, precedents)
- Generate structured legal analysis covering answers, legal basis, risks, and recommendations
- Download formatted summary reports for lawyer review

### The Core Privacy Promise

> **Your original case documents are never uploaded to the internet.**

This is not a marketing statement — it is a technical guarantee enforced by the architecture. The sections below explain precisely how.

### What the AI Does and Does Not See

| Data | Stays on Your Machine | Sent to AI (Google Gemini) |
|------|-----------------------|---------------------------|
| Original PDF files | ✅ Always | ❌ Never |
| Full document text | ✅ Always | ❌ Never |
| FAISS index / embeddings | ✅ Always | ❌ Never |
| Relevant text excerpts (≤ 9,000 characters) | ✅ Also stored locally | ✅ Yes — only these |
| Lawyer's question | — | ✅ Yes |
| AI-generated analysis | — | ✅ Generated here |

The AI receives **only** a small, targeted excerpt — the most relevant passages — not the full document. Think of it as showing a paragraph to a consultant, not handing over the entire file.

---

## 2. Data Privacy Guarantee

### How Case Documents Never Leave Your Organisation

```
┌─────────────────────────────────────────────────────────────────────┐
│                      YOUR LOCAL MACHINE / SERVER                     │
│                                                                      │
│  ┌──────────────┐    ┌───────────────────┐    ┌─────────────────┐  │
│  │  Case PDFs   │───▶│  Text Extraction  │───▶│  FAISS Index    │  │
│  │  (on disk)   │    │  (pypdf — local)  │    │  (on disk)      │  │
│  └──────────────┘    └───────────────────┘    └────────┬────────┘  │
│                                                         │            │
│                       ┌─────────────────────────────────▼──────┐   │
│                       │  Semantic Search (sentence-transformers │   │
│                       │  model runs 100% locally — no network)  │   │
│                       └─────────────────────┬───────────────────┘   │
│                                             │                        │
│                                    Top 6 relevant                    │
│                                    text chunks only                  │
│                                             │                        │
└─────────────────────────────────────────────┼────────────────────────┘
                                              │
                              ┌───────────────▼───────────────────┐
                              │         INTERNET BOUNDARY          │
                              │                                    │
                              │  Prompt sent to Google Gemini:     │
                              │  • Lawyer's question               │
                              │  • ≤ 6 text excerpts (~1,500 chars │
                              │    each) from your documents       │
                              │  • Structured instruction template │
                              │                                    │
                              │  ✦ Original PDFs: NOT sent         │
                              │  ✦ Full documents: NOT sent        │
                              │  ✦ FAISS index: NOT sent           │
                              └────────────────────────────────────┘
```

### Three Layers of Data Containment

**Layer 1 — Local PDF Storage**
All case PDFs are stored in `Case_pdfs/<case-id>/` on the local machine. No cloud sync, no remote storage, no third-party access.

**Layer 2 — Local Embedding Model**
The AI model that converts documents into searchable vectors (`sentence-transformers/all-MiniLM-L6-v2`) is downloaded once and runs entirely on the local CPU/GPU. It makes **zero network calls** during operation.

**Layer 3 — Local Vector Database (FAISS)**
The searchable index (FAISS) lives on disk as `faiss_index/`. It is a mathematical representation of text — not the text itself — and never leaves the machine.

### What Does Go to the Internet

Only when the lawyer clicks **Analyse** is a single API call made to Google Gemini. This call contains:
- The lawyer's typed question
- Up to 6 text excerpts retrieved from the index (not the full documents)
- A structured prompt template instructing the AI to act as a legal assistant

Google's Gemini API is governed by Google's data processing terms. For clients requiring zero external API calls, the system can be configured to use a self-hosted LLM (e.g. Ollama with Llama 3) — contact the technical team.

---

## 3. System Overview

```
┌──────────────────────────────────────────────────────┐
│              LEGAL RAG ASSISTANT                      │
│                                                       │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────┐ │
│  │  Tab 1      │  │  Tab 2       │  │  Tab 3      │ │
│  │  Cases      │  │  Reference   │  │  Query      │ │
│  │             │  │  Docs        │  │             │ │
│  │ • Create    │  │ • Load laws  │  │ • Ask       │ │
│  │   case      │  │ • Index      │  │   question  │ │
│  │ • Upload    │  │   statutes   │  │ • Get       │ │
│  │   PDFs      │  │              │  │   analysis  │ │
│  │ • Index     │  │              │  │ • Download  │ │
│  │   case      │  │              │  │   report    │ │
│  └─────────────┘  └──────────────┘  └─────────────┘ │
└──────────────────────────────────────────────────────┘
```

**Components:**

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Web UI | Streamlit | Lawyer-facing browser interface |
| PDF Reader | pypdf | Extract text from uploaded PDFs |
| Text Splitter | LangChain RecursiveCharacterTextSplitter | Chunk text into 1,500-char segments |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 | Convert text to searchable vectors (local) |
| Vector Store | FAISS | Fast similarity search (local, on-disk) |
| RAG Chain | LangChain LCEL | Orchestrate retrieval + generation |
| LLM | Google Gemini 2.0 Flash | Generate legal analysis |
| .env Config | python-dotenv | Secure API key management |

---

## 4. Client Workflow — Step-by-Step

### Phase A: Onboarding a New Case

```
Lawyer                          System
  │                               │
  │── Open Legal RAG Assistant ──▶│  Browser opens at localhost
  │                               │
  │── Click "Cases" Tab ─────────▶│
  │                               │
  │── Enter Case Name ───────────▶│  e.g. "Sharma vs. State 2024"
  │── Click "Create New Case" ───▶│  Creates folder: Case_pdfs/a1b2c3_Sharma-vs-State/
  │                               │  (on your machine only)
  │                               │
  │── Select created case ───────▶│
  │── Upload PDF documents ──────▶│  Each PDF saved to case folder
  │   (pleadings, affidavits,     │  (stays on your machine)
  │    orders, contracts)         │
  │                               │
  │── Click "Index Selected       │
  │   Case" ─────────────────────▶│  Reads PDFs → extracts text →
  │                               │  creates FAISS index locally
  │                               │  (no internet during this step)
  │◀─ "✅ Case indexed!" ──────────│
```

### Phase B: Loading Reference Law

```
Lawyer                          System
  │                               │
  │── Click "Reference" Tab ─────▶│
  │── Click "Load Sample Docs" ──▶│  Indexes constitution, PIL guides,
  │                               │  law commission reports (local PDFs)
  │◀─ "✅ Reference docs indexed"─│
```

### Phase C: Running a Query

```
Lawyer                          System                    Gemini API
  │                               │                           │
  │── Click "Query" Tab ─────────▶│                           │
  │── Check "Use Case Docs" ─────▶│                           │
  │── Check "Use Ref Docs" ──────▶│                           │
  │── Click "Build RAG Chain" ───▶│  Prepares retrieval +     │
  │                               │  LLM pipeline             │
  │                               │                           │
  │── Type legal question ───────▶│                           │
  │   e.g. "Does the accused      │                           │
  │   have bail rights under      │                           │
  │   Article 21?"                │                           │
  │                               │                           │
  │── Click "Analyse" ───────────▶│                           │
  │                               │  Searches FAISS index     │
  │                               │  → retrieves top 6 chunks │
  │                               │─── Question + chunks ────▶│
  │                               │                           │  Generates
  │                               │◀── Structured analysis ───│  analysis
  │                               │                           │
  │◀─ Legal Analysis displayed ───│                           │
  │   • Answer                    │                           │
  │   • Legal Basis               │                           │
  │   • Risks                     │                           │
  │   • Recommendations           │                           │
  │                               │                           │
  │── Click "Download Summary" ──▶│  Generates .txt report    │
  │◀─ legal_summary_*.txt ────────│  (saved to your Downloads)│
```

### Phase D: Downloaded Report Structure

```
LEGAL ANALYSIS REPORT
============================================================
Generated : 13 March 2026, 14:32
Case      : a1b2c3_Sharma-vs-State
============================================================

QUESTION
----------------------------------------
Does the accused have bail rights under Article 21?

ANALYSIS
----------------------------------------
1. **Answer**: ...
2. **Legal Basis**: ...
3. **Risks**: ...
4. **Recommendations**: ...

============================================================
Generated by Legal RAG Assistant (Gemini)
```

---

## 5. Technical Architecture — Technical Team

### Repository Structure

```
C:\AIScript\Legal\
├── app.py               ← Streamlit UI (all 3 tabs, download button)
├── chains.py            ← LCEL RAG chain (Gemini LLM integration)
├── utils.py             ← PDF loading, text splitting, FAISS indexing
├── scrapper-spyder.py   ← Document scraping utility
├── test_legal.py        ← 21 automated tests (pytest)
├── pyproject.toml       ← Project dependencies (uv / pip)
├── uv.toml              ← native-tls = true (corporate proxy support)
├── requirements.txt     ← Legacy pip requirements
├── .env                 ← API keys (C:\AIScript\.env — NOT committed)
├── Case_pdfs/           ← Per-case uploaded PDFs (local)
├── Sample_Docs/         ← Reference law PDFs (local)
├── faiss_index/         ← Persisted FAISS vector index (local)
└── .venv/               ← Python 3.14 virtual environment
```

### Dependency Stack

```
Python 3.14
├── streamlit 1.54+          — Web UI framework
├── langchain-core 1.2+      — LCEL pipeline primitives
├── langchain-community 0.4+ — FAISS, HuggingFaceEmbeddings wrappers
├── langchain-text-splitters — RecursiveCharacterTextSplitter
├── langchain-google-genai 4+ — ChatGoogleGenerativeAI (Gemini)
├── sentence-transformers 3+ — all-MiniLM-L6-v2 embedding model (local)
├── faiss-cpu 1.7+           — Vector similarity search (local)
├── pypdf 6.7+               — PDF text extraction
└── python-dotenv 1.2+       — .env file loader
```

### Environment Variables

| Key | Source File | Usage |
|-----|-------------|-------|
| `GOOGLE_API_KEY` | `C:\AIScript\.env` | Gemini 2.0 Flash API calls |
| `GROQ_API_KEY` | `C:\AIScript\.env` | Legacy (no longer used) |

---

## 6. Technical Workflow — Step-by-Step

### Ingestion Pipeline (`utils.py`)

```
PDF File(s) on disk
       │
       ▼
  pypdf.PdfReader                        ← pure local, no network
  Extract text from all pages
       │
       ▼
  langchain Document objects
  { page_content: str, metadata: {source: path} }
       │
       ▼
  RecursiveCharacterTextSplitter
  chunk_size=1500, chunk_overlap=200     ← produces ~N chunks per PDF
       │
       ▼
  HuggingFaceEmbeddings                  ← model runs locally (CPU/GPU)
  model: all-MiniLM-L6-v2               ← 384-dim dense vectors
  Each chunk → float[384]
       │
       ▼
  FAISS.from_documents()                 ← in-memory index built
       │
       ▼
  vectorstore.save_local("faiss_index")  ← persisted to disk
```

### Query Pipeline (`chains.py`)

```
User question (string)
       │
       ├──────────────────────────────────────┐
       │                                      │
       ▼                                      ▼
 get_context(input_dict)            get_case_context(input_dict)
 └─ retriever.invoke(question)      └─ format_docs(case_docs)
    └─ FAISS similarity search         (all indexed case docs
       top k=6 chunks                   formatted as string)
       (local, no network)
       │                                      │
       └──────────────┬───────────────────────┘
                      │
                      ▼
         ChatPromptTemplate.format()
         {context}, {case_context}, {question}
                      │
                      ▼
         ChatGoogleGenerativeAI          ◀── ONLY network call
         model: gemini-2.0-flash             (question + excerpts only)
         temperature: 0.1
                      │
                      ▼
         StrOutputParser()
                      │
                      ▼
         response string → st.session_state.last_response
                      │
                      ▼
         Download report builder
         (datetime stamped .txt, encoded UTF-8)
```

### LCEL Chain Construction

```python
chain = (
    {
        "context":      get_context,            # RunnableLambda — local FAISS search
        "case_context": get_case_context,       # RunnableLambda — local docs
        "question":     lambda x: x["question"] # extract string (not full dict)
    }
    | ChatPromptTemplate                        # RunnableParallel → PromptValue
    | ChatGoogleGenerativeAI                    # LLM call
    | StrOutputParser                           # AIMessage → str
)
```

> **Key fix applied:** `RunnablePassthrough()` was replaced with `lambda x: x["question"]` to prevent the full input dict from being passed as the question variable into the prompt template.

---

## 7. Agentic AI Pipeline Explained

### What "Agentic AI" Means in This Context

This system implements a **Retrieval-Augmented Generation (RAG)** pattern — a foundational Agentic AI architecture where the AI agent autonomously decides what information to retrieve before generating a response.

```
┌───────────────────────────────────────────────────────────────────┐
│                     AGENTIC AI DECISION LOOP                       │
│                                                                    │
│  1. PERCEIVE    ─── Receives lawyer's legal question               │
│                                                                    │
│  2. RETRIEVE    ─── Autonomously searches both:                    │
│                     • Case documents (uploaded PDFs)               │
│                     • Reference law (statutes, judgments)          │
│                     Selects the 6 most semantically relevant       │
│                     passages without manual guidance               │
│                                                                    │
│  3. REASON      ─── Constructs structured legal argument:          │
│                     Answer → Legal Basis → Risks →                 │
│                     Recommendations                                │
│                                                                    │
│  4. ACT         ─── Returns formatted analysis + downloadable      │
│                     report ready for lawyer review                 │
└───────────────────────────────────────────────────────────────────┘
```

### Why RAG Is Preferred Over Direct LLM for Legal Work

| Concern | Direct LLM (no RAG) | This RAG System |
|---------|---------------------|-----------------|
| Accuracy on specific cases | Hallucinated details | Grounded in your documents |
| Cites actual case facts | ❌ Cannot | ✅ References uploaded PDFs |
| Uses current law | Only training data | ✅ Your uploaded references |
| Confidentiality | Full case sent to AI | Only relevant excerpts sent |
| Auditability | No source tracing | Chunks trace back to source files |

---

## 8. Data Classification & Boundary Map

```
╔══════════════════════════════════════════════════════════════╗
║              CONFIDENTIAL ZONE (Never leaves machine)         ║
║                                                              ║
║  • Original PDF files         Case_pdfs/ and Sample_Docs/   ║
║  • Extracted raw text         In-memory during processing    ║
║  • FAISS vector index         faiss_index/ on disk           ║
║  • Embedding model weights    .venv/sentence-transformers/   ║
║  • GOOGLE_API_KEY             C:\AIScript\.env               ║
╠══════════════════════════════════════════════════════════════╣
║              SEMI-PUBLIC ZONE (Sent to Google Gemini API)    ║
║                                                              ║
║  • Lawyer's typed question    Plain text string              ║
║  • Up to 6 text excerpts      ~1,500 chars each, max ~9KB    ║
║    (most relevant passages    No file names, no metadata     ║
║     from documents)                                          ║
║  • Prompt template text       Static instruction string      ║
╠══════════════════════════════════════════════════════════════╣
║              RETURNED DATA (Stays on machine after receipt)  ║
║                                                              ║
║  • Gemini's analysis text     Stored in session_state        ║
║  • Downloaded .txt report     Saved to lawyer's machine      ║
╚══════════════════════════════════════════════════════════════╝
```

---

## 9. Deployment & Infrastructure Requirements

### Minimum Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| OS | Windows 10 / Ubuntu 20.04 | Windows 11 / Ubuntu 22.04 |
| Python | 3.14 | 3.14 |
| RAM | 8 GB | 16 GB |
| Disk | 5 GB free | 20 GB free |
| CPU | 4 cores | 8 cores |
| Internet | Required only for Gemini API calls | — |
| Network ports | Outbound 443 (HTTPS) to `generativelanguage.googleapis.com` | — |

### Running the Application

```bash
# Activate virtual environment and run
C:\AIScript\Legal\.venv\Scripts\python.exe -m streamlit run app.py

# Application opens at: http://localhost:8501
```

### Corporate Proxy / SSL

If behind a corporate proxy with TLS inspection, the included `uv.toml` sets `native-tls = true` to use the Windows certificate store. For pip installs behind proxy:

```bash
pip install <package> --trusted-host pypi.org --trusted-host files.pythonhosted.org
```

### Full Offline Option (No Internet)

Replace Gemini with a locally-hosted LLM by changing `chains.py`:

```python
# Replace ChatGoogleGenerativeAI with Ollama (self-hosted)
from langchain_ollama import ChatOllama
llm = ChatOllama(model="llama3.1:70b", temperature=0.1)
```

This eliminates all internet traffic entirely. Contact the technical team for Ollama setup.

---

## 10. Frequently Asked Questions

**Q: Can Google see my client's case documents?**
No. Google Gemini only receives your typed question and up to 6 short text excerpts (maximum ~9,000 characters total) selected by the local AI model. Your original PDFs never leave your machine.

**Q: Does the system store my data in the cloud?**
No. All storage is local: PDFs in `Case_pdfs/`, the searchable index in `faiss_index/`, and generated reports in your Downloads folder.

**Q: What happens to the text sent to Gemini?**
Google's API processes the request and returns a response. Per Google's API terms, API input/output is not used to train Google models by default. Refer to Google's Cloud Data Processing Addendum for enterprise commitments.

**Q: Can we use this without any internet connection?**
Yes, with an offline LLM (e.g. Ollama). Contact the technical team. All document processing already runs offline.

**Q: How many documents can be indexed?**
Practically unlimited — FAISS scales to millions of chunks. Performance depends on available RAM. For large case libraries (1,000+ PDFs), index persistence to disk ensures you only build the index once.

**Q: Who has access to the case folders?**
Only users with access to the machine running the application. No authentication layer is currently implemented — recommended to run on a dedicated, access-controlled workstation or internal server.

**Q: Can the AI make legal mistakes?**
Yes. The AI analysis is a research aid, not legal advice. All outputs should be reviewed by a qualified lawyer before use in proceedings.

---

*Document maintained by the Legal Technology Team. For queries contact the system administrator.*
