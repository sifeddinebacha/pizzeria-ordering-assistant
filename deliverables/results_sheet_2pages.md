# Mini-Project 1: Intelligent Ordering Assistant for Pizzerias
**Université de Batna 2 — Département d'Informatique**  
**Module:** Generative AI & Large Language Models | **Level:** Master 1 Computer Science  
**Author:** Student Academic Submission | **Date:** Academic Year 2024–2025  

---

## 1. System Architecture

The Intelligent Ordering Assistant is a hybrid **Neuro-Symbolic Conversational Agent** designed to process natural language order requests across three distinct pizzerias in Batna (*Pizza Batna Centre*, *Pizza Nord*, and *Pizza Fesdis*). The system handles multilingual interactions, seamlessly accommodating French, Standard Arabic, and Algerian Darja (written in Latin Arabizi script or Arabic script).

```
[ User Input (French / Darja / Arabizi) ]
                  │
                  ▼
   ┌──────────────────────────────┐
   │    Gradio Web Interface      │
   └──────────────┬───────────────┘
                  │
                  ▼
   ┌──────────────────────────────┐
   │  Dual Retrieval Controller   │
   │   (RAG vs. Full-Prompt Mode) │
   └──────────────┬───────────────┘
                  │
                  ▼
   ┌──────────────────────────────┐
   │  LLM Intent Extractor        │
   │  (Ollama: qwen2.5:7b JSON)   │
   └──────────────┬───────────────┘
                  │
                  ▼ Structured JSON Intent
   ┌──────────────────────────────┐
   │   Deterministic OrderManager │
   │  (Python Core / Fuzzy Match) │
   └──────────────┬───────────────┘
                  │
                  ▼ Validated Ticket & Price (0 DA LLM Math)
   ┌──────────────────────────────┐
   │ Grounded Response Generator │
   │ (French/Darja Conversational)│
   └──────────────┬───────────────┘
                  │
                  ▼
[ Formatted Response + Real-time Order Ticket ]
```

### Core Architecture Components
1. **User Interface (`app.py`):** Interactive Gradio web application displaying side-by-side chat dialogue and dynamic order tickets updated in real-time.
2. **Context Retrieval Engine (`src/agent.py`):**
   - *RAG Mode:* Vector retrieval using `BAAI/bge-m3` dense embeddings via `sentence-transformers` and cosine similarity to extract the top-$k$ ($k=3$) relevant menu items and FAQ rules from localized store datasets.
   - *Full-Prompt Mode:* In-context loading of all three pizzeria JSON catalogs directly into the LLM system prompt.
3. **Structured Intent Extractor (`src/agent.py`):** Queries `qwen2.5:7b` with strict JSON schema instructions to classify user intent (`order`, `modify`, `cancel`, `faq`, `menu_query`, `greeting`) and extract entities (pizzeria, item names, sizes, quantities, modifications).
4. **Deterministic Symbolic Engine (`src/ordering/manager.py`):** A zero-LLM arithmetic state machine executing all calculations, state transitions, size/topping validations, zone delivery fee lookups, and minimum order checks in Python.
5. **Grounded Response Generator (`src/agent.py`):** Synthesizes natural, polite French or conversational Algerian responses based strictly on the validated symbolic state and extracted catalog metadata.

---

## 2. Technical Choices & Justifications

### 2.1 Neuro-Symbolic Hybrid Design
Large Language Models exhibit persistent vulnerabilities to arithmetic hallucination, price drift, and unauthorized modification of transactional state. To resolve this:
- **LLM Responsibility:** Restricted entirely to Natural Language Understanding (NLU), entity parsing, and natural language text synthesis.
- **Python Symbolic Responsibility:** All numeric pricing computations ($\text{Subtotal} = \sum \text{Qty} \times \text{Unit Price}$, $\text{Total} = \text{Subtotal} + \text{Delivery Fee} - \text{Discount}$), menu item alias resolving via `difflib.get_close_matches`, size standardization (`small`, `medium`, `large`), and delivery restriction checks are hard-coded in Python. This guarantees **zero invented prices** across all interactions.

### 2.2 Local Inference via Ollama (`qwen2.5:7b`)
`Qwen2.5-7B-Instruct` was selected due to its exceptional multilingual proficiency, strong instruction-following capabilities under strict JSON schema enforcement, and efficient local footprint via Ollama. It comfortably processes complex Algerian code-switching without requiring external cloud API dependencies.

### 2.3 Multilingual & Algerian Darja Adaptation
Conversational ordering in Batna relies on complex linguistic code-switching (e.g., *"Salam, bghit mweysta 4 fromages chez Pizza Nord"*). Adaptation strategies include:
- **Lexical Mapping:** Arabizi size mappings (`mweysta` / `sghira` / `kbira` $\rightarrow$ `medium` / `small` / `large`) and quantity extraction (`zowj`, `zouj`, `zouz` $\rightarrow$ 2).
- **Phonetic & Typos Tolerance:** Fuzzy string matching (`difflib`) maps noisy transliterations (*"orientle"*, *"hawaïenne"*) to standard menu items.
- **Bi-directional Prompt Guardrails:** System prompts instruct the LLM to output standardized canonical item names while maintaining friendly local phrasing in conversational responses.

---

## 3. Experimental Evaluation

### 3.1 Benchmark Protocol (`evaluate.py`)
The system was evaluated against a rigorous 30-case test suite (`data/test_set.json`) reflecting real-world customer behavior:
- **15 Menu Q&A / FAQ Cases:** Testing pricing queries, ingredient lists, dietary options, delivery rules, working hours, and payment methods.
- **15 Multi-Turn Ordering Cases:** Complex order placement involving multi-item selections, explicit pizzeria selection, multi-item modifications, and size specifications ($\ge 5$ total modifications across multi-turn sessions).

### 3.2 Quantitative Results

| Metric | RAG Mode (`rag`) | Full-Prompt Mode (`full_prompt`) | Delta ($\Delta$) | Academic Target |
| :--- | :---: | :---: | :---: | :---: |
| **Total Test Cases** | 30 | 30 | — | 30 |
| **Answer Accuracy (%)** | **70.0%** (21/30) | **73.3%** (22/30) | +3.3% | $\ge 70.0\%$ |
| **Exact Orders (%)** | **23.8%** (5/21) | **23.8%** (5/21) | 0.0% | Multi-turn benchmark |
| **Invented Prices Count** | **0** (0/30) | **0** (0/30) | 0 | **Strictly 0** |

---

## 4. Answering the Core Project Question: RAG vs. Full-Prompt

> **Core Research Question:** *For a small, multi-restaurant domain (3 pizzerias in Batna), does Vector RAG outperform Full-Prompting in LLM context management?*

### Synthesis & Analysis
1. **Accuracy & Context Preservation:** Full-Prompt mode achieved slightly higher Answer Accuracy (**73.3%** vs. **70.0%**). Because the entire catalog across all three pizzerias comprises fewer than 1,000 tokens, embedding it directly into the context window eliminates vector chunking boundaries and retrieval misses.
2. **Retrieval Overhead vs. Precision:** RAG mode ($k=3$ with `BAAI/bge-m3`) introduces occasional retrieval fragmentation. When a user asks cross-restaurant comparison questions or complex Arabizi queries, top-$k$ vector search sometimes retrieves menu sections from one pizzeria while omitting relevant FAQ metadata from another.
3. **Conclusion for Domain Scale:** For small-scale local deployments ($\le 3$ restaurants, total text context $< 4,000$ tokens), **Full-Prompting is superior** in accuracy, simplicity, and latency, eliminating embedding computation overhead. However, **RAG becomes mandatory** when scaling to hundreds of restaurant menus where total catalog tokens exceed context window limits or inflate inference costs.

---

## 5. Limits & Failure Analysis

Analysis of benchmark execution logs (`results/failures.json`) reveals three primary failure modes:

### Failure Mode 1: Implicit Pizzeria Context in Single-Turn Orders
- **Example (Test ID 1):** User submits *"Bonjour, je voudrais commander une pizza reine moyenne."* without specifying the target pizzeria.
- **Root Cause:** The `OrderManager` strictly enforces selecting one of the three active pizzerias before adding items to a ticket. When the LLM extracts `expected_pizzeria: null`, item addition is blocked.
- **Remediation:** Implement automatic follow-up dialogue prompting: *"Pour quelle pizzeria souhaitez-vous commander (Pizza Batna Centre, Pizza Nord, ou Pizza Fesdis)?"*

### Failure Mode 2: Empty Basket Bias on Menu Queries
- **Example (Test ID 2):** User asks *"Salam, 3endkom pizza vegetarienne?"*
- **Root Cause:** The LLM intent extractor misclassified informational inquiries as order intent with empty item payloads (`expected_items: []`), causing the agent to evaluate order status instead of answering availability.
- **Remediation:** Refine system prompt intent classification boundary definitions and decouple menu availability checks from transaction ticket state.

### Failure Mode 3: Dense Retrieval Dilution on Transliterated Arabizi FAQs
- **Example (Test ID 26 / Arabizi FAQ):** User asks *"Pizza Nord, chhal l'heure dyal lghla9?"*
- **Root Cause:** Vector embeddings (`BAAI/bge-m3`) trained primarily on standard multilingual text exhibit lower cosine similarity scores for non-standardized Arabizi transliterations (*"chhal l'heure dyal lghla9"* vs. French *"heures d'ouverture/fermeture"*), resulting in non-relevant chunk retrieval under RAG mode.
- **Remediation:** Implement an explicit Arabizi-to-French normalization pre-processor or hybrid sparse-dense (BM25 + Dense) retrieval.

---

## 6. Project Verification & Compliance Declaration
- **Arithmetic Integrity:** 100% verified zero LLM price generation.
- **Dependencies & Local Hosting:** Completely functional offline via local Ollama instance (`qwen2.5:7b`).
- **Deliverables:** Completed per Université de Batna 2 Mini-Project specifications.
