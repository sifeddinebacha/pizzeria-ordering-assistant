# Defense Presentation Deck: Intelligent Ordering Assistant for Pizzerias
**Université de Batna 2 — Département d'Informatique**  
**Module:** Generative AI & Large Language Models (Master 1)  
**Project:** Project 1 — Pizzeria Conversational Agent (Batna)  
**Format:** 8-Slide Academic Defense Deck with Speaker Notes  

---

## Slide 1: Title & Problem Context

### Slide Title: Intelligent Ordering Assistant for Pizzerias in Batna

#### Key Bullet Points
- **The Challenge:** Automating food ordering across multiple local pizzerias (*Pizza Batna Centre*, *Pizza Nord*, *Pizza Fesdis*) handling complex, informal customer interactions.
- **Linguistic Reality:** Customers in Batna mix French, Standard Arabic, and Algerian Darja (in Latin Arabizi or Arabic script) within single-turn messages.
- **Transactional Risks in Standard LLMs:**
  - Hallucinated menu prices and incorrect arithmetic additions.
  - Invalid item sizes or unoffered topping combinations.
  - State loss across multi-turn order modifications ($\ge 5$ changes).
- **Project Mission:** Build a robust, hybrid Neuro-Symbolic assistant providing 100% price accuracy and seamless multilingual dialogue.

> **Speaker Notes:**  
> *"Good morning members of the jury. Today I present our Generative AI mini-project: an Intelligent Ordering Assistant for pizzerias in Batna. In our local context, automated ordering systems face two major hurdles: first, complex code-switching between French and Algerian Darja, often written in Arabizi script; and second, the unreliability of standard LLMs when handling calculations and transactional state. Our solution addresses both challenges through a hybrid architecture combining local open-source LLMs with deterministic Python business logic."*

---

## Slide 2: System Architecture

### Slide Title: Neuro-Symbolic Hybrid System Architecture

#### Visual Architecture Diagram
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

#### Architecture Highlights
- **Decoupled Roles:** NLU and entity extraction are assigned to the LLM; business state and math are managed by Python.
- **Dual Pipeline Support:** Instant toggle between RAG mode (dense vector retrieval) and Full-Prompt mode (complete in-context catalogs).
- **Real-Time Synchronized UI:** Gradio interface presents dual panels: conversational chat log and dynamic live ticket.

> **Speaker Notes:**  
> *"Slide 2 illustrates our neuro-symbolic pipeline. Notice the strict separation of concerns: when a message arrives from the Gradio interface, it passes to our Dual Retrieval Controller. The context is routed to Qwen2.5-7B running locally on Ollama, which acts strictly as a JSON intent extractor. The extracted JSON payload is then handed over to our deterministic Python OrderManager. Python validates items, computes exact prices, and updates the ticket before sending the validated state back to the LLM for response formatting."*

---

## Slide 3: Technical Choices & Guardrails

### Slide Title: Technical Choices & Zero-Hallucination Guardrails

#### Core Engineering Choices
1. **Local LLM Engine (`qwen2.5:7b` via Ollama):**
   - Superior instruction-following under strict JSON schemas.
   - 100% privacy and local inference without external API fees or latency.
2. **Zero-LLM Math Policy (Deterministic Pricing):**
   - $\text{Subtotal} = \sum (\text{Quantity} \times \text{Unit Price})$ calculated entirely in Python.
   - Dynamic zone-based delivery fees and promotion discounts applied symbolically.
   - Result: **0 invented prices** across all benchmark test runs.
3. **Strict Intent & Entity Schema:**
   - JSON output enforces predefined enums for intent (`order`, `modify`, `cancel`, `faq`, `menu_query`).
   - Normalizes sizes to canonical values (`small`, `medium`, `large`).

> **Speaker Notes:**  
> *"On Slide 3, we highlight our core technical choices and guardrails. The central innovation is our Zero-LLM Math Policy. We NEVER allow the LLM to calculate prices, totals, or delivery fees. The LLM's role is restricted to parsing what the user wants into a strict JSON payload. The Python backend then computes unit prices, subtotals, and delivery fees based strictly on our JSON restaurant database. This guarantees zero price hallucinations."*

---

## Slide 4: Multilingual & Darja Adaptation

### Slide Title: Multilingual Processing & Algerian Darja Adaptation

#### Handling Code-Switching & Local Dialects
- **Linguistic Diversity:** Native support for French (*"Je veux une pizza reine"*), Standard Arabic, and Algerian Darja in Arabizi (*"Salam, bghit mweysta 4 fromages"*).
- **Fuzzy Item Normalization:**
  - `difflib.get_close_matches` maps user typos (*"orientle"*, *"hawaïenne"*) to exact database entries.
- **Darja Vocabulary & Quantity Mapping:**
  - Arabizi size dictionary: `mweysta` $\rightarrow$ `medium`, `sghira` $\rightarrow$ `small`, `kbira` $\rightarrow$ `large`.
  - Numeric word parser: `zowj` / `zouj` $\rightarrow$ 2, `wahed` $\rightarrow$ 1.
- **Bilingual Grounded Prompts:**
  - System prompts preserve warm, culturally appropriate responses while enforcing exact menu nomenclature.

> **Speaker Notes:**  
> *"Slide 4 covers our adaptation for the Algerian linguistic context. Customers in Batna rarely order in formal textbook French or Arabic. They use Arabizi, write phonetic Darija, and use local size terms like 'mweysta' for medium or 'sghira' for small. Our system incorporates a dedicated fuzzy normalization layer and Darja dictionary. This maps terms like 'zowj' to quantity 2 and fixes typos like 'orientle' automatically before the order hits the transactional manager."*

---

## Slide 5: Evaluation Protocol (`evaluate.py`)

### Slide Title: Experimental Evaluation Protocol & Benchmark

#### Benchmark Dataset Structure (`data/test_set.json`)
- **30 Standardized Test Cases:**
  - **15 Menu Q&A / FAQ Cases:** Menu item queries, prices, ingredients, delivery fees, working hours, payment methods.
  - **15 Multi-Turn Order Scenarios:** Complex order placement, item additions, size selections, and multi-turn modifications ($\ge 5$ total changes).

#### Evaluation Metrics
1. **Answer Accuracy (%):** Correct intent classification and factual accuracy of textual response.
2. **Exact Orders (%):** Perfect match between generated ticket and gold-standard ground truth order state.
3. **Invented Prices Count:** Number of instances where an incorrect or hallucinated price is displayed to the user (Target: 0).

> **Speaker Notes:**  
> *"Slide 5 outlines our rigorous evaluation protocol implemented in evaluate.py. To measure system performance objectively, we constructed a 30-case benchmark dataset. 15 cases evaluate menu queries and FAQ retrieval across all three pizzerias, while 15 cases test multi-turn order sessions with at least 5 modifications like changing sizes or adding extra toppings. We track three metrics: Answer Accuracy, Exact Order Accuracy, and Invented Price Count."*

---

## Slide 6: Quantitative Results & Core Verdict

### Slide Title: Quantitative Benchmark Results: RAG vs. Full-Prompt

#### Benchmark Comparison Table

| Metric | RAG Mode (`rag`) | Full-Prompt Mode (`full_prompt`) | Delta ($\Delta$) | Academic Benchmark |
| :--- | :---: | :---: | :---: | :---: |
| **Total Test Cases** | 30 | 30 | — | 30 |
| **Answer Accuracy (%)** | **70.0%** (21/30) | **73.3%** (22/30) | **+3.3%** | $\ge 70.0\%$ |
| **Exact Orders (%)** | **23.8%** (5/21) | **23.8%** (5/21) | **0.0%** | Multi-turn benchmark |
| **Invented Prices Count** | **0** (0/30) | **0** (0/30) | **0** | **Strictly 0** |

#### Key Verdict on Core Project Question
- **Full-Prompting wins for small local catalogs:** Direct context injection achieves higher accuracy (**73.3%** vs **70.0%**) without vector retrieval fragmentation.
- **RAG trade-off:** RAG is necessary for hundreds of menus, but introduces chunk boundary misses on small localized datasets ($<1,000$ tokens).
- **Deterministic Math Success:** Both modes achieved **0 invented prices**, validating the neuro-symbolic design.

> **Speaker Notes:**  
> *"Slide 6 presents our core experimental findings. Full-Prompt mode achieved 73.3% answer accuracy compared to 70.0% for RAG mode. This answers our core research question: for a small domain with 3 pizzerias under 1,000 total tokens, Full-Prompting outperforms RAG because it avoids embedding retrieval misses. Crucially, both architectures achieved zero invented prices, proving that deterministic state management completely eliminates LLM pricing hallucinations."*

---

## Slide 7: Error Analysis (3 Failure Modes)

### Slide Title: Failure Mode Analysis & Root Causes

#### 1. Implicit Pizzeria Context (Test ID 1)
- *Failure:* Order submitted without naming pizzeria (*"Je veux une pizza reine moyenne"*).
- *Root Cause:* `OrderManager` strictly blocks item insertion until a pizzeria context is selected.
- *Fix:* Trigger automated clarification prompt asking user to select from available stores.

#### 2. Empty Basket Bias on Queries (Test ID 2)
- *Failure:* Menu inquiry (*"Salam, 3endkom pizza vegetarienne?"*) misclassified as order attempt with empty items payload.
- *Root Cause:* Intent classifier ambiguity between informational interest and immediate purchasing.
- *Fix:* Refine intent prompt boundary rules and decouple menu lookup from ticket creation.

#### 3. RAG Dense Retrieval Dilution (Test ID 26)
- *Failure:* Arabizi FAQ query (*"Pizza Nord, chhal l'heure dyal lghla9?"*) failed under RAG mode.
- *Root Cause:* Dense embeddings (`BAAI/bge-m3`) miss non-standardized Arabizi transliterations compared to standard French text chunks.
- *Fix:* Implement Arabizi normalization pre-processor or hybrid BM25 + dense search.

> **Speaker Notes:**  
> *"Slide 7 details our error analysis from results/failures.json. We identified three primary failure patterns: First, single-turn orders that omit the pizzeria name fail because our manager strictly requires a pizzeria context. Second, certain menu availability queries get misclassified as order placement with empty item payloads. Third, dense vector embeddings struggle with Arabizi transliterations in RAG mode. Slide 7 lists concrete code remedies for each failure mode."*

---

## Slide 8: Live Demo Plan, Conclusion & Future Work

### Slide Title: Live Demo Plan, Conclusion & Future Work

#### Live Demonstration Flow (`python app.py`)
1. **Greeting & Menu Q&A:** Darja query regarding vegetarian options at *Pizza Batna Centre*.
2. **Order Placement:** Multilingual multi-item order at *Pizza Nord* (*"Une pizza poulet BBQ grande et 4 fromages mweysta"*).
3. **Dynamic Modification:** Change size of pizza to large, add extra cheese, observe real-time ticket calculation.
4. **Mode Switch:** Toggle Gradio interface from `rag` to `full_prompt` and execute FAQ verification.

#### Final Conclusion & Future Enhancements
- **Conclusion:** Neuro-symbolic hybrid approach successfully delivers a robust ordering assistant tailored to Batna.
- **Future Work:**
  - Implement hybrid BM25 + Dense retrieval for Arabizi queries.
  - Add audio input processing via OpenAI Whisper for spoken Darja voice orders.
  - Expand to WhatsApp / Telegram Bot integration for local pizzerias.

> **Speaker Notes:**  
> *"To conclude in Slide 8: our mini-project successfully demonstrates that combining open-source local LLMs with a deterministic Python engine solves both linguistic code-switching and pricing hallucinations for local pizzerias. For our live demo, we will showcase a multi-turn ordering conversation in Darja with real-time ticket updates, and toggle between RAG and Full-Prompt modes. Thank you for your attention, and I welcome your questions."*
