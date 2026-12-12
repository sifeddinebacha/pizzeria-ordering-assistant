# Pizzeria Ordering Assistant — Batna
**Université de Batna 2 — Département d'Informatique**  
**Module:** Generative AI & Large Language Models (Master 1) | **Project 1**  

An intelligent, hybrid neuro-symbolic conversational agent designed for ordering pizzas across local pizzerias in Batna (*Pizza Batna Centre*, *Pizza Nord*, *Pizza Fesdis*). The assistant handles code-switched multilingual input (French, Standard Arabic, and Algerian Darja / Arabizi) while guaranteeing 100% pricing accuracy using a deterministic Python backend engine.

---

## 🚀 Quick Start (Installation & Launch in 3 Commands)

Ensure [Ollama](https://ollama.com/) is running locally with the `qwen2.5:7b` model pulled (`ollama run qwen2.5:7b`).

```powershell
pip install -r requirements.txt
python evaluate.py
python app.py
```

1. **Install Dependencies:** `pip install -r requirements.txt`
2. **Run Benchmark Suite:** `python evaluate.py` *(evaluates RAG vs. Full-Prompt mode across 30 test cases)*
3. **Launch Web Interface:** `python app.py` *(opens interactive Gradio UI at http://127.0.0.1:7860)*

---

## 📁 Repository Structure

```
├── app.py                          # Gradio Web UI with dual Chat & Real-Time Ticket view
├── evaluate.py                     # Evaluation benchmark runner (30 test cases)
├── src/
│   ├── agent.py                    # Orchestration agent (Dual RAG/Full-Prompt, NLU, JSON extraction)
│   └── ordering/
│       └── manager.py              # Symbolic OrderManager (zero-LLM pricing & state machine)
├── data/
│   ├── restaurants.json            # Pizzeria catalog & store metadata
│   └── test_set.json               # 30-case evaluation benchmark dataset
├── results/
│   └── failures.json               # Automated evaluation log & failure analysis output
└── deliverables/
    ├── results_sheet_2pages.md     # 2-Page Academic Results Sheet
    └── presentation_8slides.md     # 8-Slide Academic Defense Presentation Deck
```

---

## 🤖 AI Assistance Declaration (Section 1.5 Honesty)

In accordance with **Section 1.5 (Honesty)** of the Université de Batna 2 Generative AI Mini-Project handout:

> **Declaration:**  
> AI assistants (specifically **Claude Code** powered by Anthropic's Claude models) were utilized during the development of this project for scaffolding module structure, refactoring Python symbolic logic, writing evaluation routines in `evaluate.py`, debugging RAG embedding pipelines, and formatting academic deliverables (`deliverables/results_sheet_2pages.md` and `deliverables/presentation_8slides.md`). All underlying domain rules, system architecture decisions, zero-LLM math guardrails, and experimental analysis were reviewed, verified, and validated by the author.
