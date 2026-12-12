# Project Structure: Batna Pizza Ordering Assistant

```
batna-pizza-assistant/
├── README.md                      # Setup & launch instructions (<5 commands)
├── requirements.txt               # Python dependencies
├── .gitignore
├── CLAUDE_CODE_USED.md            # Declaration that Claude Code assisted
│
├── data/
│   ├── restaurants.json           # Corpus: 3 Batna pizzerias (15+ items each)
│   └── test_set.json              # 30+ test cases (15 FAQ + 15 orders)
│
├── src/
│   ├── __init__.py
│   ├── config.py                  # Model endpoints, paths, constants
│   ├── corpus.py                  # Load & index restaurant data
│   ├── multilingual.py            # Language detection & normalization
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── retriever.py           # Chunk retrieval for RAG mode
│   │   └── embeddings.py          # Embedding model wrapper
│   ├── ordering/
│   │   ├── __init__.py
│   │   ├── state.py               # Conversation state tracker
│   │   ├── validator.py           # Menu & basket validation
│   │   └── schema.py              # Pydantic models for orders
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── client.py              # HF/Ollama API client
│   │   ├── prompts.py             # System prompts for both modes
│   │   └── inference.py           # RAG vs Full-Prompt mode switch
│   └── app.py                     # Gradio chat + CLI entry point
│
├── evaluate.py                    # Run test set, compare RAG vs Full-Prompt
├── app.py                         # Gradio interface (live demo)
│
└── results/
    └── failures.json              # Logged failed test cases
```

## Key Design Decisions

1. **Lightweight RAG**: Simple sentence embeddings with cosine similarity (no heavy vector DB)
2. **Stateful Ordering**: Finite-state machine tracks order completeness
3. **Pydantic Validation**: Strict schema prevents LLM hallucination of prices/items
4. **Dual-Mode Architecture**: Same validation logic, different context retrieval
5. **Multilingual First**: Normalize Darja/Arabic/French to a canonical form before processing
