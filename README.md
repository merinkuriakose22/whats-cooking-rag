# What's Cooking? — Hybrid RAG Recipe Recommendation System

An AI-powered recipe recommendation system that combines **hybrid information retrieval, deterministic ranking, ingredient matching, and LLM-based natural-language generation**.

The system takes the ingredients a user has, retrieves relevant recipes, ranks them using deterministic scoring, applies a confidence gate, and uses **Groq / Llama 3.3 70B** to generate a concise explanation.

---

## Architecture

```text
User ingredients
       ↓
React + TypeScript + Vite
       ↓
FastAPI /search
       ↓
RecipeAssistant
       ↓
Ingredient normalization
       ↓
Hybrid Retrieval
 ┌─────────────────────┐
 │ BM25                │
 │ Vector Search       │
 └──────────┬──────────┘
            ↓
Ingredient matching
       ↓
Deterministic ranking
       ↓
Confidence gate
       ↓
Best recipe
       ↓
Groq / Llama 3.3 70B
       ↓
Natural-language explanation
```

### Retrieval pipeline

The retrieval layer combines:

* **BM25** for lexical matching
* **Vector search** for semantic similarity
* **Reciprocal Rank Fusion (RRF)** for combining retrieval signals
* **Ingredient matching** for explicit ingredient overlap
* **Deterministic scoring** for final recipe ranking
* **Confidence gating** to prevent weak matches from being presented as strong recommendations

The LLM does **not** decide which recipe wins. Retrieval and deterministic ranking remain responsible for recommendation selection. The LLM is used to improve the final natural-language explanation.

---

## Key Features

### Hybrid RAG

The system combines sparse and dense retrieval instead of relying on a single search method.

```text
BM25 ─────────────┐
                  ├──→ RRF → Ingredient scoring → Final ranking
Vector Search ────┘
```

This allows the system to benefit from both:

* exact ingredient/token matches
* semantic similarity

### Ingredient-aware matching

The system explicitly tracks:

* ingredients the user has
* ingredients matched by the recipe
* required ingredients that are missing
* pantry items required by the recipe

Example:

```json
{
  "matched": ["chicken", "rice", "tomato"],
  "missing": ["garlic", "onion"],
  "missing_pantry": ["olive oil", "pepper", "salt"]
}
```

### Deterministic recommendation

The recommendation is selected before the LLM is called.

This prevents the LLM from:

* inventing ingredients
* changing the shopping list
* recommending a different recipe
* turning a weak retrieval result into a strong recommendation

### Confidence gating

Recipes are classified according to retrieval quality, allowing the application to distinguish between strong and weak matches.

If there is no sufficiently confident recommendation, the system clearly reports that instead of hallucinating a recommendation.

### LLM explanation

Groq's **Llama 3.3 70B** generates the final explanation using structured information produced by the retrieval pipeline.

The LLM receives authoritative fields such as:

```text
USER INGREDIENTS
SHOPPING LIST
PANTRY ITEMS
RECOMMENDED RECIPE
MATCHED INGREDIENTS
```

It is instructed not to modify these values.

---

## RAG Evaluation

The retrieval pipeline was evaluated at **Recall@5** across different retrieval configurations.

| Retrieval configuration        | Recall@5 |
| ------------------------------ | -------: |
| Vector Search                  |  **84%** |
| BM25                           |  **81%** |
| Hybrid RRF                     |  **90%** |
| Hybrid + Deterministic Scoring |  **94%** |

### Results

```text
Vector Search             84%
BM25                      81%
Hybrid RRF                90%
Hybrid + Scoring         94%
```

The evaluation indicates that combining lexical and semantic retrieval improves recall over either individual retriever, while deterministic ingredient-aware scoring provides an additional improvement.

---

## Asynchronous API

The application is exposed through a **FastAPI** backend and supports asynchronous request handling at the API layer.

Example endpoint:

```http
POST /search
```

Request:

```json
{
  "ingredients": [
    "chicken",
    "tomatoes",
    "rice"
  ],
  "top_k": 3
}
```

Example response:

```json
{
  "ingredients": [
    "chicken",
    "tomatoes",
    "rice"
  ],
  "recommendation": "Chicken Tomato Rice",
  "reason": "The recommended recipe is Chicken Tomato Rice because it matches the ingredients you have.",
  "shopping_list": [
    "garlic",
    "onion"
  ],
  "pantry_items": [
    "olive oil",
    "pepper",
    "salt"
  ]
}
```

---

## Technology Stack

### Backend

* Python
* FastAPI
* Uvicorn
* Pydantic

### Retrieval / ML

* BM25
* Vector search
* ChromaDB
* Hybrid retrieval
* Reciprocal Rank Fusion
* Ingredient matching
* Deterministic ranking
* Retrieval evaluation

### LLM

* Groq API
* Llama 3.3 70B Versatile

### Frontend

* React
* TypeScript
* Vite

### Infrastructure

* Redis
* Docker Compose
* Git / GitHub

---

## Project Structure

```text
whats-cooking/
│
├── app/
│   ├── cache/
│   │   ├── recipe_cache.py
│   │   └── redis_client.py
│   │
│   ├── retrieval/
│   │   ├── bm25.py
│   │   ├── cross_encoder.py
│   │   ├── hybrid.py
│   │   ├── ingredient_matcher.py
│   │   └── vector_store.py
│   │
│   ├── services/
│   │   ├── llm_service.py
│   │   ├── recipe_assistant.py
│   │   └── recipe_search.py
│   │
│   └── main.py
│
├── data/
│   └── recipes.json
│
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── App.css
│   │   ├── index.css
│   │   └── main.tsx
│   └── package.json
│
├── scripts/
│   ├── ingest.py
│   ├── search.py
│   ├── search_bm25.py
│   ├── search_hybrid.py
│   └── ...
│
├── docker-compose.yml
└── README.md
```

---

## Running the Backend

From the project root:

```powershell
python -m uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

Health check:

```http
GET /health
```

---

## Running the Frontend

```powershell
cd frontend
npm install
npm run dev
```

The Vite development server will provide the frontend URL in the terminal.

The frontend communicates with the FastAPI `/search` endpoint.

---

## Environment Variables

Create an environment variable for the Groq API key:

```powershell
$env:GROQ_API_KEY="your_api_key"
```

The application uses:

```text
llama-3.3-70b-versatile
```

for natural-language recipe explanations.

**Do not commit API keys to GitHub.**

---

## Design Principles

The system follows several important RAG design principles:

1. **Retrieval determines the candidate recipes.**
2. **Deterministic scoring determines the recommendation.**
3. **Confidence gating prevents weak recommendations.**
4. **The LLM generates language, not ground-truth recipe data.**
5. **Shopping lists and pantry items are authoritative.**
6. **The LLM cannot add or remove recipe requirements.**
7. **The system distinguishes between user-provided ingredients and pantry requirements.**
8. **Retrieval quality is evaluated quantitatively using Recall@5.**

---

## Why Hybrid Retrieval?

A purely lexical system can miss semantically related recipes.

A purely vector-based system can sometimes return semantically similar recipes without sufficient exact ingredient overlap.

Hybrid retrieval addresses this by combining both signals:

```text
                ┌── BM25 ──────────┐
User query ─────┤                  ├── RRF
                └── Vector Search ─┘
                                      ↓
                              Ingredient Matching
                                      ↓
                             Deterministic Scoring
                                      ↓
                              Confidence Gate
```

The evaluation supports this design:

**81% BM25 → 84% Vector → 90% Hybrid RRF → 94% Hybrid + Scoring**

---

## Future Improvements

Potential future improvements include:

* larger recipe dataset
* larger evaluation benchmark
* Recall@10 and MRR evaluation
* latency benchmarking
* retrieval ablation studies
* better ingredient normalization
* user preference personalization
* recipe filtering by dietary requirements
* production deployment
* automated evaluation pipeline
* frontend improvements

---

## Project Goal

The goal of What's Cooking is not simply to build a chatbot that recommends recipes.

It demonstrates an end-to-end **production-style AI retrieval pipeline**:

```text
Data
 ↓
Indexing
 ↓
Sparse Retrieval
 ↓
Dense Retrieval
 ↓
Hybrid Fusion
 ↓
Ingredient Matching
 ↓
Deterministic Ranking
 ↓
Confidence Evaluation
 ↓
LLM Generation
 ↓
API
 ↓
Frontend
```

This architecture separates **retrieval, ranking, and generation**, making the system easier to evaluate, debug, and improve.
