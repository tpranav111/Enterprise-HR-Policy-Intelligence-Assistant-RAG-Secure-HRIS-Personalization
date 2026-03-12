# AI-Powered HR Policy Assistant (RAG + HRIS + Hugging Face)

Internal HR assistant that answers policy questions using Retrieval-Augmented Generation (RAG) and supports employee-specific HRIS lookups for PTO and employment details.

The project uses:
- FAISS vector search over HR policy documents
- Direct `employee_id` lookup for personalized HRIS data
- Hugging Face hosted LLM (or local HF model mode) for answer generation
- Streamlit frontend for interactive usage

## Features

- Synthetic data generation for:
  - `data/policies.json` (HR policies)
  - `data/hris_api.json` (employee HRIS records)
- Deterministic data generation with configurable seed
- Policy pruning rule:
  - include if `active == true`
  - otherwise include only if `effective_year` is within last 2 years
- Policy and HRIS conversion to `langchain` `Document` format
- FAISS vector index with over-fetch + dedup behavior
- Async retrieval + async generation flow
- Demo mode vs secure mode employee access control
- Streamlit app with:
  - initialization status
  - rebuild vector store action
  - sample questions
  - retrieved document display + metadata

## Project Structure

```text
project_root/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── data/
│   ├── policies.json
│   └── hris_api.json
├── vector_store/
├── logs/
│   └── hr_assistant.log
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── document_loader.py
│   ├── synthetic_data.py
│   ├── vector_store.py
│   ├── rag_chain.py
│   ├── prompts.py
│   ├── llm_client.py
│   ├── utils.py
│   ├── security.py
│   └── schemas.py
└── tests/
    ├── test_document_loader.py
    ├── test_vector_store.py
    ├── test_rag_chain.py
    └── test_synthetic_data.py
```

## Architecture Flow

1. Load or auto-generate synthetic datasets
2. Validate and preprocess policy + HRIS JSON
3. Build/load FAISS index for policy documents
4. Retrieve relevant policy context for user query
5. Lookup employee HRIS record by `employee_id` when needed
6. Construct guarded HR prompt
7. Call Hugging Face hosted model
8. Return answer + retrieved source documents in UI

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create `.env` from `.env.example` and set:
   - `HF_MODEL_ID` (default in this project: `tpranav/EmpPolRAG_Qwen4-4B-Instruct`)
   - `HF_API_TOKEN`

## Run

```bash
streamlit run app.py
```

On first startup:
- If `data/policies.json` or `data/hris_api.json` is missing, synthetic datasets are created automatically.
- If vector index is missing, it is built automatically.

## Tests

```bash
pytest -q
```

Covered scenarios include:
- policy pruning behavior
- HRIS loading and formatting
- synthetic generation determinism
- vector store creation/save/load
- dedup logic
- employee lookup and invalid employee handling
- secure-mode access restrictions

## Environment Variables

See `.env.example` for full list. Key variables:

- `HF_MODEL_ID`: HF model id or endpoint
- `HF_API_TOKEN`: HF token for inference endpoint/API
- `HF_PROVIDER`: inference provider for routed inference (default `hf-inference`)
- `EMBEDDING_MODEL_NAME`: embedding model for FAISS indexing
- `VECTOR_STORE_DIR`: local FAISS path
- `DEMO_MODE`: `true` or `false`
- `AUTHENTICATED_EMPLOYEE_ID`: required for secure mode personal access
- `USE_LOCAL_HF_MODEL`: use local Transformers pipeline instead of hosted inference

## Security Note

The safer production pattern is built in:
- Vector retrieval is used for policy context.
- Employee personal data is fetched by direct `employee_id` lookup.
- In secure mode (`DEMO_MODE=false`), access is limited to the authenticated employee only.

Demo mode allows selecting any employee for showcasing functionality.

## Sample Questions

- What is our remote work policy?
- What is the parental leave policy?
- What benefits are available for dental and vision?
- How many PTO days do I have left? (with employee id)
- How many sick leave days does employee E80907 have? (demo mode)

## Future Improvements

- Add reranking for policy retrieval quality
- Add policy versioning metadata + source links
- Add auth integration (SSO/JWT) for real employee identity
- Add caching and rate limiting around model inference
- Add evaluation harness with golden QA pairs and regression thresholds
