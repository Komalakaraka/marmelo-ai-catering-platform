# Architecture and design decisions

```mermaid
flowchart TD
    UI[Streamlit UI] --> ML[Forecast service]
    UI --> RAG[Retrieval assistant]
    UI --> EX[Enquiry extractor]
    API[FastAPI REST API] --> ML
    API --> RAG
    API --> EX
    DATA[Synthetic weekly data] --> ML
    ML --> PLAN[Illustrative ingredient plan]
    DOCS[Fictional documents] --> RAG
    RAG --> IDX[TF-IDF or optional embeddings / FAISS]
    IDX --> ANSWER[Excerpts or optional LLM answer]
    EX --> VALID[Pydantic validation]
    VALID --> REVIEW[Human review]
    REVIEW --> DB[(SQLite reviewed enquiries)]
```

## Model lifecycle

156 consecutive weekly synthetic observations. Features use trend, cyclic calendar features, and lagged historical observations only. First 52 observations warm up lag features. Of the remaining 104 feature rows, 80 train, 12 select models by MAE and 12 form untouched holdout. The selected model is refit on train + validation before holdout evaluation, then refit on all rows for demo forecasting. No holdout-informed model selection. The model can perform worse than the baseline; the delivered selection does. Production should use repeated rolling-origin backtests, realistic lead times, uncertainty estimates and a baseline champion. Future predictions recursively feed model outputs as lag inputs; validation metrics do not represent recursive forecast accuracy.

Ingredient planning multiplies predicted guests by fictional kg-per-person estimates, applies a user-defined buffer and subtracts stock. It is not inventory optimisation or a food waste model.

## Document assistant

Read small text documents, split into chunks, vectorise, normalise and rank by cosine similarity (or FAISS inner product on normalised vectors). Local mode returns source excerpts, optional API mode generates using retrieved context. An abstention threshold and basic allergen routing are included; these are not guarantees against hallucination or unsafe output. Model outputs must be checked. A production system needs representative retrieval and generation evaluations, adversarial testing and reviewed company policies.

## Booking automation

Local regex patterns cover a small set of formats. Optional LLM mode requests JSON, then Pydantic checks types, ranges and dietary counts. Missing required fields must be corrected. A human reviews and explicitly approves before persistence. No emails are sent and no bookings are confirmed. The database is local, unencrypted and ignored by Git. The demo stores only the draft fields, not raw emails. Never submit actual customer data to this prototype.

## Known limitations

No user authentication, production deployment, verified commercial outcomes, real company data, live external model testing, FAISS/LangChain execution or executed dashboard browser test in the creation environment. No guarantee of date extraction completeness or prompt-injection resistance. Use only on localhost with fictional data.
