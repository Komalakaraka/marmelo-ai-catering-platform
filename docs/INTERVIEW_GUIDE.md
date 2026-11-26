# Interview demonstration guide

## Five-minute demo

1. Explain this is an independent synthetic-data prototype inspired by catering workflows, unless your employer has actually approved and adopted your own implementation.
2. Open the dashboard, change forecast horizon and stock levels; show how predictions and ingredient estimates respond. Show actual validation and holdout metrics and discuss why the baseline outperformed the selected model.
3. Ask about a quotation, show retrieved document filenames, then try an unrelated question and an allergen question. Explain whether you are running local retrieval or optional LLM generation.
4. Extract a fictional catering email, inspect JSON, fix missing fields if needed, approve and show the record in the database. Clarify that it is a reviewed enquiry, not a confirmed booking.
5. Open FastAPI `/docs`, exercise an endpoint and show tests, architecture and your own Git commits.

## Questions to practise

- Why use a chronological split? Random splits can leak future patterns. Describe the difference between observed lags for one-step evaluation and recursive multi-step forecasts.
- What are MAE and RMSE? Average absolute error in guests; RMSE gives more weight to large errors. The simple baseline won on the final holdout in the delivered run.
- How do TF-IDF and embeddings differ? TF-IDF represents lexical importance; embeddings may capture semantic similarity. FAISS indexes vectors; normalised inner product is cosine similarity.
- What does RAG mean? Retrieve evidence, provide it as context to a generative model, return an answer. Local mode here does not generate with an LLM.
- How do you validate an LLM extraction? Check schema, ranges and missing fields; manually confirm factual accuracy before saving.
- How is data protected? This demo has no real data. Describe what you would add before production: authentication, encryption, permissions, retention policy, monitoring and approved vendor agreements.
- What was your contribution? Describe the changes you personally made, test results you reproduced and actual stakeholder discussions. Do not claim the generated starter as your own employment work.

## Suggested truthful project CV entry (after running and customising)

**Catering Intelligence & AI Automation Platform | Personal Portfolio Project**
- Built/customised a Python prototype using synthetic catering data; evaluated demand models with chronological splits and compared against a naive baseline.
- Implemented document retrieval and source-referenced answers; added LLM generation and semantic search only if you have actually configured and tested those options.
- Implemented structured enquiry extraction, Pydantic validation and a human approval flow with SQLite, exposed via FastAPI and a Streamlit dashboard.

Use only statements that reflect your own contribution. If the work later becomes an employer-approved project, list the actual role and dates, actual responsibilities and verified results. Do not claim a 2025 AI role, production use, cost savings or food waste reductions without evidence.
