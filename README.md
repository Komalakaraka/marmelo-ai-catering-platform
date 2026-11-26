# Catering Intelligence & AI Automation Platform

An independent portfolio prototype inspired by catering business workflows, including the type of services offered by Marmelo Kitchen. It is **not an official Marmelo Kitchen system**, does not contain real company records, and has not been commercially deployed or endorsed by the company. The sample menus, policies, emails and demand history are fictional. Do not present this starter code as your own completed employment work; implement, test, customise and understand your contributions before describing them on a CV.

## Features

| Module | Implementation |
| --- | --- |
| Demand forecasting | Pandas, scikit-learn, Ridge, Random Forest, Gradient Boosting, lag and calendar features, chronological validation and baseline |
| Ingredient planning | Illustrative portion, buffer and stock arithmetic; not ML inventory optimisation |
| Catering assistant | Local TF-IDF cosine retrieval and source references; optional OpenAI embeddings + LLM generation, FAISS vector search and LangChain text splitting |
| Enquiry automation | Local rule-based extraction or optional OpenAI JSON extraction; Pydantic validation, manual review, SQLite storage |
| Interfaces | Streamlit dashboard and separate FastAPI REST interface with Swagger UI |
| Quality | Pytest, reproducible evaluation and GitHub Actions workflow |

The Streamlit UI calls shared Python services directly; the REST API exposes the same services separately. It does not require running both processes. Default mode runs without an API key or model downloads after dependencies are installed. Default assistant is **extractive, not generative AI**; default booking extractor uses regex, not an LLM. Optional LLM integration is implemented but not live-tested in the creation environment.

## Quick start (Python 3.11 recommended)

Extract the ZIP, open a terminal in the project folder (where `app.py` is located), and create a virtual environment:

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or macOS/Linux:

```bash
source .venv/bin/activate
```

Install and start the dashboard:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser. Try the three tabs. The forecasting tab starts immediately after the last synthetic observation, not today's date. To see the REST API, run this in another terminal with the environment activated:

```bash
python -m uvicorn catering_ai.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for interactive API documentation.

## Optional real LLM / semantic RAG mode

```bash
python -m pip install -r requirements-ai.txt
```

Copy `.env.example` to `.env` (use `Copy-Item .env.example .env` in PowerShell or `cp .env.example .env` on macOS/Linux), then edit locally:

```dotenv
USE_OPENAI=true
OPENAI_API_KEY=your_own_key_here
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
USE_FAISS=true
USE_LANGCHAIN_SPLITTER=true
```

Model access depends on your API account; requests may incur charges. Restart the application after changing configuration. Do not commit `.env` or enter real company/customer data. OpenAI mode transmits demo document chunks, prompts and email text to an external API. FAISS and LangChain splitting can also be enabled independently without OpenAI. Local TF-IDF is lexical, not semantic. This is a small retrieval demo, not a production-ready or security-hardened RAG system.

## Tests and reproducible evaluation

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/evaluate.py
```

Creation-time result: **8 tests passed**, 6/6 local retrieval/routing smoke cases passed. Gradient Boosting selected on validation; held-out MAE 17.50 guests and RMSE 26.92 versus last-week baseline MAE 16.92 and RMSE 21.86. The baseline actually outperformed the selected model on held-out data. This is a useful finding, not a failure to hide: do not deploy the more complex model based on these results; collect representative data and evaluate more forecast origins first. Results may vary slightly by library version. See `docs/evaluation_results.json` for measured outputs. Holdout evaluation is rolling one-step using observed historical lags, whereas multiweek forecasts are recursive; no multiweek backtesting has been completed. The retrieval smoke cases are hand-picked and do not establish LLM quality.

The core local modules and FastAPI endpoints were executed and tested in the creation environment. Streamlit could not be installed there, so its UI was syntax-checked but not run. Optional OpenAI, FAISS and LangChain paths were not executed. GitHub Actions will run local tests when the repo is pushed; no CI run is claimed yet.

Regenerate fictional weekly data with `python scripts/generate_data.py`. The default dataset has 156 weekly observations from 2023 to 2025. `notebooks/forecast_exploration.ipynb` is an optional walkthrough (install Jupyter separately if desired).

## Example API requests

| Endpoint | Purpose |
| --- | --- |
| GET `/health` | Health check |
| GET `/forecast?weeks=4` | Demand and illustrative ingredient purchases |
| GET `/evaluation` | Validation and holdout evaluation |
| POST `/assistant` | `{"question":"What information is needed for a quotation?"}` |
| POST `/bookings/extract` | `{"email":"Corporate event in London on 15 December 2026 for 85 guests. Budget £2,500."}` |
| POST `/bookings/approve` | `{"draft":{...},"approved":true}` after staff review |
| GET `/bookings` | Reviewed enquiries only; not confirmed bookings |

## Repository layout

```text
app.py                      Streamlit UI
catering_ai/
  forecast.py               Feature engineering, ML and ingredient plan
  rag.py                    Retrieval and optional LLM generation
  bookings.py               Extraction, validation, SQLite persistence
  api.py                    REST endpoints
  config.py                 Environment and path configuration
data/                       Synthetic CSV and fictional knowledge documents
notebooks/                  Optional ML exploration walkthrough
scripts/                    Reproducible dataset and evaluation scripts
tests/                      Local service and API tests
docs/                       Architecture, interview guide and measured evaluation
.github/workflows/tests.yml CI test workflow
```

## Upload to GitHub

1. Extract the ZIP. Create an empty GitHub repository (suggested name: `catering-ai-portfolio`). Choose private if publishing company-associated work has not been approved.
2. Open a terminal inside this project folder. If Git is installed, run:

```bash
git init
git add .
git commit -m "Initial catering AI portfolio prototype"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/catering-ai-portfolio.git
git push -u origin main
```

Replace the URL with your actual repository URL. Alternatively use GitHub's Add file → Upload files and upload the extracted contents (not the ZIP itself); verify dotfiles and nested folders are included. Do not upload your environment, secrets, database or confidential data.

## Before an interview or commercial pilot

Read `docs/INTERVIEW_GUIDE.md` and `docs/ARCHITECTURE.md`. Run the tests, make your own changes, document actual results, obtain employer approval before using any company material, and accurately distinguish a personal prototype from employer-approved work. A real deployment would need authentication and authorisation, encrypted data storage, data retention controls, audit logging, monitoring, stronger LLM evaluation, allergen safety controls and a security/privacy review. The app and API are deliberately local-only examples without authentication. Do not expose them to the public internet or use them for real booking or food safety decisions.
