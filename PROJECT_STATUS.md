# RenewIQ — Project Status

**Last Updated:** 2026-12-02  
**Current Phase:** Phase 1 Complete — Failure Logbook Formatting, Validation & Documentation  
**Next Phase:** Phase 2 — SCADA & Alarm Preprocessing + Feature Engineering (requires EDP SCADA files in `data/scada/`) or Backend Core/DB/API Setup

---

## 1. What Is Already Implemented
- `backend/app/data_engine/validation.py` & `loader.py`: Schema validation, UTC timestamp parsing, deduplication on `(turbine_id, component_raw, timestamp)`, deterministic `FAIL-001..FAIL-028` IDs, `COMPONENT_MAP` (`HYDRAULIC_GROUP -> hydraulic`, `GENERATOR/GENERATOR_BEARING -> generator`, `GEARBOX -> gearbox`, `TRANSFORMER -> transformer`), and SCADA/alarm file discovery.
- `scripts/prepare_data.py`: Reproducible entrypoint generating `data/processed/failure_label_audit.csv` (28 rows) and `data/processed/failure_audit_summary.json`.
- `docs/data_dictionary.md` & `docs/decisions.md`: Documented 28-row audit, 5 turbines (`T01, T06, T07, T09, T11`), 5-to-4 component mapping (`DEC-001`), experimental classifier status (`DEC-002`), and deterministic IDs (`DEC-003`).
- `backend/requirements.txt` & `requirements-dev.txt`: Dependency manifests added; `pytest` installed.
- `backend/tests/test_data_formatting.py`: 4/4 unit tests passing.
- `train.ipynb`: Initial notebook audit preserved.

## 2. What Is Only an Empty Placeholder (142 files, 0 B)
- `backend/`: All modules (`app/main.py`, `api/v1/*`, `core/*`, `database/*`, `schemas/*`, `services/*`, `data_engine/*`, `ml_engine/*`, `ai_engine/*`, `recommendation_engine/*`, `workflow/*`, `integrations/servicenow/*`, `analytics/*`, `tests/*`, `requirements.txt`, `alembic.ini`) are 0 B.
- `backend/models/`: `baseline_regressor.joblib`, `isolation_forest.joblib`, `feature_config.json` are 0 B.
- `frontend/`: All files (`package.json`, `vite.config.js`, `index.html`, `src/**`) are 0 B.
- `scripts/`: `prepare_data.py`, `train_models.py`, `seed_database.py`, `run_demo.py` are 0 B.
- `data/`: `processed/features.parquet`, `processed/scada_clean.parquet`, `sample/demo_data.csv` are 0 B; `data/alarms/` and `data/scada/` are empty directories.
- `docs/` & root configs: `docs/*.md`, `README.md`, `docker-compose.yml`, `.env.example`, `requirements-dev.txt` are 0 B.

## 3. Data Artifact Trustworthiness
- **Trustworthy:** `Combined-Failure-Logbook-2016-2017.xlsx` and `data/processed/failure_label_audit.csv` (verified 28 rows, clean timestamps, no nulls).
- **Not usable:** `features.parquet`, `scada_clean.parquet`, `demo_data.csv`, and `backend/models/*` are 0 B placeholders.

## 4. Dataset Completeness & Environment Blockers
- **Critical Data Blocker:** EDP SCADA telemetry files (`data/scada/` or `data/raw/scada/`) and event/alarm logs (`data/alarms/`) are **missing**. The ML pipeline (Isolation Forest, Expected Power Regressor, and exploratory classifiers) cannot be trained on real telemetry until the SCADA CSV/Parquet files are placed in `data/scada/` (or `data/raw/scada/`).
- **Label Support Note:** Only 28 failure events exist across 5 components (`GEARBOX`: 4, `TRANSFORMER`: 3), so multi-class classification must remain marked `experimental`, with rule-based + historical case retrieval + RAG as primary diagnosis.
- **Environment:**
  - Python 3.13.17 installed (`pandas`, `numpy`, `scikit-learn`, `joblib`, `uvicorn`, `pyarrow`, `openpyxl` present; `fastapi`, `sqlalchemy`, `alembic`, `pydantic`, `xgboost`, `catboost`, `shap`, `pytest`, `google-genai`, `psycopg` missing).
  - `node` and `npm` installed.
  - `psql` and `docker` not found on PATH.

## 5. Minimal Implementation Sequence
1. **Data & Environment Setup:** Add EDP SCADA + alarm logs to `data/scada/` and `data/alarms/`; install backend/ML dependencies (`backend/requirements.txt`).
2. **Dataset Audit & Preprocessing (`data_engine/` + `scripts/prepare_data.py`):** Clean SCADA, align timestamps, engineer 24h rolling features, enforce leakage-safe chronological splits + tests.
3. **ML Training & Evaluation (`ml_engine/` + `scripts/train_models.py`):** Train Isolation Forest, Expected Power RF Regressor, and exploratory RF/XGBoost/CatBoost comparison; save artifacts & `docs/model_card.md`.
4. **Hybrid Recommendation & AI Engine (`recommendation_engine/` + `ai_engine/`):** Engineering rules, historical case retrieval, document RAG, action ranker, and Gemini synthesis with uncertainty/safety constraints.
5. **Backend API & DB (`backend/app/`):** SQLAlchemy models, PostgreSQL (or SQLite fallback if local Postgres is unavailable), FastAPI endpoints, approval & mock ServiceNow work-order workflow, and API/workflow tests.
6. **Frontend Integration (`frontend/`):** React + Vite operational UI (Fleet Dashboard, Turbine Details, Investigation Workspace, Recommendations, Approval, Work Orders, Analytics).
7. **End-to-End Demo & Docs (`scripts/seed_database.py`, `scripts/run_demo.py`, `docs/`):** Verify full flow and finalize documentation.
