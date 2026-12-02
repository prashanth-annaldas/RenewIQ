# RenewIQ — Engineering Decisions Log

## DEC-001: Canonical 4-Class Component Mapping
- **Decision:** Map `GENERATOR_BEARING` (6) and `GENERATOR` (7) to canonical `generator` (13), while retaining `component_raw` for full traceability and case-level retrieval.
- **Reason:** Aligns with the 4-class target (`hydraulic`, `generator`, `gearbox`, `transformer`) and avoids splitting an already tiny 28-event dataset into 5 ultra-sparse classes.

## DEC-002: Exploratory Status for Multi-Class Classification
- **Decision:** With only 28 confirmed failures (`gearbox`: 4, `transformer`: 3), multi-class ML classification must be marked `experimental` at runtime and never presented as production-grade.
- **Reason:** Insufficient independent failure support for reliable 4-class generalization; hybrid rules + historical case retrieval + RAG serve as the primary diagnostic backbone.

## DEC-003: Deterministic Chronological Event IDs
- **Decision:** Assign `FAIL-001` through `FAIL-028` after sorting by UTC `timestamp` and deduplicating on `(turbine_id, component_raw, timestamp)`.
- **Reason:** Guarantees stable references across `failure_label_audit.csv`, leakage-safe split boundaries, historical case retrieval, and database seeding.
