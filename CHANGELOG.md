# Changelog

All notable changes to this project are documented here. Dates are the
actual dates changes were made.

## 2026-12-17

Initial public portfolio release of Transaction Fraud Detection Platform.

### Added
- Supervised classifier plus IsolationForest anomaly detection over seeded synthetic transactions (~1% fraud), time-based evaluation with validation-window threshold selection, occlusion explanations, and a FastAPI scoring API.
- Architecture guide in `docs/architecture.md` (component map, data
  flow, design decisions, limitations).
- `Makefile` with install/test/run targets matching the README
  commands, and an MIT `LICENSE`.
- 15 tests passing, including new batch-size limit coverage for the scoring API.
