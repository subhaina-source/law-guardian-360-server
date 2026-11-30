# Law Guardian 360 server

Runs both Law Guardian 360 backends on one free Render web service:

- `/` - full version
- `/phase1` - FYP Phase 1

This repo only holds the launcher. The backends' code, law data, settings and databases are kept in
private Hugging Face datasets; `launcher.py` downloads them on start and backs the databases up
while running. Environment: `HF_TOKEN`, `FULL_DATA_REPO`, `PHASE1_DATA_REPO`.
