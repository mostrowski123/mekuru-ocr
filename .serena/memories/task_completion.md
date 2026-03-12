# Task completion checklist
- Run the relevant pytest coverage, usually `./.venv/Scripts/python.exe -m pytest tests` from the repo root on Windows.
- If endpoint behavior changed, verify README or config docs still match the implementation.
- Avoid loading OCR models in tests; preserve the existing pattern of setting `settings.load_models_on_startup = False` when using `TestClient`.
- Check `git diff` and `git status --short` before handing work back.
