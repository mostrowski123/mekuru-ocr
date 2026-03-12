# Style and conventions
- Codebase uses straightforward Python modules with type hints such as `str | None` and `tuple[...]`.
- Docstrings are short and descriptive; endpoint and helper functions generally explain intent in one or two sentences.
- Settings live on a simple `Settings` object in `app/config.py` and are sourced directly from environment variables.
- Error handling favors FastAPI `HTTPException` with explicit status codes and clear user-facing detail messages.
- Tests are pytest-style, grouped by endpoint/service area, and rely on patching/mocking instead of loading OCR models in unit tests.
- Keep changes small and local to the relevant layer (`config`, `middleware`, `routers`, `services`, `tests`) and preserve existing naming patterns.
