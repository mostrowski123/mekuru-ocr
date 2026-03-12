# Suggested commands
- Create venv (PowerShell): `py -3.10 -m venv .venv`
- Activate venv (PowerShell): `. .\.venv\Scripts\Activate.ps1`
- Install deps: `pip install -r requirements.txt`
- Prepare OCR models: `.\.venv\Scripts\python.exe setup_models.py`
- Run server locally: `.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000`
- Run tests: `.\.venv\Scripts\python.exe -m pytest tests`
- View git status: `git status --short`
- Search code on Windows PowerShell: `Get-ChildItem -Recurse -File app,tests | Select-String -Pattern "pattern"`
