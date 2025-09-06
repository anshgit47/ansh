# Replit Stock Market Time Series Analyzer (Streamlit)
## What this project contains
- `main.py` — Streamlit app: upload CSV, visualize, train ARIMA, download forecast.
- `utils.py` — helper functions for parsing, plotting, modeling.
- `requirements.txt` — Python packages to install on Replit.
- `.replit` — run command for Replit.
- `sample.csv` — a small sample dataset.
## How to run on Replit
1. Create a new Repl (Python).
2. Upload all files from this project into the Repl.
3. In the Repl, install packages: `pip install -r requirements.txt` (or add them in the Replit package manager).
4. Run: `streamlit run main.py --server.port $PORT --server.headless true`
5. Open the Repl's webview to see the app.
## Notes
- CSV should have a Date column (or first column be date-like) and a Close (or numeric) column.
- ARIMA needs a reasonable amount of data. For experimentation use >100 rows.
