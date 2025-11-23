## Food Price Early-Warning Dashboard (Backend)

BigQuery anomaly detector plus a Gemini-powered summary and an event/SDG graph. The UI shows month-over-month price spikes, a risk summary, and an interactive events-to-SDG network.

### Setup
```bash
# From the backend directory
python -m venv venv
source venv/bin/activate             # Windows: .\venv\Scripts\activate
pip install -r requirements.txt

# Credentials
export GOOGLE_APPLICATION_CREDENTIALS=keys/service-account.json

# BigQuery target
export BQ_PROJECT=datathon-479103
export BQ_DATASET=food_prices
export BQ_TABLE=food_price_index_v2
export DATA_SCHEMA=legacy

# Gemini model (use one your project can access)
export GENAI_MODEL=gemini-2.0-flash

# Optional: Google Custom Search for event links
export CSE_API_KEY=...
export CSE_CX=95bd39a2b88284739

# Run
python app.py
```

### Notes
- Do not commit secrets: keep `keys/service-account.json`, API keys, and `.env` out of git.
- The dataset and table names above assume your FAO food price table (`food_price_index_v2`) in the `food_prices` dataset. Adjust if you use a different table.
