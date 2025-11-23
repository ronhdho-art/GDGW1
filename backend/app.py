# This is a Flask application that serves as an API endpoint for querying data from Google BigQuery.

# Import necessary libraries
import os
from flask import Flask, jsonify, render_template
from flask_cors import CORS
import requests
from google.cloud import bigquery
from google.api_core.exceptions import Forbidden
from google.oauth2 import service_account
from google import genai
from pathlib import Path

# Initialize the Flask-CORS app
app = Flask(__name__)
CORS(app)

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "keys/service-account.json"

# BigQuery client setup
PROJECT_ID = "datathon-479103"   # default fallback
DATASET_ID = "food_prices"
TABLE_ID = "country_month_prices"

# Allow overrides for alternate datasets/tables (e.g., World Bank RT food prices).
BQ_PROJECT = os.getenv("BQ_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT") or PROJECT_ID
BQ_DATASET = os.getenv("BQ_DATASET", DATASET_ID)
BQ_TABLE = os.getenv("BQ_TABLE", TABLE_ID)
BQ_LOCATION = os.getenv("BQ_LOCATION")  # optional region (e.g., us-central1)

# Optional Google Custom Search Engine for event links
CSE_API_KEY = os.getenv("CSE_API_KEY")
CSE_CX = os.getenv("CSE_CX")
_cse_cache = {}

def get_bq_client():
    """
    Construct a BigQuery client, preferring env vars:
    - BQ_PROJECT or GOOGLE_CLOUD_PROJECT for project
    - GOOGLE_APPLICATION_CREDENTIALS for explicit SA path
    """
    project = BQ_PROJECT
    sa_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

    if sa_path and os.path.exists(sa_path):
        creds = service_account.Credentials.from_service_account_file(sa_path)
        client = bigquery.Client(credentials=creds, project=project)
    else:
        client = bigquery.Client(project=project)

    return client, project, sa_path


# Anomaly detection query function
DATA_SCHEMA = os.getenv("DATA_SCHEMA", "legacy").lower()  # "legacy" or "worldbank"

def build_query():
    """Build a query based on the selected data schema."""
    if DATA_SCHEMA == "worldbank":
        return f"""
        WITH base AS (
          SELECT
            country,
            mkt_name AS commodity,
            DATE(DATES) AS date,
            SAFE_CAST(c_food_price_index AS FLOAT64) AS price_index
          FROM `{BQ_PROJECT}.{BQ_DATASET}.{BQ_TABLE}`
          WHERE c_food_price_index IS NOT NULL
        ),
        ordered AS (
          SELECT
            country,
            commodity,
            date,
            price_index,
            LAG(price_index) OVER (
              PARTITION BY country, commodity
              ORDER BY date
            ) AS prev_price
          FROM base
        ),
        changes AS (
          SELECT
            country,
            commodity,
            date,
            price_index,
            prev_price,
            SAFE_DIVIDE(price_index - prev_price, prev_price) * 100 AS pct_change
          FROM ordered
          WHERE prev_price IS NOT NULL
        )
        SELECT *
        FROM changes
        WHERE pct_change >= @threshold
        ORDER BY pct_change DESC
        LIMIT 50
        """

    # Legacy schema: year/month/price_index columns.
    return f"""
    WITH ordered AS (
      SELECT
        'Global' AS country,
        CAST(commodity AS STRING) AS commodity,
        DATE(date) AS date,
        SAFE_CAST(price AS FLOAT64) AS price_index,
        LAG(SAFE_CAST(price AS FLOAT64)) OVER (
          PARTITION BY CAST(commodity AS STRING)
          ORDER BY DATE(date)
        ) AS prev_price
      FROM `{BQ_PROJECT}.{BQ_DATASET}.{BQ_TABLE}`
      WHERE price IS NOT NULL AND date IS NOT NULL
    ),
    changes AS (
      SELECT
        country,
        commodity,
        date,
        price_index,
        prev_price,
        SAFE_DIVIDE(price_index - prev_price, prev_price) * 100 AS pct_change
      FROM ordered
      WHERE prev_price IS NOT NULL
    )
    SELECT *
    FROM changes
    WHERE pct_change >= @threshold
    ORDER BY pct_change DESC
    LIMIT 50
    """

def lookup_link(query):
    """Use CSE to find a relevant article link. Returns (title, url, status_msg)."""
    if not CSE_API_KEY or not CSE_CX:
        return None, None, "CSE disabled (no key/cx)"

    if query in _cse_cache:
        return _cse_cache[query]

    try:
        resp = requests.get(
            "https://www.googleapis.com/customsearch/v1",
            params={"key": CSE_API_KEY, "cx": CSE_CX, "q": query, "num": 1},
            timeout=5,
        )
        resp.raise_for_status()
        data = resp.json()
        item = (data.get("items") or [None])[0]
        if item and item.get("link"):
            title = item.get("title") or ""
            url = item["link"]
            status = "CSE hit"
            _cse_cache[query] = (title, url, status)
            return title, url, status
        status = "CSE empty result"
    except Exception as e:
        status = f"CSE lookup failed: {repr(e)}"
        print(status, flush=True)
    _cse_cache[query] = (None, None, status)
    return None, None, status

def get_latest_anomalies(threshold=10.0):
    """Query BigQuery for month-over-month price spikes >= threshold%."""
    client, project, sa_path = get_bq_client()
    query = build_query()

    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("threshold", "FLOAT64", threshold)
        ]
    )

    try:
        rows = client.query(
            query,
            job_config=job_config,
            location=BQ_LOCATION
        ).result()
        return [dict(r) for r in rows]
    except Forbidden as e:
        # Re-raise with extra context so the route can handle it nicely
        raise RuntimeError(
            f"BigQuery access denied for project={project}, "
            f"dataset={BQ_DATASET}. Creds={sa_path or 'ADC'} | {e}"
        ) from e

# Gemini/Vertex AI summaries
# Vertex requires a regional endpoint; default to us-central1 and allow overrides via env.
GENAI_PROJECT = os.getenv("GENAI_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT") or PROJECT_ID
GENAI_LOCATION = os.getenv("GENAI_LOCATION", "us-central1")
# Vertex public model IDs are versioned; default to the currently-available 2.0 Flash.
MODEL_ID = os.getenv("GENAI_MODEL", "gemini-2.0-flash-exp")


def get_genai_client():
    """Build a Gemini client using the active service account and region."""
    try:
        return genai.Client(
            vertexai=True,
            project=GENAI_PROJECT,
            location=GENAI_LOCATION
        )
    except Exception as e:
        raise RuntimeError(
            f"Gemini client init failed. project={GENAI_PROJECT}, "
            f"location={GENAI_LOCATION}, creds={os.getenv('GOOGLE_APPLICATION_CREDENTIALS')}"
        ) from e

def summarize_anomalies(anomalies):
    if not anomalies:
        prompt = """
        No major food price anomalies were detected this month.
        Provide a short, clear update centered on SDG 1 (No Poverty)
        and SDG 2 (Zero Hunger).
        """
    else:
        rows_text = "\n".join(
            f"- {a.get('country') or 'Global'} | {a.get('commodity','?')} | {a.get('date')} | "
            f"price_index={a.get('price_index', 0):.2f} | pct_change={a.get('pct_change', 0):.1f}%"
            for a in anomalies
        )

        prompt = f"""
        You are a UN analyst specializing in food security.
        Analyze the following price spikes related to SDG 1 & SDG 2:

        {rows_text}

        1. Identify the highest-risk countries/commodities.
        2. Label each as LOW, MEDIUM, or HIGH risk.
        3. Provide 3 actionable recommendations for policymakers and NGOs.
        4. Cite 1-2 recent global events or articles (name the source and month/year) that illustrate these risks.
           If you do not have current event details, explicitly say that current event data is not available.
        Keep it short, clear, and under 250 words.
        """

    client = get_genai_client()
    # Try the configured model first; fall back to known public IDs if the project
    # is missing access to the requested version.
    candidate_models = [
        MODEL_ID,
        "gemini-2.0-flash-exp",
        "gemini-2.0-flash",
        "gemini-1.5-flash-001",
        "gemini-1.5-flash",
    ]
    last_error = None
    for model in candidate_models:
        try:
            response = client.models.generate_content(
                model=model,
                contents=[prompt],
            )
            return response.text
        except Exception as e:
            last_error = e
            continue
    # Surface the final failure with context.
    raise RuntimeError(f"Gemini generation failed for models={candidate_models}: {last_error}") from last_error


def build_events(anomalies, max_events=6):
    """Create lightweight event nodes for the learn-more graph."""
    events = []
    for idx, a in enumerate(anomalies[:max_events]):
        label = f"{a.get('commodity', 'Index')} spike ({a.get('date')})"
        commodity = a.get("commodity", "index")
        raw_date = a.get("date")
        if hasattr(raw_date, "isoformat"):
            date_val = raw_date.isoformat()
        else:
            date_val = str(raw_date or "").split(" ")[0]
        pct = a.get("pct_change")
        pct_str = f"{pct:.1f}% " if isinstance(pct, (int, float)) else ""
        search_q = f"{commodity} price spike {pct_str}{date_val} news".strip()
        title, link, status = lookup_link(search_q)
        if not link:
            link = f"https://www.google.com/search?q={search_q.replace(' ', '+')}"
        events.append({
            "id": f"ev{idx+1}",
            "label": label,
            "source": title or status or "BigQuery FAO FPI",
            "sdgs": ["SDG1", "SDG2"],
            # Link to a simple search for context; replace with curated URLs if available.
            "url": link,
        })
    if not events:
        events.append({
            "id": "ev0",
            "label": "Stable prices (no major anomalies)",
            "source": "BigQuery FAO FPI",
            "sdgs": ["SDG2"],
            "url": "",
        })
    return events

# Flask API routes

@app.route("/")
def dashboard():
    """Serves the main dashboard page."""
    return render_template("dashboard.html")

@app.route("/api/anomalies")
def api_anomalies():
    try:
        anomalies = get_latest_anomalies()
        return jsonify(anomalies)
    except RuntimeError as e:
        # Log to console and return a JSON error instead of a 500 HTML traceback
        print("Error in /api/anomalies:", e, flush=True)
        return jsonify({
            "error": "BigQuery access denied or misconfigured",
            "detail": str(e),
        }), 403
    except Exception as e:
        print("Unexpected error in /api/anomalies:", repr(e), flush=True)
        return jsonify({
            "error": "Unexpected error",
            "detail": str(e),
        }), 500


@app.route("/api/summary")
def api_summary():
    try:
        anomalies = get_latest_anomalies()
        summary = summarize_anomalies(anomalies)
        events = build_events(anomalies)
    except Exception as e:
        # This will show the real error in your terminal
        print("Error in /api/summary:", repr(e), flush=True)
        summary = (
            "We detected some food price anomalies, but the AI summarizer or "
            "BigQuery access is temporarily unavailable. Please check configuration."
        )
        events = []
    return jsonify({"summary": summary, "events": events})


# # Define API endpoint for BigQuery
# @app.route("/api/bq")
# def bigquery_test():
#     client = bigquery.Client()
#     query = """
#         SELECT name, gender
#         FROM `bigquery-public-data.usa_names.usa_1910_current`
#         LIMIT 5
#         """
#     rows = client.query(query).result()

#     return {"data": [dict(r) for r in rows]}


# Main application entry point
if __name__ == "__main__":

    app.run(port=5000, debug=True)
