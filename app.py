from flask import Flask, jsonify, request
from utils import fetch_ohlc_vndirect, compute_indicators, generate_recommendations, safe_parse_date
import pandas as pd

app = Flask(__name__)

@app.route("/")
def home():
    return "VN Stock Signals API - running"

@app.route("/analyze/<ticker>", methods=["GET"])
def analyze(ticker):
    """
    Analyze one ticker and return indicators + recommendations
    Query params (optional):
      start (YYYY-MM-DD) - default 1 year ago
      end (YYYY-MM-DD) - default today
    """
    start = request.args.get("start")
    end = request.args.get("end")
    # default dates
    end = safe_parse_date(end)
    start = safe_parse_date(start, default_years=3, end=end)  # default 3 years history
    # fetch OHLCV
    df = fetch_ohlc_vndirect(ticker, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    if df is None or df.empty:
        return jsonify({"error": "No data found", "ticker": ticker}), 404
    df = compute_indicators(df)
    rec = generate_recommendations(df, ticker)
    return jsonify(rec)

@app.route("/analyze_batch", methods=["POST"])
def analyze_batch():
    """
    POST JSON: {"tickers": ["REE","VNM", ...]}
    Returns dict of ticker -> analysis
    """
    body = request.get_json(force=True)
    tickers = body.get("tickers") or []
    if not isinstance(tickers, list) or len(tickers)==0:
        return jsonify({"error":"Provide JSON with key 'tickers' as a list"}), 400
    results = {}
    for t in tickers:
        try:
            start = body.get("start")
            end = body.get("end")
            end = safe_parse_date(end)
            start = safe_parse_date(start, default_years=3, end=end)
            df = fetch_ohlc_vndirect(t, start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
            if df is None or df.empty:
                results[t] = {"error":"no data"}
                continue
            df = compute_indicators(df)
            results[t] = generate_recommendations(df, t)
        except Exception as e:
            results[t] = {"error": str(e)}
    return jsonify(results)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
