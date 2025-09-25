# VN Stock Signals - Minimal Flask App (MVP)

This project is a minimal, **rule-based** stock signals API for Vietnamese stocks (VNDirect example).
It **fetches EOD data** (VNDirect public endpoints), computes indicators (MA, RSI, MACD, ATR),
and returns **recommendations** for 3–6 months, 12 months, and 3+ years.

## Endpoints
- `GET /analyze/<ticker>` - analyze single ticker (optional query `start` and `end`)
- `POST /analyze_batch` - payload `{"tickers": ["REE","VNM"], "start": "...", "end": "..."}`

## How to deploy
1. Upload to GitHub.
2. Deploy to Render (or any Python host).
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app`

## Notes & limitations
- Uses public VNDirect endpoints as example; you should obtain licensed data for production.
- Recommendation logic is rule-based and explainable; not a guaranteed trading strategy.
- Tune weights/thresholds and add transaction cost, slippage, backtesting before live use.
