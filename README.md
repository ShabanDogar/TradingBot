---
title: Trading Bot v4
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: true
---

# Trading Bot v4

Multi-asset trading bot for Capital.com demo.
Uses a 3-strategy engine (EMA Bounce, MACD+SMA Pullback, RSI+MACD Confluence)
to find and execute the best setup on 1-hour candles.

## Endpoints

| Endpoint | Description |
|---|---|
| `/` | Root - service status |
| `/health` | Health check |
| `/ui` | Live dashboard |
| `/config` | Configuration |
| `/run` | Run one full trading cycle |
| `/signals/{epic}` | Raw indicator data for an asset |
| `/positions` | Open positions |
| `/strategies/scan` | Strategy analysis across all assets |
| `/strategy/analyze/{epic}` | Deep-dive strategy analysis for one asset |
| `/swing/scan` | Scan all assets for swing setups |
| `/swing/auto-execute` | Execute best swing setup |
| `/swing/positions` | Monitor open positions |

## Secrets Required

Set these in Space settings:

- `CAPITAL_API_KEY`
- `CAPITAL_IDENTIFIER`
- `CAPITAL_PASSWORD`
- `BROKER_TOKEN`
