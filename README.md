# StockPulse

台美股短波段（1–5 個交易日）自訓練集成模型（LightGBM / CatBoost + PyTorch 時序模型 ONNX）與每日開盤後一小時 Gemini API 排程分析系統。

- 設計文件：[docs/design/architecture.md](docs/design/architecture.md)
- 領域術語：[GLOSSARY.md](GLOSSARY.md)

## Quick Start

```bash
uv sync
uv run stockcli init
uv run stockcli market status
uv run stockcli watchlist list
uv run stockcli portfolio show
```
