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

## Training & Daily Advisory

```bash
# 透過 google-colab-cli 租用 Colab GPU 進行 Walk-Forward 訓練（--dry-run 可先預覽指令）
uv run stockcli train --market tw --gpu L4 --dry-run
uv run stockcli train --market all --gpu L4

# 或於本機 CPU 訓練測試
uv run stockcli train --market us --local

# 開盤後一小時推論、確定性風控、兩階段 Gemini 分析與 Discord 推播
uv run stockcli run --market tw --dry-run
uv run stockcli run --market us

# 檢視 SQLite 預測日誌之滾動績效與漂移監控
uv run stockcli report --market tw --window 20

# 與 GCS 雙向同步設定、預測日誌與正式版模型權重
uv run stockcli sync push --include-journal --include-artifacts
uv run stockcli sync pull --include-journal --include-artifacts
```

## Container & GCP Deployment

```bash
# 輕量 CPU 推論容器（僅含 inference + gcs，不含 PyTorch）
docker build -t stockpulse:latest .

# 部署 Cloud Run Jobs + 雙時區 Cloud Scheduler (Asia/Taipei 10:00 / America/New_York 10:30)
PROJECT_ID=<gcp-project> GCS_BUCKET=<gcs-bucket> ./deploy/gcp_setup.sh
```
