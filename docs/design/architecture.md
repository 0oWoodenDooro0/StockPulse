# Stock Prediction & Post-Open Gemini Advisory System — Design & Implementation Plan

> 本文件彙整 `/grill-me` 訪談所確認之全部需求、架構邊界、ML 防資料洩漏規範、`google-colab-cli` GPU 訓練工作流、兩段式 Gemini API 分析管線、以及分階段實作藍圖。

---

## 1. 系統定位與已確認需求總覽

| 維度 | 確認決策 |
| --- | --- |
| **系統定位** | 完全獨立之 Python 專案（不接進 Luna），純個人研究與決策輔助，人工下單 |
| **支援市場與排程** | 台股（TWSE/TPEx，開盤 09:00 → **10:00 `Asia/Taipei`**）與美股（NYSE/NASDAQ，開盤 09:30 → **10:30 `America/New_York`**，自動處理 DST 與休市日曆） |
| **標的範圍** | 設定檔管理之固定自選股清單（台美股合計約 10–30 檔）+ 獨立持倉狀態 |
| **預測目標** | 短波段 **1–5 個交易日**漲跌機率與預期報酬區間，以開盤後一小時作為早盤確認與進出場參考 |
| **資料來源** | 免費公開資料為主：`yfinance`（美股 + 歷史日線 + 盤中快照）、TWSE/TPEx 公開介面（台股早盤即時量價）、FinMind 免費額度（台股三大法人籌碼、融資融券），搭配本地/GCS 快取與退避重試 |
| **自訓練模型** | **GBDT（LightGBM / CatBoost）+ PyTorch 時序模型（PatchTST / GRU）集成**；以台美大型成分股池（如台灣50/中型100 + S&P100/Nasdaq100 + 自選股）擴充訓練樣本，採嚴格 Walk-forward 驗證；推論時 PyTorch 模型匯出 **ONNX** 減小容器體積 |
| **訓練執行** | 純手動觸發，透過官方 **`google-colab-cli`** 呼叫 Google AI Pro 的 Colab GPU（T4/L4/A100）一次性訓練，驗證通過後下載版本化模型權重並立即釋放 runtime |
| **Gemini API 層** | 兩段式（皆使用 `google-genai` SDK，型號可透過環境變數配置）：<br>1. **Flash + Google Search Grounding**：彙整當日重大新聞、法說/財報催化劑與情緒<br>2. **Pro + Structured Output (JSON Schema)**：綜合模型預測、SHAP 特徵歸因、持倉損益、硬性風控邊界與新聞催化劑，產出操作建議 |
| **持倉與設定管理** | YAML 設定檔（持倉、自選股、風控參數）+ 簡易 CLI（`stockcli portfolio/watchlist/sync`），支援本機與 GCS 雙向同步 |
| **風控與績效覆盤** | 內建硬性停損/停利/單檔倉位上限護欄；SQLite 預測日誌自動於 1/5 個交易日後回填實際報酬，每週五附帶模型勝率與漂移監控報告，提示何時應觸發 Colab 重訓 |
| **通知推播** | Discord Webhook（Rich Embed 卡片與自動分段） |
| **開發與部署** | 混合開發：先於本機 CLI 跑通全流程，透過抽象儲存層（Local FS / GCS）打包成單一輕量 Docker 容器，可一鍵部署至 **GCP Cloud Run Jobs + Cloud Scheduler**（GCP 費用預估 NT$ 0–30/月，含 Gemini API 總計壓在 NT$ 150/月以內） |
| **專案位置** | `/home/user/IdeaProjects/<ProjectName>`（待確認命名，暫擬 `StockPulse`） |

---

## 2. 系統整體架構

```mermaid
flowchart TD
    subgraph Offline["離線手動訓練管線 (On-Demand)"]
        CLI_TRAIN["stockcli train --market all --gpu L4"] --> DATA_POOL["抓取台美成分股池 + 自選股歷史資料\n(yfinance + FinMind)"]
        DATA_POOL --> COLAB["google-colab-cli\n(colab run --gpu L4)"]
        COLAB --> MODELS["LightGBM / CatBoost + PyTorch PatchTST/GRU\nWalk-forward CV + ONNX 匯出"]
        MODELS --> GATE{"驗證門檻通過?\n(IC / AUC / Sharpe 優於基準)"}
        GATE -->|是| ARTIFACTS["版本化模型權重 + Scaler + Metadata\n(Local / GCS)"]
        GATE -->|否| REJECT["保留舊版並輸出檢討報告"]
    end

    subgraph Daily["每日開盤後一小時推論排程 (TW 10:00 TST / US 10:30 ET)"]
        SCHED["Local systemd / GCP Cloud Scheduler"] --> JOB["stockcli run --market tw|us"]
        JOB --> CAL{"交易日曆檢查\n(休市則跳過)"}
        CAL -->|開市| INTRADAY["抓取早盤 1h 盤中快照 +\n近 120 日歷史資料與籌碼"]
        INTRADAY --> FEAT["特徵工程\n(對齊無未來函數之特徵管線)"]
        FEAT --> INF["本地/容器 CPU 推論\n(LightGBM + CatBoost + ONNX Runtime)\n輸出 1d/5d 機率、預期報酬與 SHAP Top 特徵"]
        INF --> RISK["確定性風控引擎\n計算持倉未實現損益、倉位占比、\n是否觸及硬性停損/停利線"]
        RISK --> GEM1["Gemini Stage 1 (Flash + Search Grounding)\n檢索當日新聞/法說/總經催化劑"]
        GEM1 --> GEM2["Gemini Stage 2 (Pro + Structured Output)\n綜合模型 + 風控 + 新聞產出 JSON 建議"]
        GEM2 --> STORE["寫入預測日誌 (SQLite/GCS) +\n自動回填 1d/5d 前歷史預測績效"]
        STORE --> DISCORD["Discord Webhook\n發送 Rich Embed 建議卡片\n(週五附帶模型漂移週報)"]
    end

    ARTIFACTS -.-> INF
    CONFIG["portfolio.yaml + watchlist.yaml + risk.yaml"] -.-> RISK
    CONFIG -.-> JOB
```

---

## 3. 核心技術設計細節

### 3.1 資料抽象層與無資料洩漏特徵工程
- **市場資料介面 (`MarketDataProvider`)**：
  - `USMarketProvider`：`yfinance` 歷史日線 + 開盤後一小時盤中 5m/15m 聚合（計算開盤後 1 小時漲跌幅、早盤高/低點位置、相對過去 20 日同時段之預估量比）。
  - `TWMarketProvider`：`yfinance`（`.TW` / `.TWO`）歷史日線 + TWSE/TPEx 公開即時報價介面取得 10:00 盤中價量 + `FinMind`（免費 API）抓取日線三大法人買賣超與融資融券餘額。
  - **交易日曆**：使用 `exchange_calendars`（`XTAI` 台股、`XNYS` 美股）精準避開國定假日與半日市。
- **防未來函數 (Anti-Leakage) 規範**：
  1. **嚴格時間切分**：所有標準化器（`StandardScaler` / `RobustScaler`）只在每個 Walk-forward training fold 內 `fit`，絕不對全資料集做統計。
  2. **盤中特徵對齊**：訓練日線模型時，只使用 `t-1` 收盤已可得之籌碼/日線特徵 + `t` 日開盤價（跳空幅度 `open_t / close_{t-1} - 1`）；而開盤後 1 小時的盤中動能（`price_1h / open_t - 1`、早盤預估量比）獨立作為「盤中確認訊號」與近期 1h 歷史資料特徵（或於特徵中明確區分 `eod_model_score` 與 `intraday_confirmation`），避免訓練用收盤價、推論用 10:00 價造成的 **Train-Serve Skew**。
  3. **標籤定義**：以未來 1 日與 5 日相對大盤超額報酬（Alpha：`ret_stock - ret_benchmark`，台股基準 `^TWII`、美股基準 `^GSPC`）為主要預測目標，降低大盤單邊牛熊造成的偏差，同時保留絕對漲跌機率供操作直覺參考。

### 3.2 自訓練模型與 `google-colab-cli` GPU 工作流
- **訓練樣本池**：為避免只訓練 10–30 檔自選股造成嚴重過擬合，訓練時自動合併「台股核心池（台灣 50 + 中型 100 代表股）」、「美股核心池（S&P 100 / Nasdaq 100 代表股）」與使用者的自選股清單，並依市場分模型（`tw_ensemble`、`us_ensemble`，因台股含籌碼特徵且漲跌幅限制不同）。
- **雙分支集成架構**：
  - **Branch A（表格型 GBDT）**：LightGBM + CatBoost，輸入技術面（多週期報酬、波動率 ATR、均線乖離、RSI/MACD、成交量異常）、跨標的截面排名特徵（Cross-sectional rank）、大盤/VIX 狀態特徵、台股籌碼特徵；可輸出精確的 **SHAP Top-5 驅動因子**供 Gemini 解讀。
  - **Branch B（PyTorch 時序模型）**：輕量 **PatchTST / Bidirectional GRU with Attention**，輸入過去 60 個交易日的多變量正規化 OHLCV + 報酬序列；訓練後匯出為 `model.onnx`（推論容器僅需 `onnxruntime`，無須安裝數 GB 的 PyTorch）。
  - **Meta-Blender（集成層）**：以 Out-of-Fold (OOF) Walk-forward 預測結果訓練線性/Logistic Meta-learner（附校準 `CalibratedClassifierCV`），輸出經機率校準的 `p_up_1d`, `p_up_5d`, `expected_return_5d`, `uncertainty`。
- **`google-colab-cli` 一鍵訓練流程**：
  ```bash
  # 1. 本地準備並快取最新訓練資料集（或由 Colab 直接抓取）
  stockcli train --market tw --gpu L4
  ```
  - 內部封裝 `google-colab-cli`（支援 `colab run --gpu L4 ...` 一次性自動開關機，或 `colab new / exec / download / stop` 加上 `try...finally` 確保異常也會執行 `colab stop` 不浪費 compute units）。
  - 訓練腳本輸出：`artifacts/<market>/<version>/`（含 `lgbm.txt`, `catboost.cbm`, `seq_model.onnx`, `meta.pkl`, `scaler.pkl`, `feature_schema.json`, `walkforward_report.json`）。
  - **升級門檻 (Promotion Gate)**：新模型在 Walk-forward OOS 測試集的 Information Coefficient (IC) / Brier Score / 方向準確率不低於門檻時才更新 `active_version.json`（並可選擇同步上傳至 GCS）。

### 3.3 確定性風控層與兩段式 Gemini API 管線
> **核心原則：數學算術與風控底線全部由確定性 Python 程式碼計算，絕不交給 LLM 自行心算。**

1. **確定性持倉與風控前置計算 (`RiskEngine`)**：
   - 讀取 `portfolio.yaml`（各標的持股數、均價、幣別）與 `risk.yaml`（預設停損線如 `-8%`、移動停利回撤如 `-6%`、單檔最大倉位占比如 `20%`、單檔個別覆寫規則）。
   - 以開盤後一小時即時價格計算：未實現損益金額/百分比、距停損線距離、是否觸發 `STOP_LOSS_BREACHED` / `TRAILING_STOP_HIT` / `OVERWEIGHT` 硬性旗標。
2. **Gemini Stage 1 — 新聞與事件檢索 (`GEMINI_NEWS_MODEL`，預設 Flash)**：
   - 啟用 **Google Search Grounding**，針對當日開盤市場之總經頭條與自選/持股標的批次查詢近 24–72 小時重大事件（財報、法說、營收、評等調整、重大利空/利多），回傳結構化摘要、來源連結與情緒分數（`-2` ~ `+2`）。
3. **Gemini Stage 2 — 綜合決策建議 (`GEMINI_SYNTHESIS_MODEL`，預設 Pro)**：
   - 關閉不必要的搜尋（避免重複扣搜尋額度），輸入完整結構化 Context：模型預測分數與校準機率、SHAP Top-5 驅動特徵、早盤 1h 價量確認訊號、確定性風控狀態與硬性旗標、Stage 1 新聞催化劑。
   - 強制輸出 **Pydantic JSON Schema (Structured Output)**：
     - 市場總覽（大盤氛圍、重大風險提示）
     - 持倉部位建議（每檔動作：`HOLD` / `ADD` / `TRIM` / `STOP_LOSS`、信心度、理由、關鍵價位、模型與新聞是否分歧之警示）
     - 觀察名單建議（`BUY_WATCH` / `WAIT` / `AVOID`、觸發條件）
     - 強制規則：若確定性風控觸發 `STOP_LOSS_BREACHED`，Gemini **不得**建議 `ADD`（程式端亦做 post-validation 雙重攔截）。

### 3.4 預測日誌、自動對帳與模型漂移監控
- 每次執行將 `(run_id, timestamp, market, symbol, price_1h, model_version, p_up_1d, p_up_5d, expected_return_5d, recommended_action, news_sentiment)` 寫入 `journal.db`（SQLite；上雲時於 Job 啟動/結束時與 GCS 同步）。
- 每次排程啟動時順便掃描尚未結算的 1 日前與 5 日前紀錄，自動抓取實際收盤價回填 `actual_ret_1d` / `actual_ret_5d` 與方向命中率。
- **每週五報表**：計算近 20 個交易日滾動勝率、預測機率校準誤差 (Brier Score) 與資訊係數 (IC)；若低於警戒線，在 Discord 卡片醒目標記 **「⚠️ 模型準確率出現漂移，建議執行 `stockcli train` 透過 Colab 重訓」**。

### 3.5 專案目錄結構（規劃）

```text
/home/user/IdeaProjects/StockPulse/
├── AGENTS.md
├── pyproject.toml              # uv / Python 3.12+，分離 [inference] 與 [train] 依賴
├── Dockerfile                  # 輕量推論容器 (<500MB，僅含 inference + onnxruntime)
├── config/
│   ├── watchlist.example.yaml  # 台美股自選清單與基準指數
│   ├── portfolio.example.yaml  # 持倉部位（正式檔 .gitignore）
│   └── risk.example.yaml       # 硬性停損/停利/倉位風控規則
├── src/stockpulse/
│   ├── cli.py                  # Typer CLI: run / train / portfolio / watchlist / sync / report
│   ├── config.py               # Pydantic Settings + YAML 載入與驗證
│   ├── storage/                # LocalStorage / GcsStorage 統一介面
│   ├── market/                 # yfinance / TWSE / FinMind providers + 交易日曆
│   ├── features/               # 無洩漏特徵工程 + 截面排名 + 早盤 1h 確認特徵
│   ├── training/               # Colab 獨立訓練腳本、Walk-forward CV、ONNX 匯出、Colab CLI 封裝
│   ├── inference/              # 模型載入、GBDT+ONNX 推論與 SHAP 歸因
│   ├── risk/                   # 確定性損益計算與硬性風控護欄
│   ├── llm/                    # 兩段式 Gemini API (google-genai) + Pydantic Schema + Post-validator
│   ├── journal/                # SQLite 預測紀錄、1d/5d 自動回填與漂移偵測
│   └── notify/                 # Discord Webhook Rich Embed 與分塊器
├── deploy/
│   ├── gcp_setup.sh            # Cloud Run Jobs + Cloud Scheduler + Secret Manager 部署腳本
│   └── systemd/                # 本機備用 systemd timer 範本
└── tests/                      # 單元測試（防資料洩漏測試、風控邊界測試、Schema 與 Mock 管線測試）
```

---

## 4. 分階段實作計畫

### Phase 1：專案骨架、設定管理、市場資料層與交易日曆
- 建立 `uv` Python 3.12 專案、CLI 骨架（`stockcli`）、YAML 設定模型與 `LocalStorage` / `GcsStorage` 抽象。
- 實作 `TWMarketProvider`（`yfinance` + TWSE/TPEx + FinMind）與 `USMarketProvider`（`yfinance`）、本地快取與防限流重試、`exchange_calendars` 交易日曆判斷。
- 實作 `stockcli portfolio` / `watchlist` CRUD 與風控計算核心（含完整單元測試）。

### Phase 2：特徵工程、Walk-forward 驗證與 `google-colab-cli` GPU 訓練管線
- 實作嚴格無未來函數之特徵管線與 anti-leakage 自動化測試。
- 撰寫獨立可打包執行的 Colab 訓練程式：LightGBM + CatBoost + PyTorch PatchTST/GRU（匯出 ONNX）+ 機率校準 Meta-blender + Walk-forward 績效報告。
- 整合 `google-colab-cli`（安裝驗證、一鍵 `stockcli train --market tw|us --gpu L4`、自動下載權重與確保釋放 runtime）。

### Phase 3：本地推論、SHAP 歸因、兩段式 Gemini API 與 Discord 推播
- 實作推論引擎（LightGBM + CatBoost + ONNX Runtime + SHAP Top-5 歸因）。
- 實作兩段式 `google-genai` 客戶端（Flash Search Grounding → Pro Structured Output + 風控後驗證）。
- 實作 Discord Webhook Rich Embed 排程卡片與 `stockcli run --market tw|us --dry-run` 端對端驗證。

### Phase 4：預測日誌、自動回填績效週報與 Cloud Run 容器化
- 實作 SQLite 預測日誌、1d/5d 自動對帳回填與週五漂移監控警示。
- 撰寫多階段輕量 `Dockerfile`（ONNX 推論）、`stockcli sync`（GCS 同步）與 `deploy/gcp_setup.sh`（GCP Cloud Run Jobs + Cloud Scheduler 雙時區排程腳本）。

---

## 5. Tracked Phase 2–3 Follow-ups

1. **[Completed]** **Daily `peak_price` persistence update hook**: Implemented in `stockpulse.pipeline.run_daily_advisory` (persists updated `HoldingPosition.peak_price` to `portfolio.yaml` on non-dry-run executions whenever `price_1h > peak_price`).
2. **[Completed]** **Cross-currency FX / per-market denominator policy for `OVERWEIGHT`**: Resolved as per-market native-currency denominator (`TWD` for TW runs, `USD` for US runs) in `run_daily_advisory`.
3. **[Completed]** **20-day intraday relative volume ratio feature**: Implemented `relative_volume_1h_20d` in `stockpulse.features.build_intraday_confirmation` with `NaN` fallback when historical 1h volume samples are absent.
4. **[Deferred]** **`auto_adjust` alignment for ex-dividend daily vs intraday bars**: Align `prev_close` / daily history (`auto_adjust=True` vs `auto_adjust=False`) on ex-dividend dates so `gap_from_prev_close_pct` and daily features remain consistent with unadjusted intraday quotes.
5. **[Deferred]** **`AppSettings.data_dir` / `config_dir` wiring**: Either wire `AppSettings.data_dir` and `AppSettings.config_dir` into storage key resolution or remove the unused fields in a future cleanup.
6. **[Completed]** **Intraday fallback freshness & window completeness guards**: Added `expected_date` staleness guard and incomplete-window structured warning to `yfinance` intraday fallback.
7. **[Completed]** **FinMind margin units & missing-row handling**: Documented lots (`張`) denomination in `TWMarketProvider.fetch_margin_balance` and preserved missing `TodayBalance` / first-row changes as `NaN`.
8. **[Completed]** **Duplicate normalized `RiskConfig.overrides` key collision**: `RiskConfig` now raises `ValueError` on duplicate keys after normalization.
9. **[Deferred]** **Shared `PredictionJournal.open_from_storage` context manager**: Deduplicate `LocalStorage` vs `TemporaryDirectory` + `pull_from_storage` journal setup shared between `src/stockpulse/cli.py` (`report`) and `src/stockpulse/pipeline.py` (`_resolve_journal`).
