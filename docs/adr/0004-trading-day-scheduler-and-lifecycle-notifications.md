---
status: accepted
---

# In-Process XTAI Trading-Day Supervisor and Full Lifecycle Notifications

`stockcli watch` previously connected directly to Fugle without checking whether the current date is an `XTAI` trading day, without sleeping until pre-market warm-up, without a wall-clock `13:15` flatten guard or `13:30` session cutoff, and without pre-market or end-of-day Discord summaries. We decided to add an in-process `XTAI` trading-day supervisor (`stockcli serve`, plus `--once` for single-session runs) driven by `TWSessionCalendar` (`Asia/Taipei`), delivering full trading-day Discord Webhook lifecycle notifications (pre-market readiness, all intraday signals and halts, end-of-day daily summary, and system degraded/reconnect alerts) and shipping both Docker Compose and Linux `systemd` always-on deployment configurations.

## Considered Options

- External OS timers (`systemd.timer` / `cron`) triggering a single-session CLI on weekdays without an in-process supervisor loop.
- Quiet intraday notifications (only entry, exit, halt, and EOD summary) without pre-market readiness or early `OUT_OF_BALANCE` / `LVN_ALERT` embeds.
- Multi-channel notifications (Discord + Telegram) upfront.

## Consequences

- `stockcli serve` behaves consistently across local machines, Linux `systemd`, and Docker Compose while automatically skipping weekends and Taiwan exchange holidays via `exchange_calendars` (`XTAI`); `--once` retains compatibility for users who prefer external timers.
- A wall-clock `13:15 Asia/Taipei` supervisor guard triggers `SymbolAuctionEngine.check_eod_flatten` even if no trade tick arrives during the flatten window, and a `13:30 + grace` session boundary cleanly closes the stream and emits the daily summary before sleeping until the next trading day, while leaving `SymbolAuctionEngine` and `BacktestRunner` strictly zero-lookahead.
- Application configuration remains strictly environment variables (`STOCKPULSE_*`) and CLI flags with zero application `.yaml` config files; only root-level container orchestration (`docker-compose.yml`) is added for deployment.
