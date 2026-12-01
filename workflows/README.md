# GridSense AI — n8n Automation Workflow

## Workflow File
- [`gridsense_anomaly_monitor_n8n.json`](gridsense_anomaly_monitor_n8n.json): **GridSense AI — Scheduled Forecast & Anomaly Alert Workflow**

## Flow Summary
1. **Hourly Grid Check Trigger (`scheduleTrigger`)**: Runs every 1 hour.
2. **Fetch Recent Grid Anomalies (`httpRequest`)**: Queries `GET $GRIDSENSE_API_URL/anomalies/recent?limit=10` (defaults to `http://host.docker.internal:8001`).
3. **Significant Anomalies Found? (`if`)**: Branches when `total_flagged_in_holdout > 0`.
4. **Build Structured Report (`code`)**: Formats summary payload with the latest 3 anomalous timestamps and appends an explicit operational disclaimer (*"Statistical MAD alerts require meter verification before fault classification"*).
5. **Optional Approved Notification (`httpRequest`, `disabled: true`)**: Disabled dry-run webhook (`$APPROVED_WEBHOOK_URL`) so no external notification fires unless an operator configures and enables it.

## Importing into n8n
```bash
# 1. Start the GridSense FastAPI service
uvicorn api.main:app --host 0.0.0.0 --port 8001

# 2. Open n8n -> Workflows -> Import from File -> gridsense_anomaly_monitor_n8n.json
# 3. Set environment variable GRIDSENSE_API_URL (and APPROVED_WEBHOOK_URL if enabling notifications)
```
