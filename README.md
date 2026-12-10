# Insurance MLOps Project

Complete MLOps implementation based on the five supervised-learning notebooks.

## Local setup (Python 3.12)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.mlops_project.train
uvicorn src.mlops_project.main:app --reload
```

API documentation: http://localhost:8000/docs

## Docker stack

```powershell
docker compose up --build
```

Services:
- API: http://localhost:8000
- MLflow: http://localhost:5000
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000
- Alertmanager: http://localhost:9093
- Node Exporter: http://localhost:9100
- cAdvisor: http://localhost:8085
- Elasticsearch: http://localhost:9200
- Kibana: http://localhost:5601
- Airflow: http://localhost:8081 (airflow / airflow)

### What each service is used for

- **API (FastAPI)**: serves predictions (`/predict`), health (`/health`), drift checks (`/drift`) and metrics (`/metrics`).
- **MLflow**: tracks training runs, compares models, and registers the selected model version.
- **Prometheus**: scrapes application metrics (request count and prediction latency).
- **Grafana**: visualizes dashboards for latency, traffic, and model-serving health.
- **Alertmanager**: sends alerts when Prometheus rules are triggered (for example high p95 latency).
- **Elasticsearch**: stores logs for search and analysis.
- **Kibana**: explores Elasticsearch logs (errors, spikes, request patterns).
- **Airflow**: schedules and orchestrates weekly retraining and drift checks.

### Recommended usage flow

1. Train and compare models in **MLflow**.
2. Serve the selected model through the **API**.
3. Monitor runtime metrics with **Prometheus + Grafana**.
4. Receive incidents through **Alertmanager**.
5. Investigate logs with **Elasticsearch + Kibana**.
6. Automate retraining and drift checks with **Airflow**.

### Elasticsearch logging pipeline

The API now ships structured JSON logs directly to Elasticsearch.

- Logger name: `mlops.api`
- Default index: `insurance-api-logs`
- Main fields: `@timestamp`, `event`, `path`, `method`, `status_code`, `duration_ms`, `client_ip`, `predicted_charges`, `error`
- Config via env vars:
  - `ELASTICSEARCH_LOGS_ENABLED` (`true` by default)
  - `ELASTICSEARCH_URL` (`http://elasticsearch:9200` in Docker)
  - `ELASTICSEARCH_INDEX` (`insurance-api-logs`)

Quick check:

```powershell
curl -X GET "http://localhost:9200/insurance-api-logs/_search?pretty"
```

In Kibana, create a Data View on `insurance-api-logs*`, then inspect events such as:
- `request_completed`
- `request_failed`
- `prediction_completed`
- `prediction_failed`
- `drift_report_generated`
- `drift_report_failed`

### If Grafana shows no graphs

1. Restart provisioning after dashboard changes:
   ```powershell
   docker compose restart grafana prometheus blackbox-exporter api
   ```
2. Generate traffic so metrics are not empty:
   ```powershell
   curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d "{\"age\":30,\"sex\":\"male\",\"bmi\":28.0,\"children\":1,\"smoker\":\"no\",\"region\":\"northwest\"}"
   ```
3. Generate one drift event so drift panels have values:
   ```powershell
   curl -X POST "http://localhost:8000/drift" -H "Content-Type: application/json" -d "[{\"age\":30,\"sex\":\"male\",\"bmi\":28.0,\"children\":1,\"smoker\":\"no\",\"region\":\"northwest\"}]"
   ```
4. Open Grafana (`http://localhost:3000`) and check dashboard **Insurance API Monitoring**.

### Infrastructure monitoring

Prometheus also collects host and Docker infrastructure metrics:

- **Node Exporter** exposes host CPU, memory, disk and network metrics.
- **cAdvisor** exposes container CPU, memory, restarts and network metrics.
- Grafana dashboard **Infrastructure Monitoring** provides the corresponding graphs.

Configured alerts include API downtime, high latency, 5xx errors, dataset drift, monitored-tool outages, host CPU/memory/disk pressure and repeated container restarts. Alertmanager sends notifications to `POST /alerts` on the API, and the payload is stored in the Elasticsearch log index.

## CI/CD

GitHub Actions validates linting, tests and Docker Compose. Azure Pipelines provides the equivalent Azure DevOps job. Extend deployment stages with ACR/AKS or Azure Container Apps credentials.

## Retraining, validation and drift

Training now evaluates multiple models inspired by the notebooks (Linear Regression, Ridge, Lasso, ElasticNet, Decision Tree, KNN, Dummy baseline), selects the best by validation R2, retrains it, then logs final test metrics in MLflow before registering the model.

### Automated retraining every five minutes

The `insurance_five_minute_training` Airflow DAG is scheduled with `*/5 * * * *`. For each run:

1. `POST /train` retrains the model, logs the experiment in MLflow, saves `model.joblib`, and registers a new model version.
2. The new registered version receives the MLflow alias `champion`.
3. `POST /drift/check` compares the current dataset against `artifacts/reference.parquet` and returns an Evidently report.

A manual retraining test can be started with:

```powershell
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/train"
```

Airflow is available at `http://localhost:8081` with `airflow` / `airflow`. The `/drift` endpoint remains available for custom submitted observations.
