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
- Elasticsearch: http://localhost:9200
- Kibana: http://localhost:5601
- Airflow: http://localhost:8080 (airflow / airflow)

## CI/CD

GitHub Actions validates linting, tests and Docker Compose. Azure Pipelines provides the equivalent Azure DevOps job. Extend deployment stages with ACR/AKS or Azure Container Apps credentials.

## Retraining, validation and drift

Training now evaluates multiple models inspired by the notebooks (Linear Regression, Ridge, Lasso, ElasticNet, Decision Tree, KNN, Dummy baseline), selects the best by validation R2, retrains it, then logs final test metrics in MLflow before registering the model. The weekly Airflow DAG runs this pipeline and checks drift. The `/drift` API endpoint generates an Evidently report from submitted observations.
