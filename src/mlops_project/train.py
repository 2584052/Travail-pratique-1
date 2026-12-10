"""Entraînement, comparaison et journalisation du modèle de tarification."""

import argparse
import json
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet
from sklearn.linear_model import Lasso
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .config import MLFLOW_TRACKING_URI, MODEL_NAME, MODEL_PATH, REFERENCE_PATH, TARGET
from .data import load_data, validate_data


def build_pipeline(model) -> Pipeline:
    """Construit un pipeline complet avec prétraitement et estimateur."""
    numeric = ["age", "bmi", "children"]
    categorical = ["sex", "smoker", "region"]
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])


def _metrics(y_true, y_pred, prefix: str) -> dict:
    """Calcule les métriques de régression avec un préfixe de jeu de données."""
    return {
        f"{prefix}_r2": r2_score(y_true, y_pred),
        f"{prefix}_mae": mean_absolute_error(y_true, y_pred),
        f"{prefix}_rmse": mean_squared_error(y_true, y_pred) ** 0.5,
    }


def _candidate_models() -> dict:
    """Déclare les candidats testés pendant la sélection du modèle."""
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
        "ridge_alpha_1": Ridge(alpha=1.0),
        "lasso_alpha_0_1": Lasso(alpha=0.1, random_state=42, max_iter=5000),
        "elasticnet_alpha_0_1": ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42, max_iter=5000),
        "decision_tree_depth_5": DecisionTreeRegressor(max_depth=5, random_state=42),
        "knn_k9": KNeighborsRegressor(n_neighbors=9),
    }


def train(test_size: float = 0.25, validation_size: float = 0.20) -> dict:
    """Sélectionne le meilleur modèle, puis entraîne et sauvegarde la version finale."""
    frame = validate_data(load_data())
    X = frame.drop(columns=[TARGET])
    y = frame[TARGET]
    # Le jeu complet d'entraînement et de validation reste séparé du test final.
    X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    # La validation interne permet de comparer les candidats sans contaminer le test.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=validation_size, random_state=42
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("insurance-charges")
    candidates = _candidate_models()

    retraining_timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    with mlflow.start_run(run_name=f"model-selection-{retraining_timestamp}") as run:
        mlflow.log_params(
            {
                "test_size": test_size,
                "validation_size": validation_size,
                "train_rows": len(X_train),
                "validation_rows": len(X_val),
                "test_rows": len(X_test),
            }
        )

        model_report = {}
        best_model_name = None
        best_model = None
        best_val_r2 = float("-inf")

        for model_name, estimator in candidates.items():
            pipeline = build_pipeline(estimator)
            pipeline.fit(X_train, y_train)
            val_pred = pipeline.predict(X_val)
            val_metrics = _metrics(y_val, val_pred, "val")
            model_report[model_name] = val_metrics
            mlflow.log_metrics({f"{model_name}_{k}": v for k, v in val_metrics.items()})

            # R² maximal sur la validation : critère de sélection utilisé par le projet.
            if val_metrics["val_r2"] > best_val_r2:
                best_val_r2 = val_metrics["val_r2"]
                best_model_name = model_name
                best_model = estimator

        # Reprendre le jeu d'entraînement complet avant l'évaluation finale sur le test.
        final_pipeline = build_pipeline(best_model)
        final_pipeline.fit(X_train_full, y_train_full)
        test_pred = final_pipeline.predict(X_test)
        test_metrics = _metrics(y_test, test_pred, "test")

        mlflow.log_param("selected_model", best_model_name)
        mlflow.log_metric("best_val_r2", best_val_r2)
        mlflow.log_metrics(test_metrics)
        model_info = mlflow.sklearn.log_model(
            final_pipeline,
            "model",
            registered_model_name=MODEL_NAME,
        )

        # Expose the newly registered version as champion for downstream deployments.
        registered_version = getattr(model_info, "registered_model_version", None)
        if registered_version is None:
            versions = MlflowClient().search_model_versions(f"name='{MODEL_NAME}'")
            if versions:
                registered_version = max(versions, key=lambda item: int(item.version)).version
        if registered_version is not None:
            MlflowClient().set_registered_model_alias(
                MODEL_NAME,
                "champion",
                str(registered_version),
            )

        # Les artefacts locaux alimentent l'API; MLflow conserve aussi le modèle enregistré.
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(final_pipeline, MODEL_PATH)
        REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        X_train_full.to_parquet(REFERENCE_PATH, index=False)

        result = {
            "selected_model": best_model_name,
            "best_val_r2": best_val_r2,
            **test_metrics,
            "all_validation_metrics": model_report,
            "run_id": run.info.run_id,
            "registered_model_version": registered_version,
        }
        MODEL_PATH.with_suffix(".metrics.json").write_text(json.dumps(result, indent=2))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--validation-size", type=float, default=0.20)
    args = parser.parse_args()
    print(json.dumps(train(args.test_size, args.validation_size), indent=2))
