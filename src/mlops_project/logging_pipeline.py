"""Pipeline de logs JSON vers la console et Elasticsearch."""

import logging
import sys
from datetime import datetime, timezone

import httpx
from pythonjsonlogger import jsonlogger

from .config import ELASTICSEARCH_INDEX, ELASTICSEARCH_LOGS_ENABLED, ELASTICSEARCH_URL, LOG_LEVEL


class ElasticsearchLogHandler(logging.Handler):
    """Envoie les enregistrements applicatifs vers un index Elasticsearch."""

    def __init__(self, base_url: str, index: str, timeout_seconds: float = 1.0):
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self.index = index
        self.client = httpx.Client(timeout=timeout_seconds)

    def emit(self, record: logging.LogRecord) -> None:
        payload = {
            "@timestamp": datetime.now(timezone.utc).isoformat(),
            "logger": record.name,
            "level": record.levelname,
            "message": record.getMessage(),
        }

        for field in (
            "event",
            "path",
            "method",
            "status_code",
            "duration_ms",
            "client_ip",
            "predicted_charges",
            "alert_name",
            "severity",
            "alert_status",
            "summary",
            "selected_model",
            "model_run_id",
            "registered_model_version",
            "error",
        ):
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value

        try:
            response = self.client.post(f"{self.base_url}/{self.index}/_doc", json=payload)
            response.raise_for_status()
        except Exception as exc:
            sys.stderr.write(f"[logging] failed to ship log to Elasticsearch: {exc}\n")

    def close(self) -> None:
        self.client.close()
        super().close()


def configure_api_logger() -> logging.Logger:
    """Configure un logger JSON pour l'API et active l'export Elasticsearch."""
    logger = logging.getLogger("mlops.api")
    if logger.handlers:
        return logger

    logger.setLevel(LOG_LEVEL.upper())
    logger.propagate = False

    formatter = jsonlogger.JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s %(event)s %(path)s %(method)s %(status_code)s %(duration_ms)s %(client_ip)s %(predicted_charges)s"
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if ELASTICSEARCH_LOGS_ENABLED:
        elastic_handler = ElasticsearchLogHandler(
            base_url=ELASTICSEARCH_URL,
            index=ELASTICSEARCH_INDEX,
        )
        elastic_handler.setFormatter(formatter)
        logger.addHandler(elastic_handler)

    return logger
