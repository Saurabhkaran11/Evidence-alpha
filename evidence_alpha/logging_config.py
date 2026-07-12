import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

AUTHORIZATION_PATTERN = re.compile(
    r"(?i)authorization\s*[:=]\s*(?:bearer\s+)?[^\s,;]+"
)
SECRET_PATTERN = re.compile(
    r"(?i)(api[_ -]?key|authorization|bearer(?:\s+token)?|secret|password)"
    r"(\s*[:=]\s*|\s+)([^\s,;]+)"
)


def redact(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    without_authorization = AUTHORIZATION_PATTERN.sub(
        "Authorization: [REDACTED]", value
    )
    return SECRET_PATTERN.sub(
        lambda match: f"{match.group(1)}{match.group(2)}[REDACTED]",
        without_authorization,
    )


class SecretRedactionFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(redact(item) for item in record.args)
        elif isinstance(record.args, dict):
            record.args = {key: redact(value) for key, value in record.args.items()}
        return True


class StructuredFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "message": redact(record.getMessage()),
            },
            ensure_ascii=False,
        )


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.addFilter(SecretRedactionFilter())
    handler.setFormatter(StructuredFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)
