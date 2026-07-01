"""Email delivery for completed LLE analysis artifacts."""

import mimetypes
import smtplib
from email.message import EmailMessage
from pathlib import Path

from core.lleFunctions import env_value
from core.logger_config import configure_logger

logger = configure_logger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _project_path(value: str, default: str) -> Path:
    path = Path(value or default).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _attach(message: EmailMessage, path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Email attachment does not exist: {path}")
    content_type, _ = mimetypes.guess_type(path.name)
    maintype, subtype = (content_type or "application/octet-stream").split("/", 1)
    message.add_attachment(
        path.read_bytes(),
        maintype=maintype,
        subtype=subtype,
        filename=path.name,
    )


def send_mail(send_from, send_to, file, zip_file, zip_bbox_file, port, server):
    """Send the workbook and image archives through a configured SMTP relay."""
    if not server:
        raise ValueError("EMAIL_SERVER is not configured")

    message = EmailMessage()
    message["Subject"] = "LLE Vial Analysis"
    message["From"] = send_from
    message["To"] = send_to
    message.set_content(
        "Attached are the Excel workbook and image archives with your results."
    )

    report_dir = _project_path(env_value("XL_LOCAL_PATH", ""), "excel")
    _attach(message, report_dir / file)
    _attach(message, Path(f"{zip_file}.zip"))
    _attach(message, Path(f"{zip_bbox_file}.zip"))

    logger.info("Sending analysis results to %s", send_to)
    with smtplib.SMTP(server, int(port), timeout=30) as smtp:
        smtp.send_message(message)
