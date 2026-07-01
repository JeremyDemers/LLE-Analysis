#!/usr/bin/env python3
"""Local web interface for the LLE vial-analysis workflow."""

import os
import re
from dataclasses import dataclass
from email.utils import getaddresses
from pathlib import Path
from threading import Lock, Thread
from typing import Any

from dotenv import load_dotenv
from flask import Flask, render_template, request, send_from_directory, session
from flask_socketio import SocketIO
from flask_wtf.csrf import CSRFProtect

from core import lleSettings
from core.lle_go import go
from core.lleFunctions import env_value, load_toml
from core.logger_config import configure_logger

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
EXPERIMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


def _required_secret_key() -> str:
    value = os.getenv("SECRET_KEY", "").strip()
    if not value or value == "replace-with-a-random-secret":
        raise RuntimeError("Set SECRET_KEY in .env before starting the application.")
    return value


config = load_toml()
logger = configure_logger(__name__)

app = Flask(__name__)
app.secret_key = _required_secret_key()
app.config["CLIENT_FILES"] = PROJECT_ROOT / "static" / "client" / "xlsx"
csrf = CSRFProtect(app)

debug_enabled = os.getenv("FLASK_DEBUG", "").lower() in {"1", "true", "yes"}
socketio = SocketIO(
    app,
    logger=debug_enabled,
    engineio_logger=debug_enabled,
    async_mode=None,
)


@dataclass
class RuntimeState:
    vial_count: int = 0
    capture_thread: Thread | None = None
    progress_task: Any = None


runtime = RuntimeState()
runtime_lock = Lock()
stroke_dasharray = float(env_value("STROKE_DASHARRAY", "339.292"))


def progress_payload(vial_count: int, messages: list[str]) -> dict:
    """Build the browser progress event for the current capture state."""
    cancelled = "cancel" in messages
    completed = len([message for message in messages if message != "cancel"])
    remaining = max(vial_count - completed, 0)
    increment = stroke_dasharray / vial_count if vial_count else 0
    offset = (
        stroke_dasharray - (increment * completed) if vial_count else stroke_dasharray
    )
    return {
        "data": "Server generated event",
        "vials": vial_count,
        "count": "cancel" if cancelled else messages,
        "msgLen": completed,
        "vialCnt": remaining,
        "strokeDashOffset": max(offset, 0),
    }


def background_thread() -> None:
    """Publish capture progress to connected browser clients."""
    while True:
        socketio.sleep(0.2)
        with runtime_lock:
            vial_count = runtime.vial_count

        socketio.emit(
            "cell_number",
            progress_payload(vial_count, list(lleSettings.messages)),
            namespace="/socket",
        )


@socketio.on("connect", namespace="/socket")
def socket_connect() -> None:
    with runtime_lock:
        if runtime.progress_task is None:
            runtime.progress_task = socketio.start_background_task(background_thread)


def validate_email(value: str) -> bool:
    """Validate one or more comma-separated email addresses."""
    if "\r" in value or "\n" in value:
        return False
    addresses = [address for _, address in getaddresses([value]) if address]
    return bool(addresses) and all(
        address.count("@") == 1 and all(address.split("@")) for address in addresses
    )


def _render_index(error: str | None = None, status: int = 200):
    return render_template(
        "index.html", async_mode=socketio.async_mode, error=error
    ), status


@app.get("/")
def index():
    session.clear()
    return _render_index()


@app.get("/files/<string:file_name>")
def files(file_name):
    return send_from_directory(
        app.config["CLIENT_FILES"], file_name, as_attachment=True
    )


@socketio.on("cell_number", namespace="/socket")
def handle_cell_number(data) -> None:
    if not isinstance(data, dict) or data.get("count") != "cancel":
        return

    lleSettings.run_status = ["stopped"]
    lleSettings.messages = ["cancel"]
    socketio.emit(
        "cell_number",
        {"data": "Program cancelled by user", "count": "cancel"},
        namespace="/socket",
        broadcast=True,
    )


@socketio.on("disconnect", namespace="/socket")
def socket_disconnect() -> None:
    logger.info("Client disconnected")


def call_go(email: str, experiment_id: str, vial_count: int) -> None:
    try:
        lleSettings.run_status = ["running"]
        go(email, experiment_id, vial_count)
    except Exception:
        logger.exception("LLE capture failed")
        lleSettings.messages = ["cancel"]
    finally:
        lleSettings.run_status = ["stopped"]
        with runtime_lock:
            runtime.capture_thread = None


@app.post("/start")
def start():
    email = request.form.get("email", "").strip()
    experiment_id = request.form.get("expno", "").strip()

    try:
        vial_count = int(request.form.get("vials", ""))
    except ValueError:
        return _render_index("Vial count must be a whole number.", 400)

    if not validate_email(email):
        return _render_index("Enter a valid email address.", 400)
    if not 1 <= vial_count <= 48:
        return _render_index("Vial count must be between 1 and 48.", 400)
    if ".." in experiment_id or not EXPERIMENT_ID_PATTERN.fullmatch(experiment_id):
        return _render_index(
            "Experiment ID may contain only letters, numbers, periods, "
            "underscores, and hyphens.",
            400,
        )

    with runtime_lock:
        if runtime.capture_thread and runtime.capture_thread.is_alive():
            return _render_index("An analysis is already running.", 409)

        runtime.vial_count = vial_count
        lleSettings.messages = []
        capture_thread = Thread(
            target=call_go,
            args=(email, experiment_id, vial_count),
            name="lle-capture",
            daemon=True,
        )
        runtime.capture_thread = capture_thread
        capture_thread.start()

    return render_template("start.html"), 200


@app.errorhandler(404)
def page_not_found(error):
    return render_template("404.html"), 404


if __name__ == "__main__":
    logger.info("Starting LLE Analysis on %s:%s", config["host"], config["port"])
    print(
        f"LLE Analysis is running at http://{config['host']}:{config['port']} "
        "(press Ctrl+C to stop)",
        flush=True,
    )
    socketio.run(
        app,
        debug=debug_enabled,
        host=config["host"],
        port=config["port"],
        use_reloader=debug_enabled,
    )
