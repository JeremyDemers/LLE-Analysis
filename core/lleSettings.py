"""Small shared state used by the capture worker and Socket.IO progress task.

The application intentionally supports one hardware analysis at a time. Access to
starting a run is serialized in ``app.py``.
"""

messages: list[str] = []
run_status: list[str] = []
