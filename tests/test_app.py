import os
import unittest
from unittest.mock import patch

os.environ.setdefault("SECRET_KEY", "test-only-secret")
os.environ.setdefault("stroke_dasharray", "339.292")

import app as application


class FakeThread:
    def __init__(self, target, args, name, daemon):
        self.target = target
        self.args = args
        self.name = name
        self.daemon = daemon
        self.started = False

    def start(self):
        self.started = True

    def is_alive(self):
        return self.started


class AppRouteTests(unittest.TestCase):
    def setUp(self):
        application.app.config.update(TESTING=True, WTF_CSRF_ENABLED=False)
        application.runtime.capture_thread = None
        self.client = application.app.test_client()

    def test_start_is_post_only(self):
        self.assertEqual(self.client.get("/start").status_code, 405)

    def test_cancel_progress_is_sent_as_a_scalar_event(self):
        payload = application.progress_payload(2, ["cancel"])
        self.assertEqual(payload["count"], "cancel")
        self.assertEqual(payload["vialCnt"], 2)

    def test_start_rejects_invalid_input(self):
        response = self.client.post(
            "/start",
            data={"email": "not-an-email", "vials": "99", "expno": "../bad"},
        )
        self.assertEqual(response.status_code, 400)

    def test_email_header_injection_is_rejected(self):
        self.assertFalse(
            application.validate_email("scientist@example.com\nBcc: other@example.com")
        )

    def test_start_launches_one_valid_capture(self):
        with patch.object(application, "Thread", FakeThread):
            response = self.client.post(
                "/start",
                data={
                    "email": "scientist@example.com",
                    "vials": "2",
                    "expno": "TEST-PLATE-1",
                },
            )
            self.assertEqual(response.status_code, 200)
            self.assertTrue(application.runtime.capture_thread.started)

            second = self.client.post(
                "/start",
                data={
                    "email": "scientist@example.com",
                    "vials": "2",
                    "expno": "TEST-PLATE-1",
                },
            )
            self.assertEqual(second.status_code, 409)


if __name__ == "__main__":
    unittest.main()
