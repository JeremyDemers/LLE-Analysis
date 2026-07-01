import os
import subprocess
import sys
import time
import unittest
from pathlib import Path


class CommandLineTests(unittest.TestCase):
    def test_app_reports_its_startup_url(self):
        root = Path(__file__).resolve().parent.parent
        environment = os.environ.copy()
        environment.setdefault("SECRET_KEY", "test-only-secret")
        process = subprocess.Popen(
            [sys.executable, "app.py"],
            cwd=root,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            deadline = time.monotonic() + 10
            output = ""
            while time.monotonic() < deadline:
                line = process.stdout.readline()
                if line:
                    output += line
                    if "http://127.0.0.1:5254" in output:
                        break
                elif process.poll() is not None:
                    break
            self.assertIn("http://127.0.0.1:5254", output)
        finally:
            process.terminate()
            process.wait(timeout=5)
            process.stdout.close()


if __name__ == "__main__":
    unittest.main()
