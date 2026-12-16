"""Smoke-test the local Streamlit interface without starting a browser server."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class AssistantAppTests(unittest.TestCase):
    def test_chat_interface_renders(self):
        app_path = Path(__file__).resolve().parents[1] / "nisp_local_assistant.py"
        app = AppTest.from_file(str(app_path), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, "\n".join(str(e.message) for e in app.exception))
        self.assertTrue(any("Research assistant" in str(item.value) for item in app.title))


if __name__ == "__main__":
    unittest.main()
