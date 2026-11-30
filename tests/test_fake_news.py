"""Automated unit and REST API test suite for Fake News Detection."""

from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import FakeNewsDetector
from src.preprocessing import preprocess_text
from src.server import create_server


class PreprocessingAndModelTests(unittest.TestCase):
    def test_preprocess_removes_stopwords_and_lemmatizes(self) -> None:
        tokens = preprocess_text("SHOCKING: Officials reported studies at https://example.com!")
        self.assertNotIn("at", tokens)
        self.assertIn("study", tokens)
        self.assertIn("report", tokens)
        self.assertIn("shocking", tokens)

    def test_detector_distinguishes_real_and_fake_news(self) -> None:
        detector = FakeNewsDetector(PROJECT_ROOT)
        real_res = detector.predict(
            title="Central Bank Releases Quarterly Policy Rate Bulletin",
            text="Monetary officials voted to keep benchmark rates steady after inflation slowed to 2.8 percent.",
        )
        fake_res = detector.predict(
            title="SHOCKING: Secret Lemon Cure Erases All Diseases Overnight",
            text="BREAKING! Leaked memos prove Big Pharma hid this miracle cure. Share before censorship!",
        )
        self.assertEqual(real_res["label"], "Real")
        self.assertEqual(fake_res["label"], "Fake")
        self.assertGreater(fake_res["confidence"], 60.0)
        self.assertTrue(len(fake_res["top_signals"]) > 0)

    def test_multinomial_nb_inference_works(self) -> None:
        detector = FakeNewsDetector(PROJECT_ROOT)
        res = detector.predict(
            title="WARNING: Secret Chips Hidden Inside Paper Cash",
            text="Urgent viral alert! Anonymous insiders claim government microchips freeze accounts Friday.",
            model_name="multinomial_nb",
        )
        self.assertEqual(res["label"], "Fake")
        self.assertIn("Naive Bayes", res["model_used"])


class ServerAndApiTests(unittest.TestCase):
    def test_http_endpoints_and_downloads(self) -> None:
        server = create_server(host="127.0.0.1", port=0, project_root=PROJECT_ROOT)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health") as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.read().decode("utf-8"))["status"], "ok")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/metrics") as resp:
                metrics = json.loads(resp.read().decode("utf-8"))
                self.assertGreaterEqual(metrics["logistic_regression"]["accuracy"], 90.0)

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/predict",
                data=json.dumps(
                    {
                        "title": "University Publishes Open Climate Dataset",
                        "text": "Researchers published five-year satellite telemetry in a peer-reviewed journal.",
                        "save_history": False,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(resp.status, 200)
                pred = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(pred["label"], "Real")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/downloads/Fake_News_Detection.pptx") as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("attachment", resp.headers.get("Content-Disposition", ""))
                self.assertTrue(resp.read().startswith(b"PK"))

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/downloads/Fake_News_Detection_Project_Report.pdf") as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("attachment", resp.headers.get("Content-Disposition", ""))
                self.assertTrue(resp.read().startswith(b"%PDF"))
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
