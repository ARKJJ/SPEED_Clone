import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class IntegrationBoundaryTest(unittest.TestCase):
    def test_all_production_files_live_under_package(self):
        for path in ROOT.rglob("*.py"):
            self.assertTrue(path.resolve().is_relative_to(ROOT.resolve()))

    def test_readme_documents_static_tests(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("python3 -m unittest discover", text)

    def test_runbook_documents_smoke_training(self):
        text = (ROOT / "RUNBOOK.md").read_text(encoding="utf-8")
        self.assertIn("--max-train-steps 1", text)


if __name__ == "__main__":
    unittest.main()
