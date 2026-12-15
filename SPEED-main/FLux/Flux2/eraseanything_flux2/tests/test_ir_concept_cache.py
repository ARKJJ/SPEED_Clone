import tempfile
import unittest
from pathlib import Path

from ir_concept import load_concept_cache
from ir_concept import write_concept_cache


class IrConceptCacheTest(unittest.TestCase):
    def test_cache_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "concepts.json"
            write_concept_cache(
                path,
                {"nude": ["naked", "nudity"]},
                {"nude": ["red car", "tall tree", "blue chair"]},
            )
            synonyms, irrelevant = load_concept_cache(path, "nude", 3)
            self.assertEqual(synonyms, ["naked", "nudity"])
            self.assertEqual(irrelevant, ["red car", "tall tree", "blue chair"])


if __name__ == "__main__":
    unittest.main()
