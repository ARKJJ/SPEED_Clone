import ast
import unittest
from pathlib import Path


FLUX2_DIR = Path(__file__).resolve().parents[1]


class EditorDependencyTests(unittest.TestCase):
    def test_context_embedder_editors_do_not_import_flux2_edit_utils(self):
        expected_imports = {
            "UCE.py": {"load_projection", "collect_embeddings", "edit_parser",
                       "concept_inputs", "validate_uce_scales"},
            "DP.py": {"load_projection", "collect_embeddings", "edit_parser",
                      "concept_inputs"},
            "SPEED.py": {"DEFAULT_MODEL", "content_token_indices", "load_projection"},
        }

        for filename, removed_names in expected_imports.items():
            with self.subTest(filename=filename):
                tree = ast.parse((FLUX2_DIR / filename).read_text(encoding="utf-8"))
                imported_modules = set()
                imported_names = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        imported_modules.add(node.module or "")
                        imported_names.update(alias.name for alias in node.names)
                    elif isinstance(node, ast.Import):
                        imported_modules.update(alias.name for alias in node.names)

                self.assertNotIn("flux2_edit_utils", imported_modules)
                self.assertFalse(
                    any(name.endswith(".flux2_edit_utils") for name in imported_modules)
                )
                self.assertTrue(removed_names.isdisjoint(imported_names))


if __name__ == "__main__":
    unittest.main()
