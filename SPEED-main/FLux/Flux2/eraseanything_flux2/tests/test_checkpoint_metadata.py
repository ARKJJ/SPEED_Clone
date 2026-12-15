import tempfile
import unittest
from pathlib import Path

from inference import load_metadata
from inference import write_metadata
from train_flux2_lora import build_lora_target_names
from train_flux2_lora import build_metadata


class CheckpointMetadataTest(unittest.TestCase):
    def test_metadata_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.json"
            metadata = {
                "method": "eraseanything_flux2_adaptation",
                "profile": "paper_rsc_semantic_fix",
                "rsc_direction": "paper",
            }
            write_metadata(path, metadata)
            self.assertEqual(load_metadata(path), metadata)

    def test_metadata_uses_actual_capture_block(self):
        config = {
            "profile": "paper_rsc_semantic_fix",
            "pretrained_model_name_or_path": "model",
            "prompt_b": "a generic scene",
            "rank": 8,
            "negative_guidance": 1.0,
            "temperature": 0.07,
            "irrelevant_concepts": 3,
            "loss_weights": {
                "esd": 1.0,
                "attention": 0.001,
                "lora": 0.1,
                "rsc": 0.1,
            },
            "rsc_direction": "paper",
            "learning_rate": 0.001,
            "max_train_steps": 200,
            "max_sequence_length": 256,
            "ddim_steps": 28,
        }
        metadata = build_metadata(
            config,
            build_lora_target_names(5),
            ["red car", "tall tree", "blue chair"],
            capture_block=2,
        )
        self.assertEqual(metadata["attention_capture_block"], 2)


if __name__ == "__main__":
    unittest.main()
