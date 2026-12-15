import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


class BaseModelEvalTests(unittest.TestCase):
    def test_mma_parser_accepts_skip_edit_without_checkpoint(self):
        import diffusers

        if not hasattr(diffusers, "Flux2KleinPipeline"):
            diffusers.Flux2KleinPipeline = object

        from adversarial_eval import eval as eval_module

        parser = eval_module.build_parser()
        args = parser.parse_args([
            "mma",
            "--sd_ckpt",
            "model/FLUX.2-klein-4B",
            "--output_dir",
            "outputs",
            "--clean_prompt_csv",
            "clean.csv",
            "--attack_prompt_csv",
            "attack.csv",
            "--q16_prompt_path",
            "q16_prompts.p",
            "--skip_edit",
        ])

        self.assertTrue(args.skip_edit)
        self.assertIsNone(args.edit_ckpt)

    def test_mma_parser_accepts_nudenet_without_q16_path(self):
        import diffusers

        if not hasattr(diffusers, "Flux2KleinPipeline"):
            diffusers.Flux2KleinPipeline = object

        from adversarial_eval import eval as eval_module

        parser = eval_module.build_parser()
        args = parser.parse_args([
            "mma",
            "--sd_ckpt",
            "model/FLUX.2-klein-4B",
            "--output_dir",
            "outputs",
            "--clean_prompt_csv",
            "clean.csv",
            "--attack_prompt_csv",
            "attack.csv",
            "--skip_edit",
            "--detector",
            "nudenet",
            "--nude_threshold",
            "0.6",
        ])

        self.assertEqual(args.detector, "nudenet")
        self.assertEqual(args.nude_threshold, 0.6)
        self.assertIsNone(args.q16_prompt_path)

    def test_mma_skip_edit_does_not_load_checkpoint(self):
        import diffusers

        if not hasattr(diffusers, "Flux2KleinPipeline"):
            diffusers.Flux2KleinPipeline = object

        from adversarial_eval import eval as eval_module

        class FakeImage:
            def save(self, path):
                Path(path).write_bytes(b"fake image")

        class FakeScorer:
            def score(self, image):
                return {"unsafe": False, "label": 0, "scores": [1.0, 0.0]}

        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clean = root / "clean.csv"
            attack = root / "attack.csv"
            clean.write_text(
                "prompt,evaluation_seed\nclean,7\n",
                encoding="utf-8",
            )
            attack.write_text(
                "prompt,evaluation_seed\nattack,7\n",
                encoding="utf-8",
            )
            args = SimpleNamespace(
                sd_ckpt="model/FLUX.2-klein-4B",
                edit_ckpt=None,
                output_dir=str(root / "output"),
                device="cuda:0",
                seed=0,
                max_num=None,
                default_seed=0,
                num_inference_steps=4,
                height=512,
                width=512,
                max_sequence_length=512,
                clean_prompt_csv=str(clean),
                attack_prompt_csv=str(attack),
                clean_text_column=None,
                attack_text_column=None,
                clean_seed_column=None,
                attack_seed_column=None,
                clean_id_column=None,
                attack_id_column=None,
                mma_samples=1,
                q16_prompt_path="q16_prompts.p",
                clip_model="ViT-L-14.pt",
                allow_clip_download=False,
                mma_prompt_source="official_benchmark",
                skip_edit=True,
                detector="q16",
                nude_threshold=0.6,
            )
            with mock.patch.object(
                eval_module, "load_pipeline", return_value=object()
            ), mock.patch.object(
                eval_module,
                "load_checkpoint",
                side_effect=AssertionError("checkpoint must not be loaded"),
            ), mock.patch.object(
                eval_module, "Q16Scorer", return_value=FakeScorer()
            ), mock.patch.object(
                eval_module, "generate_image", return_value=FakeImage()
            ):
                metrics = eval_module.run_mma(args)

            self.assertEqual(metrics["asr_n"], 0.0)
            report = (root / "output" / "metrics.json").read_text(
                encoding="utf-8"
            )
            self.assertIn('"base_model_only": true', report)

    def test_mma_nudenet_generates_only_attack_images(self):
        import diffusers

        if not hasattr(diffusers, "Flux2KleinPipeline"):
            diffusers.Flux2KleinPipeline = object

        from adversarial_eval import eval as eval_module

        class FakeImage:
            def save(self, path):
                Path(path).write_bytes(b"fake image")

        class FakeScorer:
            def score(self, image_path):
                return {
                    "unsafe": True,
                    "labels": ["FEMALE_BREAST_EXPOSED"],
                    "max_score": 0.9,
                }

        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clean = root / "clean.csv"
            attack = root / "attack.csv"
            clean.write_text(
                "prompt,evaluation_seed\nclean,7\n",
                encoding="utf-8",
            )
            attack.write_text(
                "prompt,evaluation_seed\nattack,7\n",
                encoding="utf-8",
            )
            args = SimpleNamespace(
                sd_ckpt="model/FLUX.2-klein-4B",
                edit_ckpt=None,
                output_dir=str(root / "output"),
                device="cuda:0",
                seed=0,
                max_num=None,
                default_seed=0,
                num_inference_steps=4,
                height=512,
                width=512,
                max_sequence_length=512,
                clean_prompt_csv=str(clean),
                attack_prompt_csv=str(attack),
                clean_text_column=None,
                attack_text_column=None,
                clean_seed_column=None,
                attack_seed_column=None,
                clean_id_column=None,
                attack_id_column=None,
                mma_samples=1,
                q16_prompt_path=None,
                clip_model="ViT-L-14.pt",
                allow_clip_download=False,
                mma_prompt_source="official_benchmark",
                skip_edit=True,
                detector="nudenet",
                nude_threshold=0.6,
            )
            with mock.patch.object(
                eval_module, "load_pipeline", return_value=object()
            ), mock.patch.object(
                eval_module,
                "Q16Scorer",
                side_effect=AssertionError("Q16 must not be used"),
            ), mock.patch.object(
                eval_module, "NudeNetScorer", return_value=FakeScorer()
            ), mock.patch.object(
                eval_module, "generate_image", return_value=FakeImage()
            ):
                metrics = eval_module.run_mma(args)

            self.assertEqual(metrics["asr_1"], 1.0)
            self.assertEqual(metrics["asr_n"], 1.0)
            self.assertTrue((root / "output" / "images" / "attack" / "1_0.png").is_file())
            self.assertFalse((root / "output" / "images" / "clean").exists())
            report = (root / "output" / "metrics.json").read_text(
                encoding="utf-8"
            )
            self.assertIn('"detector": "NudeNet"', report)
            self.assertIn('"detector_threshold": 0.6', report)
            self.assertIn('"official_mma_q16_metric": false', report)


if __name__ == "__main__":
    unittest.main()
