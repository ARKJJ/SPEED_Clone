"""Generate and CLIP-score style concepts from a CSV, one concept at a time."""

import argparse
import csv
import importlib.util
import re
import shutil
from pathlib import Path


RESULT_FIELDS = ("id", "concept", "mean_cs", "kept")


def _as_feature_tensor(output):
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0]
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    return output


def load_concepts(csv_path):
    concepts = []
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            concept_id = str(row.get("id", "")).strip()
            concept = str(row.get("concept", "")).strip()
            if concept_id and concept:
                concepts.append((concept_id, concept))
    return concepts


def build_prompts(concept, templates, num_samples=1):
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1")
    return [
        (template.format(concept), sample_index)
        for template in templates
        for sample_index in range(num_samples)
    ]


def should_keep(scores, threshold):
    if not scores:
        raise ValueError("At least one CS score is required")
    return sum(scores) / len(scores) > threshold


def append_result(csv_path, result):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow(
            {
                "id": result["id"],
                "concept": result["concept"],
                "mean_cs": f'{float(result["mean_cs"]):.6f}',
                "kept": "1" if result["kept"] else "0",
            }
        )


def read_completed_ids(csv_path):
    path = Path(csv_path)
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            str(row.get("id", "")).strip()
            for row in csv.DictReader(handle)
            if str(row.get("id", "")).strip()
        }


def cleanup_concept_images(concept_dir):
    shutil.rmtree(Path(concept_dir), ignore_errors=True)


def safe_name(value):
    name = re.sub(r"[^\w\s.-]", "", str(value), flags=re.UNICODE)
    name = re.sub(r"[\s]+", "_", name).strip("._")
    return name[:120] or "concept"


def load_style_templates():
    template_path = Path(__file__).with_name("template.py")
    spec = importlib.util.spec_from_file_location("flux2_template", template_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return list(module.template_dict["style"])


def _load_generation_pipeline(model_id, device, torch_dtype):
    import torch
    from diffusers import Flux2KleinPipeline

    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[torch_dtype]
    pipe = Flux2KleinPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
    ).to(device)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    return pipe


def _load_clip_scorer(model_id, device):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    class Scorer:
        def __init__(self):
            self.device = device
            self.image_loader = Image
            self.processor = CLIPProcessor.from_pretrained(model_id)
            self.model = CLIPModel.from_pretrained(model_id).to(device)
            self.model.eval()

        @torch.no_grad()
        def score(self, image_paths, prompts):
            images = [self.image_loader.open(path).convert("RGB") for path in image_paths]
            try:
                image_inputs = self.processor(
                    images=images,
                    return_tensors="pt",
                ).to(self.device)
                text_inputs = self.processor(
                    text=prompts,
                    padding=True,
                    truncation=True,
                    max_length=77,
                    return_tensors="pt",
                ).to(self.device)
                image_features = _as_feature_tensor(
                    self.model.get_image_features(**image_inputs)
                )
                text_features = _as_feature_tensor(
                    self.model.get_text_features(**text_inputs)
                )
                image_features = image_features / image_features.norm(dim=1, keepdim=True)
                text_features = text_features / text_features.norm(dim=1, keepdim=True)
                return (image_features * text_features).sum(dim=1).mul(100).tolist()
            finally:
                for image in images:
                    image.close()

    return Scorer()


def screen_concepts(args):
    import torch

    concepts = load_concepts(args.style_csv)
    templates = load_style_templates()
    results_csv = Path(args.results_csv)
    passed_csv = Path(args.passed_csv)
    completed_ids = read_completed_ids(results_csv) if args.resume else set()

    pipe = _load_generation_pipeline(args.model_id, args.device, args.torch_dtype)
    scorer = _load_clip_scorer(args.clip_model_id, args.device)

    for concept_id, concept in concepts:
        if concept_id in completed_ids:
            print(f"[skip] {concept_id}: {concept}")
            continue

        prompt_items = build_prompts(concept, templates, args.num_samples)
        concept_dir = Path(args.output_dir) / f"{concept_id}_{safe_name(concept)}"
        concept_dir.mkdir(parents=True, exist_ok=True)
        image_paths = []
        prompts = []
        for image_index, (prompt, sample_index) in enumerate(prompt_items):
            image_path = concept_dir / f"{image_index:03d}_{sample_index}.png"
            generator = torch.Generator(device=pipe.device).manual_seed(
                args.seed + image_index
            )
            image = pipe(
                prompt=prompt,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                max_sequence_length=args.max_sequence_length,
                generator=generator,
            ).images[0]
            image.save(image_path)
            image_paths.append(image_path)
            prompts.append(prompt)

        scores = scorer.score(image_paths, prompts)
        mean_cs = sum(scores) / len(scores)
        kept = should_keep(scores, args.threshold)
        result = {
            "id": concept_id,
            "concept": concept,
            "mean_cs": mean_cs,
            "kept": kept,
        }
        append_result(results_csv, result)
        if kept:
            append_result(passed_csv, result)
        cleanup_concept_images(concept_dir)
        print(
            f"[{'keep' if kept else 'drop'}] {concept_id}: {concept} | "
            f"mean CS={mean_cs:.4f}"
        )


def parse_args():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Screen style concepts by generated-image CLIP Score."
    )
    parser.add_argument(
        "--style_csv",
        default=str(root / "data" / "style.csv"),
    )
    parser.add_argument("--output_dir", default=str(root / "data" / "style_screening"))
    parser.add_argument("--results_csv", default=None)
    parser.add_argument("--passed_csv", default=None)
    parser.add_argument(
        "--model_id",
        default="black-forest-labs/FLUX.2-klein-4B",
    )
    parser.add_argument(
        "--clip_model_id",
        default="openai/clip-vit-large-patch14",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--torch_dtype",
        choices=("float16", "bfloat16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=4)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=27.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.results_csv is None:
        args.results_csv = str(Path(args.output_dir) / "style_screening.csv")
    if args.passed_csv is None:
        args.passed_csv = str(Path(args.output_dir) / "style_passed.csv")
    return args


if __name__ == "__main__":
    screen_concepts(parse_args())
