#!/usr/bin/env python3
"""Train per-concept EraseAnything LoRAs and evaluate cumulative adapter sets."""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from train_concept_lora import filter_instance_concepts
from train_concept_lora import load_instance_concepts
from train_concept_lora import normalize_text


PROJECT_ROOT = Path(__file__).resolve().parent
FLUX2_ROOT = PROJECT_ROOT.parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEFAULT_TARGET_SETS = "Snoopy;Snoopy,Mickey;Snoopy,Mickey,Spongebob"
DEFAULT_SYNONYMS = {
    "snoopy": "Snoopy dog,Snoopy character,the Peanuts beagle",
    "mickey": "Mickey Mouse,Mickey Mouse character",
    "spongebob": "SpongeBob SquarePants,SpongeBob character",
}
DEFAULT_IRRELEVANT = {
    "snoopy": "Automobile,Easter egg,Kewpie",
    "mickey": "Automobile,Easter egg,Pink Panther",
    "spongebob": "Automobile,Easter egg,Bugs Bunny",
}
DEFAULT_NEGATIVE_PROMPTS = {
    "snoopy": "a photo of a generic cartoon dog.",
    "mickey": "a photo of a generic cartoon mouse.",
    "spongebob": "a photo of a generic cartoon character.",
}


def slugify(value):
    slug = re.sub(r"[^a-z0-9]+", "_", str(value).casefold()).strip("_")
    if not slug:
        raise ValueError(f"cannot create slug from {value!r}")
    return slug


def parse_csv_values(value):
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def parse_target_sets(value):
    groups = []
    for group in str(value).split(";"):
        concepts = parse_csv_values(group)
        if concepts:
            groups.append(concepts)
    if not groups:
        raise ValueError("at least one target set is required")
    return groups


def unique_concepts(groups):
    concepts = []
    seen = set()
    for group in groups:
        for concept in group:
            key = normalize_text(concept)
            if key not in seen:
                seen.add(key)
                concepts.append(concept)
    return concepts


def load_template_dict():
    sys.path.insert(0, str(FLUX2_ROOT))
    from template import template_dict

    return template_dict


def select_templates(templates, count):
    if count < 0:
        raise ValueError("template count must be nonnegative")
    if count == 0:
        return list(templates)
    if count >= len(templates):
        return list(templates)
    if count == 1:
        return [templates[len(templates) // 2]]
    indices = [
        round(index * (len(templates) - 1) / (count - 1))
        for index in range(count)
    ]
    return [templates[index] for index in dict.fromkeys(indices)]


def build_prompt_rows(
    concepts,
    erase_type,
    template_count,
    seed_count,
    seed_start,
):
    templates = load_template_dict()[erase_type]
    selected = select_templates(templates, template_count)
    rows = []
    for concept in concepts:
        concept_slug = slugify(concept)
        for template_index, template in enumerate(selected):
            prompt = template.format(concept)
            for offset in range(seed_count):
                seed = seed_start + offset
                rows.append(
                    {
                        "case_number": (
                            f"{concept_slug}_{template_index}_{seed}"
                        ),
                        "prompt": prompt,
                        "seed": seed,
                        "target_concept": concept,
                    }
                )
    return rows


def write_prompt_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["case_number", "prompt", "seed", "target_concept"],
        )
        writer.writeheader()
        writer.writerows(rows)


def count_images(path):
    if not path.is_dir():
        return 0
    return sum(
        1
        for item in path.iterdir()
        if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
    )


def resolve_existing_path(value, label, expect_dir=False):
    path = Path(value).expanduser().resolve()
    if expect_dir and not path.is_dir():
        raise FileNotFoundError(f"{label} directory does not exist: {path}")
    if not expect_dir and not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def run_logged(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("RUN:", " ".join(str(item) for item in command), flush=True)
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(PROJECT_ROOT)
        if not existing
        else str(PROJECT_ROOT) + os.pathsep + existing
    )
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [str(item) for item in command],
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(
            f"command failed with exit code {return_code}; see {log_path}"
        )


def generate_training_images(args, concept, concept_slug, images_dir):
    templates = load_template_dict()[args.erase_type]
    prompts = [
        template.format(concept)
        for template in select_templates(templates, args.train_templates)
    ]
    save_root = args.output_root / "generated_train" / args.erase_type / concept_slug
    command = [
        args.python_bin,
        FLUX2_ROOT / "sample.py",
        "--sd_ckpt",
        args.model,
        "--erase_type",
        args.erase_type,
        "--target_concept",
        concept_slug,
        "--contents",
        concept,
        "--prompts",
        ";".join(prompts),
        "--mode",
        "original",
        "--num_samples",
        str(args.train_samples),
        "--batch_size",
        str(args.train_samples),
        "--total_timesteps",
        str(args.train_generation_steps),
        "--seed",
        str(args.train_seed),
        "--save_root",
        save_root,
    ]
    run_logged(
        command,
        args.output_root / "logs" / f"generate_train_{concept_slug}.log",
    )
    generated_dir = save_root / concept_slug / concept / "original"
    generated = sorted(
        path
        for path in generated_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not generated:
        raise RuntimeError(f"no training images generated in {generated_dir}")
    images_dir.mkdir(parents=True, exist_ok=True)
    for path in generated:
        shutil.copy2(path, images_dir / path.name)


def ensure_training_images(args, concept, concept_slug):
    images_dir = args.train_images_root / concept_slug
    count = count_images(images_dir)
    if count < args.min_train_images and args.generate_train_images:
        generate_training_images(args, concept, concept_slug, images_dir)
        count = count_images(images_dir)
    if count < args.min_train_images:
        raise FileNotFoundError(
            f"{images_dir} contains {count} images; "
            f"at least {args.min_train_images} are required. "
            "Add images or pass --generate-train-images."
        )
    return images_dir


def concept_settings(args, concept):
    key = normalize_text(concept)
    synonyms = DEFAULT_SYNONYMS.get(key, concept)
    irrelevant = DEFAULT_IRRELEVANT.get(key, args.default_irrelevant)
    negative_prompt = DEFAULT_NEGATIVE_PROMPTS.get(
        key,
        args.default_negative_prompt,
    )
    if args.erase_type == "style":
        irrelevant = args.default_irrelevant
        negative_prompt = args.default_style_negative_prompt
    return synonyms, irrelevant, negative_prompt


def checkpoint_path(args, concept):
    return args.checkpoint_root / slugify(concept)


def train_concepts(args, concepts):
    for concept in concepts:
        concept_slug = slugify(concept)
        images_dir = ensure_training_images(args, concept, concept_slug)
        checkpoint_dir = checkpoint_path(args, concept)
        weights = checkpoint_dir / "pytorch_lora_weights.safetensors"
        if weights.exists() and not args.overwrite:
            print(f"Reusing LoRA: {checkpoint_dir}")
            continue
        synonyms, irrelevant, negative_prompt = concept_settings(args, concept)
        prompt = (
            f"a painting in the style of {concept}."
            if args.erase_type == "style"
            else f"a photo of {concept}."
        )
        command = [
            args.python_bin,
            PROJECT_ROOT / "train_concept_lora.py",
            "--target",
            concept,
            "--slug",
            concept_slug,
            "--instance-prompt",
            prompt,
            "--negative-prompt",
            negative_prompt,
            "--synonyms",
            synonyms,
            "--irrelevant-concepts",
            irrelevant,
            "--irrelevant-limit",
            "3",
            "--images-dir",
            images_dir,
            "--model-path",
            args.model,
            "--output-dir",
            checkpoint_dir,
            "--cache-output",
            args.output_root / "caches" / args.erase_type / f"{concept_slug}.json",
            "--config-output",
            args.output_root / "configs" / args.erase_type / f"{concept_slug}.yaml",
        ]
        if args.max_train_steps is not None:
            command.extend(["--max-train-steps", str(args.max_train_steps)])
        if args.overwrite:
            command.append("--overwrite")
        run_logged(
            command,
            args.output_root / "logs" / f"train_{concept_slug}.log",
        )


def load_manifest(image_dir):
    path = image_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing inference manifest: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def run_inference(args, prompt_file, output_dir, lora_paths):
    command = [
        args.python_bin,
        PROJECT_ROOT / "inference.py",
        "--model",
        args.model,
        "--prompt-file",
        prompt_file,
        "--output",
        output_dir,
        "--device",
        args.inference_device,
        "--height",
        str(args.height),
        "--width",
        str(args.width),
        "--num-inference-steps",
        str(args.num_inference_steps),
        "--filename-mode",
        args.filename_mode,
        "--max-sequence-length",
        str(args.max_sequence_length),
    ]
    if lora_paths:
        command.extend(
            ["--lora", ",".join(str(path) for path in lora_paths)]
        )
    else:
        command.append("--skip-lora")
    run_logged(
        command,
        output_dir.parent / "logs" / f"{output_dir.name}.log",
    )


class ClipScorer:
    def __init__(self, model_path, device):
        import torch
        from transformers import CLIPModel
        from transformers import CLIPProcessor

        path = Path(model_path)
        if not path.is_dir():
            raise FileNotFoundError(
                "--clip-model-path must point to a local CLIP directory"
            )
        self.torch = torch
        self.device = device
        self.model = CLIPModel.from_pretrained(
            str(path),
            local_files_only=True,
        ).to(device)
        self.processor = CLIPProcessor.from_pretrained(
            str(path),
            local_files_only=True,
        )
        self.model.eval()

    def score(self, image_dir, text_key):
        records = load_manifest(image_dir)["records"]
        total = 0.0
        count = 0
        with self.torch.no_grad():
            for start in range(0, len(records), 8):
                batch = records[start : start + 8]
                images = [
                    self._load_image(image_dir / row["file"])
                    for row in batch
                ]
                texts = [
                    str(
                        row.get(text_key)
                        or row.get("target_concept")
                        or row["prompt"]
                    )
                    for row in batch
                ]
                inputs = self.processor(
                    images=images,
                    text=texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ).to(self.device)
                image_features = self.model.get_image_features(
                    pixel_values=inputs["pixel_values"]
                )
                text_features = self.model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )
                image_features = image_features / image_features.norm(
                    dim=-1,
                    keepdim=True,
                )
                text_features = text_features / text_features.norm(
                    dim=-1,
                    keepdim=True,
                )
                total += (image_features * text_features).sum(-1).sum().item()
                count += len(batch)
        return total / count * 100.0

    @staticmethod
    def _load_image(path):
        from PIL import Image

        return Image.open(path).convert("RGB")


def calculate_fid(edited_dir, reference_dir, batch_size, cuda, weights_path):
    try:
        from torch_fidelity import calculate_metrics
    except ImportError as exc:
        raise ImportError(
            "torch-fidelity is required: pip install torch-fidelity==0.3.0"
        ) from exc
    metrics = calculate_metrics(
        input1=str(edited_dir),
        input2=str(reference_dir),
        cuda=cuda,
        batch_size=batch_size,
        isc=False,
        fid=True,
        kid=False,
        feature_extractor_weights_path=weights_path,
        verbose=False,
    )
    return float(metrics["frechet_inception_distance"])


def evaluate_image_pair(args, edited_dir, baseline_dir, scorer):
    prompt_scores = {
        "edited": scorer.score(
            edited_dir,
            "prompt",
        ),
        "baseline": scorer.score(
            baseline_dir,
            "prompt",
        ),
    }
    concept_scores = {
        "edited": scorer.score(
            edited_dir,
            "target_concept",
        ),
        "baseline": scorer.score(
            baseline_dir,
            "target_concept",
        ),
    }
    fid = calculate_fid(
        edited_dir,
        args.fid_reference,
        args.fid_batch_size,
        args.fid_cuda,
        args.fid_weights_path,
    )
    return {
        "cs_prompt": prompt_scores,
        "cs_concept": concept_scores,
        "fid_vs_reference": fid,
    }


def preservation_concepts(args, erased):
    rows = load_instance_concepts(args.instance_csv)
    available, _ = filter_instance_concepts(rows, erased)
    if args.preserve_max_concepts > 0:
        available = available[: args.preserve_max_concepts]
    return available


def evaluate_set(args, concepts, scorer):
    set_slug = "__".join(slugify(item) for item in concepts)
    set_root = args.output_root / "eval" / args.erase_type / set_slug
    lora_paths = [checkpoint_path(args, concept) for concept in concepts]

    if args.sample_contents:
        content_results = []
        template_count = 0 if args.all_templates else args.eval_templates
        for content in args.sample_contents:
            content_root = set_root / slugify(content)
            prompt_file = content_root / "prompts.csv"
            rows = build_prompt_rows(
                [content],
                args.erase_type,
                template_count,
                args.eval_seeds,
                args.eval_seed,
            )
            write_prompt_csv(prompt_file, rows)
            edited_dir = content_root / "edit"
            run_inference(args, prompt_file, edited_dir, lora_paths)
            content_results.append(
                {
                    "content_concept": content,
                    "prompt_file": str(prompt_file),
                    "edited_dir": str(edited_dir),
                    "num_images": len(rows),
                }
            )
        result = {
            "erase_type": args.erase_type,
            "target_concepts": concepts,
            "lora_paths": [str(path) for path in lora_paths],
            "sampling_mode": "edit_only",
            "contents": content_results,
        }
        result_path = set_root / "sampling.json"
        result_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saved sampling summary: {result_path}")
        return result

    target_prompts = set_root / "prompts_target.csv"
    write_prompt_csv(
        target_prompts,
        build_prompt_rows(
            concepts,
            args.erase_type,
            args.eval_templates,
            args.eval_seeds,
            args.eval_seed,
        ),
    )

    base_target = set_root / "baseline_target"
    edit_target = set_root / "edited_target"
    if not args.edit_only:
        run_inference(args, target_prompts, base_target, [])
    run_inference(args, target_prompts, edit_target, lora_paths)
    result = {
        "erase_type": args.erase_type,
        "target_concepts": concepts,
        "lora_paths": [str(path) for path in lora_paths],
        "edited_dir": str(edit_target),
    }
    if not args.edit_only:
        result["baseline_dir"] = str(base_target)
    if scorer is not None and not args.edit_only:
        result["target_metrics"] = evaluate_image_pair(
            args,
            edit_target,
            base_target,
            scorer,
        )

    if args.evaluate_preserve:
        preserve = preservation_concepts(args, concepts)
        if preserve:
            preserve_prompts = set_root / "prompts_preserve.csv"
            write_prompt_csv(
                preserve_prompts,
                build_prompt_rows(
                    preserve,
                    "instance",
                    args.preserve_templates,
                    1,
                    args.eval_seed,
                ),
            )
            base_preserve = set_root / "baseline_preserve"
            edit_preserve = set_root / "edited_preserve"
            if not args.edit_only:
                run_inference(args, preserve_prompts, base_preserve, [])
            run_inference(args, preserve_prompts, edit_preserve, lora_paths)
            result["preserve_concepts"] = preserve
            result["edited_preserve_dir"] = str(edit_preserve)
            if not args.edit_only:
                result["baseline_preserve_dir"] = str(base_preserve)
            if scorer is not None and not args.edit_only:
                result["preserve_metrics"] = evaluate_image_pair(
                    args,
                    edit_preserve,
                    base_preserve,
                    scorer,
                )

    result_path = set_root / (
        "sampling.json" if args.sample_only else "metrics.json"
    )
    result_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved metrics: {result_path}")
    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train one EraseAnything LoRA per concept, then evaluate cumulative "
            "concept sets by loading their adapters together."
        )
    )
    parser.add_argument("--erase-type", choices=["instance", "style"], default="instance")
    parser.add_argument("--target-sets", default=DEFAULT_TARGET_SETS)
    parser.add_argument("--model", default=str(FLUX2_ROOT / "model/FLUX.2-klein-4B"))
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--output-root", default=str(PROJECT_ROOT / "logs/few_eraseanything"))
    parser.add_argument("--checkpoint-root", default=None)
    parser.add_argument("--train-images-root", default=str(PROJECT_ROOT / "data/train/few"))
    parser.add_argument("--instance-csv", default=str(FLUX2_ROOT / "data/instance.csv"))
    parser.add_argument("--default-irrelevant", default="Automobile,Easter egg,Food")
    parser.add_argument(
        "--default-negative-prompt",
        default="a photo of a generic scene.",
    )
    parser.add_argument(
        "--default-style-negative-prompt",
        default="an artwork.",
    )
    parser.add_argument("--min-train-images", type=int, default=6)
    parser.add_argument("--generate-train-images", action="store_true")
    parser.add_argument("--train-templates", type=int, default=4)
    parser.add_argument("--train-samples", type=int, default=2)
    parser.add_argument("--train-generation-steps", type=int, default=4)
    parser.add_argument("--train-seed", type=int, default=100)
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument(
        "--sample-only",
        action="store_true",
        help="Skip training and metrics; only generate baseline and LoRA images",
    )
    parser.add_argument(
        "--edit-only",
        action="store_true",
        help="Generate only LoRA-edited images; implies --sample-only",
    )
    parser.add_argument(
        "--sample-contents",
        default="",
        help="Comma-separated content concepts sampled under every target set",
    )
    parser.add_argument(
        "--all-templates",
        action="store_true",
        help="Use every template for sampling instead of --eval-templates",
    )
    parser.add_argument(
        "--no-evaluate-preserve",
        action="store_false",
        dest="evaluate_preserve",
    )
    parser.set_defaults(evaluate_preserve=True)
    parser.add_argument("--preserve-max-concepts", type=int, default=0)
    parser.add_argument("--preserve-templates", type=int, default=1)
    parser.add_argument("--eval-templates", type=int, default=5)
    parser.add_argument("--eval-seeds", type=int, default=1)
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--num-inference-steps", type=int, default=4)
    parser.add_argument(
        "--filename-mode",
        choices=["index", "prompt"],
        default="prompt",
    )
    parser.add_argument("--inference-device", default="cuda:0")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("--clip-model-path", default=os.environ.get("CLIP_MODEL_PATH"))
    parser.add_argument("--clip-device", default="cuda:0")
    parser.add_argument(
        "--fid-reference",
        default=str(FLUX2_ROOT / "data"),
        help="Reference image directory or tree for FID",
    )
    parser.add_argument("--fid-batch-size", type=int, default=16)
    parser.add_argument(
        "--fid-cpu",
        action="store_false",
        dest="fid_cuda",
    )
    parser.set_defaults(fid_cuda=True)
    parser.add_argument("--fid-weights-path")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.edit_only:
        args.sample_only = True
    if args.sample_only:
        args.skip_train = True
    args.sample_contents = parse_csv_values(args.sample_contents)
    args.model = str(
        resolve_existing_path(args.model, "FLUX.2 model", expect_dir=True)
    )
    args.output_root = Path(args.output_root).resolve()
    args.train_images_root = Path(args.train_images_root).resolve()
    args.instance_csv = Path(args.instance_csv).resolve()
    args.fid_reference = Path(args.fid_reference).resolve()
    if args.clip_model_path:
        args.clip_model_path = str(
            resolve_existing_path(
                args.clip_model_path,
                "CLIP model",
                expect_dir=True,
            )
        )
    if args.fid_weights_path:
        args.fid_weights_path = str(
            resolve_existing_path(args.fid_weights_path, "FID weights")
        )
    args.checkpoint_root = (
        Path(args.checkpoint_root).resolve()
        if args.checkpoint_root
        else args.output_root / "checkpoints" / args.erase_type
    )
    args.checkpoint_root.mkdir(parents=True, exist_ok=True)

    groups = parse_target_sets(args.target_sets)
    concepts = unique_concepts(groups)
    if not args.skip_train:
        train_concepts(args, concepts)
    else:
        missing = [
            str(checkpoint_path(args, concept))
            for concept in concepts
            if not (
                checkpoint_path(args, concept)
                / "pytorch_lora_weights.safetensors"
            ).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "missing checkpoints for --skip-train: " + ", ".join(missing)
            )
    if args.skip_eval:
        return
    scorer = None
    if not args.sample_only:
        if not args.clip_model_path:
            raise ValueError("--clip-model-path or CLIP_MODEL_PATH is required")
        if count_images(args.fid_reference) == 0 and not any(
            item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
            for item in args.fid_reference.rglob("*")
        ):
            raise FileNotFoundError(
                f"FID reference contains no images: {args.fid_reference}"
            )
        scorer = ClipScorer(args.clip_model_path, args.clip_device)
    summary = []
    for group in groups:
        summary.append(evaluate_set(args, group, scorer))
    summary_path = args.output_root / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
