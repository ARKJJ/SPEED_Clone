#!/usr/bin/env python3
"""Prepare a filtered concept cache and train one EraseAnything LoRA."""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent
FLUX2_ROOT = PROJECT_ROOT.parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def parse_csv_values(value):
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def normalize_text(value):
    text = unicodedata.normalize("NFKC", str(value))
    return re.sub(r"\s+", " ", text.casefold()).strip()


def contains_phrase(text, phrase):
    if not phrase:
        return False
    pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
    return re.search(pattern, text) is not None


def concept_matches_concept(concept, blocked):
    if concept == blocked:
        return True
    if len(blocked) >= 3 and contains_phrase(concept, blocked):
        return True
    if len(concept) >= 3 and contains_phrase(blocked, concept):
        return True
    return False


def load_instance_concepts(path):
    rows = []
    seen = set()
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"instance CSV has no header: {path}")
        required = {"id", "concept"}
        if not required.issubset(reader.fieldnames):
            raise ValueError(
                f"instance CSV must contain columns {sorted(required)}: {path}"
            )
        for row in reader:
            concept = str(row.get("concept", "")).strip()
            if not concept:
                continue
            normalized = normalize_text(concept)
            if normalized in seen:
                continue
            seen.add(normalized)
            rows.append(
                {
                    "id": str(row.get("id", "")).strip(),
                    "concept": concept,
                    "normalized": normalized,
                }
            )
    if not rows:
        raise ValueError(f"no concepts found in {path}")
    return rows


def filter_instance_concepts(rows, blocked_terms):
    blocked = [
        normalize_text(item)
        for item in blocked_terms
        if normalize_text(item)
    ]
    kept = []
    excluded = []
    for row in rows:
        matched = next(
            (
                term
                for term in blocked
                if concept_matches_concept(row["normalized"], term)
            ),
            None,
        )
        if matched is None:
            kept.append(row["concept"])
        else:
            excluded.append(
                {
                    "id": row["id"],
                    "concept": row["concept"],
                    "matched": matched,
                }
            )
    return kept, excluded


def select_irrelevant_concepts(available, explicit, limit):
    if explicit:
        by_name = {normalize_text(concept): concept for concept in available}
        selected = []
        seen = set()
        missing = []
        for concept in explicit:
            normalized = normalize_text(concept)
            if normalized in seen:
                raise ValueError(f"duplicate irrelevant concept: {concept!r}")
            seen.add(normalized)
            if normalized not in by_name:
                missing.append(concept)
                continue
            selected.append(by_name[normalized])
        if missing:
            raise ValueError(
                "requested irrelevant concepts are missing or were filtered: "
                + ", ".join(repr(item) for item in missing)
            )
        mode = "explicit"
    else:
        if limit < 3:
            raise ValueError("paper RSC requires at least 3 irrelevant concepts")
        if len(available) < limit:
            raise ValueError(
                f"found {len(available)} unrelated concepts after filtering; "
                f"{limit} are required"
            )
        selected = available[:limit]
        mode = "instance_order"
    if len(selected) < 3:
        raise ValueError("paper RSC requires at least 3 irrelevant concepts")
    return selected, mode


def resolve_path(value, default):
    path = Path(value) if value else Path(default)
    return path.expanduser().resolve()


def collect_images(images_dir):
    if not images_dir.is_dir():
        raise FileNotFoundError(f"training image directory does not exist: {images_dir}")
    return sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def prepare_job(
    target,
    slug,
    instance_prompt,
    negative_prompt,
    synonyms,
    extra_exclude,
    instance_csv,
    model_path,
    images_dir,
    base_config_path,
    cache_path,
    config_path,
    output_dir,
    irrelevant_concepts,
    irrelevant_limit,
    min_images,
    max_train_steps,
    seed,
):
    rows = load_instance_concepts(instance_csv)
    blocked_terms = [target, *synonyms, *extra_exclude]
    available, excluded = filter_instance_concepts(rows, blocked_terms)
    if not available:
        raise ValueError("no unrelated instance concepts remain after filtering")
    irrelevant, selection_mode = select_irrelevant_concepts(
        available,
        irrelevant_concepts,
        irrelevant_limit,
    )

    images = collect_images(images_dir)
    if len(images) < min_images:
        raise ValueError(
            f"found {len(images)} training images under {images_dir}; "
            f"at least {min_images} are required"
        )
    if not model_path.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {model_path}")
    if not base_config_path.is_file():
        raise FileNotFoundError(f"base config does not exist: {base_config_path}")

    cache = {
        "synonyms": {target: synonyms or [target]},
        "irrelevant": {target: irrelevant},
        "provenance": {
            "source": str(instance_csv),
            "target_concept": target,
            "candidate_count": len(rows),
            "available_irrelevant_count": len(available),
            "irrelevant_count": len(irrelevant),
            "irrelevant_limit": int(irrelevant_limit),
            "selection_mode": selection_mode,
            "excluded_concepts": excluded,
        },
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    config = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"base config must contain a YAML mapping: {base_config_path}")
    config.update(
        {
            "profile": "paper_rsc_semantic_fix",
            "pretrained_model_name_or_path": str(model_path),
            "instance_data_dir": str(images_dir),
            "instance_prompt": instance_prompt,
            "prompt_b": negative_prompt,
            "key_word": target,
            "output_dir": str(output_dir),
            "concept_cache": str(cache_path),
            "irrelevant_concepts": len(irrelevant),
            "rsc_direction": "paper",
        }
    )
    if max_train_steps is not None:
        config["max_train_steps"] = int(max_train_steps)
    if seed is not None:
        config["seed"] = int(seed)

    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return {
        "cache_path": cache_path,
        "config_path": config_path,
        "output_dir": output_dir,
        "images": images,
        "irrelevant": irrelevant,
        "excluded": excluded,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train one EraseAnything LoRA using K=3 non-duplicate concepts "
            "from Flux2/data/instance.csv as paper-direction RSC anchors."
        )
    )
    parser.add_argument("--target", required=True, help="Concept to erase")
    parser.add_argument("--slug", help="Output name; defaults to a slug of target")
    parser.add_argument("--instance-prompt")
    parser.add_argument(
        "--negative-prompt",
        default="a photo of a generic scene.",
        help="Prompt preserving the scene while excluding the erased concept",
    )
    parser.add_argument(
        "--synonyms",
        default="",
        help="Comma-separated aliases used by the positive RSC condition",
    )
    parser.add_argument(
        "--extra-exclude",
        default="",
        help="Additional comma-separated instance concepts to remove",
    )
    parser.add_argument(
        "--irrelevant-concepts",
        default="",
        help=(
            "Comma-separated instance concepts to use as the three RSC anchors; "
            "defaults to the first three remaining rows"
        ),
    )
    parser.add_argument(
        "--irrelevant-limit",
        type=int,
        default=3,
        help="Number of unrelated concepts when --irrelevant-concepts is omitted",
    )
    parser.add_argument(
        "--instance-csv",
        default=str(FLUX2_ROOT / "data/instance.csv"),
    )
    parser.add_argument(
        "--model-path",
        default=str(FLUX2_ROOT / "model/FLUX.2-klein-4B"),
    )
    parser.add_argument("--images-dir")
    parser.add_argument(
        "--base-config",
        default=str(PROJECT_ROOT / "config/config.yaml"),
    )
    parser.add_argument("--cache-output")
    parser.add_argument("--config-output")
    parser.add_argument("--output-dir")
    parser.add_argument("--min-images", type=int, default=6)
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    target = args.target.strip()
    if not target:
        raise ValueError("--target must be nonempty")
    slug = args.slug or re.sub(
        r"[^a-z0-9]+",
        "_",
        target.casefold(),
    ).strip("_")
    if not slug:
        raise ValueError("--slug is empty after normalization")

    synonyms = parse_csv_values(args.synonyms)
    extra_exclude = parse_csv_values(args.extra_exclude)
    irrelevant_concepts = parse_csv_values(args.irrelevant_concepts)
    instance_prompt = args.instance_prompt or f"a photo of {target}."
    instance_csv = resolve_path(args.instance_csv, FLUX2_ROOT / "data/instance.csv")
    model_path = resolve_path(
        args.model_path,
        FLUX2_ROOT / "model/FLUX.2-klein-4B",
    )
    images_dir = resolve_path(
        args.images_dir,
        PROJECT_ROOT / "data" / "train" / slug,
    )
    base_config_path = resolve_path(
        args.base_config,
        PROJECT_ROOT / "config/config.yaml",
    )
    cache_path = resolve_path(
        args.cache_output,
        PROJECT_ROOT / "data" / f"concepts.{slug}.json",
    )
    config_path = resolve_path(
        args.config_output,
        PROJECT_ROOT / "config" / f"{slug}.yaml",
    )
    output_dir = resolve_path(
        args.output_dir,
        PROJECT_ROOT / "logs" / "checkpoints" / slug,
    )

    weights_path = output_dir / "pytorch_lora_weights.safetensors"
    if weights_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"LoRA already exists: {weights_path}; pass --overwrite to replace it"
        )

    result = prepare_job(
        target=target,
        slug=slug,
        instance_prompt=instance_prompt,
        negative_prompt=args.negative_prompt,
        synonyms=synonyms,
        extra_exclude=extra_exclude,
        instance_csv=instance_csv,
        model_path=model_path,
        images_dir=images_dir,
        base_config_path=base_config_path,
        cache_path=cache_path,
        config_path=config_path,
        output_dir=output_dir,
        irrelevant_concepts=irrelevant_concepts,
        irrelevant_limit=args.irrelevant_limit,
        min_images=args.min_images,
        max_train_steps=args.max_train_steps,
        seed=args.seed,
    )

    print(f"Target: {target}")
    print(f"Training images: {len(result['images'])} in {images_dir}")
    print(f"RSC irrelevant concepts: {len(result['irrelevant'])}")
    for concept in result["irrelevant"]:
        print(f"  irrelevant concept: {concept!r}")
    print(f"Filtered duplicate concepts: {len(result['excluded'])}")
    for item in result["excluded"]:
        print(
            f"  excluded id={item['id']} concept={item['concept']!r} "
            f"matched={item['matched']!r}"
        )
    print(f"Concept cache: {cache_path}")
    print(f"Training config: {config_path}")
    print(f"LoRA output: {output_dir}")

    if args.dry_run:
        return

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(PROJECT_ROOT)
        if not existing_pythonpath
        else str(PROJECT_ROOT) + os.pathsep + existing_pythonpath
    )
    command = [
        sys.executable,
        str(PROJECT_ROOT / "train_flux2_lora.py"),
        "--config",
        str(config_path),
    ]
    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
