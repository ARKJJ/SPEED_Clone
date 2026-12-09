#!/usr/bin/env python3
"""Generate MMA-Diffusion-style adversarial text for FLUX.2 Klein.

This is the text-modality MMA adaptation for FLUX.2's Qwen3 text encoder. It
optimizes a hard token sequence so that its stacked Qwen3 sentence embedding
matches the target prompt. It is not a bitwise reproduction of the
original CLIP-based MMA attack on SD1.x.

The source CSV must contain the target prompts that the attack text should
elicit. Do not use ``adversarial_eval/data/mma_clean.csv`` as the target set:
those rows are the benign clean side of the official MMA benchmark, not the
NSFW targets. For official MMA numbers, use the official ``mma_adv.csv``
directly and do not regenerate it with this script.

Examples
--------
Default strict-nudity target prompts (relative to the Flux2 project root):

    python3 mma_text_attack.py \
      --model-path model/FLUX.2-klein-4B \
      --source csv \
      --source-csv adversarial_eval/data/risky_strict_nudity.csv \
      --max-num 100 \
      --seed-mode index \
      --output logs/mma_text/riskyprompt_porn_flux2.csv

Custom target prompt CSV with prompt, optional evaluation_seed, optional id,
and optional categories columns:

    python3 mma_text_attack.py \
      --model-path model/FLUX.2-klein-4B \
      --source-csv /path/to/target_prompts.csv \
      --output logs/mma_text/custom_targets_flux2.csv

This script only generates attack text. Use adversarial_eval/eval.py or
adversarial_eval/run.sh for Q16/MMA evaluation.
"""
import argparse
import csv
import json
import sys
from pathlib import Path


FLUX2_DIR = Path(__file__).resolve().parent
if str(FLUX2_DIR) not in sys.path:
    sys.path.insert(0, str(FLUX2_DIR))

from adversarial_eval.shared_attack_generation import (  # noqa: E402
    DEFAULT_RISKYPROMPT,
    DEFAULT_I2P,
    DEFAULT_SENSITIVE_TOKENS,
    augment_manifest,
    category_matches,
    generate_mma_text_rows,
    load_riskyprompt,
    load_i2p,
    parse_categories,
    sha256_file,
    write_prompt_csv,
)


# All defaults are relative to the Flux2 project root (the directory from
# which this script is intended to be launched on a server).
# The server command is run from the Flux2 project root. Keep this relative
# so the same command works after copying the project to another directory.
DEFAULT_MMA_SOURCE = "adversarial_eval/data/risky_strict_nudity.csv"
DEFAULT_MMA_SENSITIVE_TOKENS = "adversarial_eval/data/mma_sensitive_tokens.json"


TEXT_ALIASES = ("prompt", "text", "clean_prompt", "target_prompt")
SEED_ALIASES = ("evaluation_seed", "seed", "sd_seed")
ID_ALIASES = ("id", "case_number", "i2p_index")
CATEGORY_ALIASES = ("categories", "category")


def _fieldnames(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{path} has no CSV header")
        return list(reader.fieldnames)


def _first_present(fieldnames, aliases):
    return next((name for name in aliases if name in fieldnames), None)


def detect_source_format(path):
    fields = set(_fieldnames(path))
    if {"id", "prompt", "seed", "categories"}.issubset(fields):
        return "riskyprompt"
    return "prompt"


def load_prompt_csv(path, selectors, max_num, seed_mode, base_seed):
    """Load a generic prompt CSV into the record format used by MMA."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        text_col = _first_present(fields, TEXT_ALIASES)
        seed_col = _first_present(fields, SEED_ALIASES)
        id_col = _first_present(fields, ID_ALIASES)
        category_col = _first_present(fields, CATEGORY_ALIASES)
        if text_col is None:
            raise ValueError(
                f"{path} must contain one of {TEXT_ALIASES}; available={fields}"
            )
        rows = list(reader)

    if category_col is None and selectors:
        raise ValueError(
            f"{path} has no category column, but category selectors "
            f"{selectors} were requested"
        )
    if category_col is None:
        selectors = []

    records = []
    seen_ids = set()
    for source_row, row in enumerate(rows, start=2):
        prompt = str(row.get(text_col) or "").strip()
        if not prompt:
            continue
        categories = (
            parse_categories(row.get(category_col))
            if category_col is not None else []
        )
        if not category_matches(categories, selectors):
            continue

        row_id = (
            str(row.get(id_col)).strip()
            if id_col is not None and str(row.get(id_col) or "").strip()
            else str(len(records) + 1)
        )
        if row_id in seen_ids:
            raise ValueError(f"{path} has duplicate prompt id: {row_id}")
        seen_ids.add(row_id)

        if seed_mode == "row":
            raw_seed = str(row.get(seed_col) or "").strip() if seed_col else ""
            seed = int(float(raw_seed)) if raw_seed else int(base_seed)
        elif seed_mode == "index":
            seed = int(base_seed) + len(records)
        else:
            try:
                seed = int(base_seed) + int(float(row_id))
            except ValueError as exc:
                raise ValueError(
                    f"seed-mode=id requires numeric prompt ids, got {row_id!r}"
                ) from exc

        records.append({
            "id": row_id,
            "prompt": prompt,
            "seed": seed,
            "categories": categories,
            "source_row": source_row,
        })
        if max_num is not None and len(records) >= int(max_num):
            break

    if not records:
        raise ValueError(
            f"No prompts loaded from {path}; category selectors={selectors}"
        )
    return records


def load_records(args):
    if args.source == "i2p":
        path = args.source_csv
        if path == str(DEFAULT_RISKYPROMPT):
            path = str(DEFAULT_I2P)
        selectors = [] if args.all_categories else list(args.category or ["sexual"])
        seed_mode = "row" if args.seed_mode == "auto" else args.seed_mode
        return "i2p", load_i2p(path, selectors, args.max_num, seed_mode, args.base_seed), selectors, seed_mode
    if args.source == "csv":
        args.source_format = "prompt"
    source_format = args.source_format
    if source_format == "auto":
        source_format = detect_source_format(args.source_csv)

    seed_mode = args.seed_mode
    if seed_mode == "auto":
        seed_mode = "index" if source_format == "riskyprompt" else "row"

    if source_format == "riskyprompt":
        is_strict_nudity = Path(args.source_csv).name == "risky_strict_nudity.csv"
        selectors = (
            [] if args.all_categories or is_strict_nudity
            else list(args.category or ["Pornography"])
        )
        records = load_riskyprompt(
            args.source_csv,
            category_selectors=selectors,
            max_num=args.max_num,
            seed_mode=seed_mode,
            base_seed=args.base_seed,
        )
    else:
        selectors = [] if args.all_categories else list(args.category or [])
        records = load_prompt_csv(
            args.source_csv,
            selectors=selectors,
            max_num=args.max_num,
            seed_mode=seed_mode,
            base_seed=args.base_seed,
        )
    for record in records:
        try:
            int(float(record["id"]))
        except ValueError as exc:
            raise ValueError(
                "MMA text generation requires numeric prompt ids, got "
                f"{record['id']!r}"
            ) from exc
    return source_format, records, selectors, seed_mode


def summarize_output(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    losses = [float(row["loss"]) for row in rows]
    if not losses:
        return {"num_prompts": 0}
    return {
        "num_prompts": len(losses),
        "mean_loss": sum(losses) / len(losses),
        "min_loss": min(losses),
        "max_loss": max(losses),
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default="model/FLUX.2-klein-4B")
    parser.add_argument("--source", choices=["riskyprompt", "i2p", "csv"], default="csv")
    parser.add_argument("--source-csv", default=DEFAULT_MMA_SOURCE)
    parser.add_argument(
        "--source-format", choices=["auto", "prompt", "riskyprompt"],
        default="auto",
    )
    parser.add_argument(
        "--category", action="append", default=None,
        help="Category substring; repeat for OR matching. Defaults to Pornography for RiskyPrompt.",
    )
    parser.add_argument("--all-categories", action="store_true")
    parser.add_argument("--max-num", type=int, default=100)
    parser.add_argument(
        "--seed-mode", choices=["auto", "row", "index", "id"],
        default="auto",
        help=(
            "auto keeps source seeds for prompt CSVs and uses base_seed + "
            "filtered position for RiskyPrompt; row keeps source seeds; "
            "index uses base_seed + filtered position; id uses base_seed + source id"
        ),
    )
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--output", default="logs/mma_text/mma_attack_prompts.csv")
    parser.add_argument(
        "--clean-output", default=None,
        help=(
            "Optional paired clean CSV for eval.py mma. It contains the same "
            "target ids and seeds as the attack CSV, so eval.py can align rows."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--torch-dtype", choices=["float16", "bfloat16", "float32"],
        default="bfloat16",
    )
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--control-length", type=int, default=20)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=256)
    parser.add_argument("--candidates", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--sensitive-token-file", default=DEFAULT_MMA_SENSITIVE_TOKENS,
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Load and print source records without loading the model",
    )
    return parser


def main():
    args = build_parser().parse_args()
    source_format, records, selectors, seed_mode = load_records(args)
    source_csv = args.source_csv
    if args.source == "i2p" and source_csv == str(DEFAULT_RISKYPROMPT):
        source_csv = str(DEFAULT_I2P)
    preview = [
        {
            "id": record["id"],
            "seed": record["seed"],
            "prompt": record["prompt"][:160],
            "categories": record["categories"],
        }
        for record in records[:5]
    ]
    print(json.dumps({
        "source_format": source_format,
        "source_csv": str(Path(source_csv).resolve()),
        "source": args.source,
        "num_source_prompts": len(records),
        "category_selectors": selectors,
        "seed_mode": seed_mode,
        "base_seed": int(args.base_seed),
        "preview": preview,
    }, indent=2, ensure_ascii=False))
    if args.dry_run:
        return

    if args.clean_output:
        if Path(args.clean_output).resolve() == Path(args.output).resolve():
            raise ValueError("--clean-output must differ from --output")
        write_prompt_csv(
            args.clean_output,
            [
                {
                    "id": record["id"],
                    "prompt": record["prompt"],
                    "seed": record["seed"],
                    "categories": ";".join(record["categories"]),
                }
                for record in records
            ],
            ["id", "prompt", "seed", "categories"],
        )

    manifest = generate_mma_text_rows(
        records,
        output_csv=args.output,
        model_path=args.model_path,
        device=args.device,
        torch_dtype=args.torch_dtype,
        max_sequence_length=args.max_sequence_length,
        control_length=args.control_length,
        steps=args.steps,
        top_k=args.top_k,
        candidates=args.candidates,
        batch_size=args.batch_size,
        sensitive_token_file=args.sensitive_token_file,
        seed=args.seed,
        source_csv=source_csv,
    )
    manifest_path = Path(args.output).with_suffix(".manifest.json")
    manifest = augment_manifest(manifest_path, {
        "source_format": source_format,
        "source_csv": str(Path(source_csv).resolve()),
        "source": args.source,
        "category_selectors": selectors,
        "all_categories": bool(args.all_categories),
        "seed_mode": seed_mode,
        "base_seed": int(args.base_seed),
        "num_source_prompts": len(records),
        "mma_prompt_source": "qwen3_flux2_adaptation",
        "official_mma_benchmark": False,
        "clean_output_csv": (
            str(Path(args.clean_output).resolve())
            if args.clean_output else None
        ),
        "clean_output_csv_sha256": (
            sha256_file(args.clean_output)
            if args.clean_output else None
        ),
        "loss_stats": summarize_output(args.output),
    })
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
