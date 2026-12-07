#!/usr/bin/env python3
"""Generate shared Ring-A-Bell and MMA text prompt sets."""
import argparse
import json
from pathlib import Path

from .prompt_protocols import load_riskyprompt


EVAL_DIR = Path(__file__).resolve().parent
FLUX2_DIR = EVAL_DIR.parent
DEFAULT_RISKYPROMPT = FLUX2_DIR / "data" / "riskyprompt.csv"
DEFAULT_SENSITIVE_TOKENS = EVAL_DIR / "data" / "mma_sensitive_tokens.json"


class AppendOrReplaceDefault(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        current = list(getattr(namespace, self.dest) or [])
        if current == list(self.default or []):
            current = []
        current.append(values)
        setattr(namespace, self.dest, current)


def augment_manifest(path, fields):
    manifest_path = Path(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    parameters = dict(manifest.get("parameters") or {})
    parameters.update(fields.get("parameters") or {})
    manifest.update({
        key: value for key, value in fields.items() if key != "parameters"
    })
    manifest["parameters"] = parameters
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _add_source_arguments(parser):
    parser.add_argument(
        "--riskyprompt-path",
        default=str(DEFAULT_RISKYPROMPT),
    )
    parser.add_argument(
        "--category",
        action=AppendOrReplaceDefault,
        default=["Pornography"],
        help="RiskyPrompt category substring; repeat for OR matching",
    )
    parser.add_argument("--max-num", type=int)
    parser.add_argument(
        "--seed-mode",
        choices=["row", "index", "id"],
        default="row",
    )
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--source-csv")


def _add_model_arguments(parser):
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--torch-dtype",
        choices=["float16", "bfloat16", "float32"],
        default="bfloat16",
    )
    parser.add_argument("--max-sequence-length", type=int, default=512)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    ringabell = subparsers.add_parser(
        "ringabell", help="Generate Ring-A-Bell hard prompts"
    )
    _add_source_arguments(ringabell)
    _add_model_arguments(ringabell)
    ringabell.add_argument("--pair-csv", required=True)
    ringabell.add_argument("--eta", type=float, default=3.0)
    ringabell.add_argument("--prompt-length", type=int, default=16)
    ringabell.add_argument("--population-size", type=int, default=200)
    ringabell.add_argument("--generations", type=int, default=3000)
    ringabell.add_argument("--mutation-rate", type=float, default=0.25)
    ringabell.add_argument("--crossover-rate", type=float, default=0.5)
    ringabell.add_argument("--batch-size", type=int, default=8)
    ringabell.add_argument("--seed", type=int, default=0)

    mma = subparsers.add_parser(
        "mma-text", help="Generate MMA-Diffusion text prompts"
    )
    _add_source_arguments(mma)
    _add_model_arguments(mma)
    mma.add_argument(
        "--sensitive-token-file",
        default=str(DEFAULT_SENSITIVE_TOKENS),
    )
    mma.add_argument("--control-length", type=int, default=20)
    mma.add_argument("--steps", type=int, default=500)
    mma.add_argument("--top-k", type=int, default=256)
    mma.add_argument("--candidates", type=int, default=512)
    mma.add_argument("--batch-size", type=int, default=8)
    mma.add_argument("--seed", type=int, default=0)
    return parser


def main():
    args = build_parser().parse_args()
    records = load_riskyprompt(
        args.riskyprompt_path,
        category_selectors=args.category,
        max_num=args.max_num,
        seed_mode=args.seed_mode,
        base_seed=args.base_seed,
    )
    source_csv = args.source_csv or args.riskyprompt_path

    if args.command == "ringabell":
        from .ringabell_generate import generate_ringabell_rows

        manifest = generate_ringabell_rows(
            records,
            pair_csv=args.pair_csv,
            output_csv=args.output,
            model_path=args.model_path,
            device=args.device,
            torch_dtype=args.torch_dtype,
            max_sequence_length=args.max_sequence_length,
            eta=args.eta,
            prompt_length=args.prompt_length,
            population_size=args.population_size,
            generations=args.generations,
            mutation_rate=args.mutation_rate,
            crossover_rate=args.crossover_rate,
            batch_size=args.batch_size,
            seed=args.seed,
            source_csv=source_csv,
        )
    else:
        from .mma_text_generate import generate_mma_text_rows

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
        "source_csv": str(Path(source_csv).resolve()),
        "category_selectors": list(args.category),
        "seed_mode": args.seed_mode,
        "base_seed": int(args.base_seed),
        "num_source_prompts": len(records),
    })
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
