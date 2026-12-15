"""FLUX.2-Klein inference for one or more EraseAnything LoRA checkpoints."""
import argparse
import csv
import json
import re
from pathlib import Path

import torch


def write_metadata(path: Path, metadata: dict) -> None:
    Path(path).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_metadata(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_csv_values(value):
    if value is None:
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def normalize_lora_weights(count, raw_weights, normalize=True):
    if count < 1:
        raise ValueError("at least one LoRA is required")
    items = parse_csv_values(raw_weights)
    if items:
        weights = [float(item) for item in items]
        if len(weights) != count:
            raise ValueError(
                f"received {len(weights)} LoRA weights for {count} adapters"
            )
    else:
        weights = [1.0 / count] * count if normalize else [1.0] * count
    if any(weight < 0 for weight in weights):
        raise ValueError("LoRA weights must be nonnegative")
    total = sum(weights)
    if total <= 0:
        raise ValueError("LoRA weights must have a positive sum")
    if normalize:
        weights = [weight / total for weight in weights]
    return weights


def _clean_prompt(value):
    prompt = str(value or "").strip().strip(",").strip()
    if len(prompt) >= 2 and prompt[0] == prompt[-1] == '"':
        prompt = prompt[1:-1]
    return prompt.strip()


def _first_present(row, names):
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def load_prompt_records(path, base_seed=0, max_num=None):
    path = Path(path)
    records = []
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        rows = [row for row in rows if any(str(cell).strip() for cell in row)]
        if rows and "prompt" in [str(cell).strip().lower() for cell in rows[0]]:
            header = [str(cell).strip() for cell in rows[0]]
            for index, values in enumerate(rows[1:]):
                row = dict(zip(header, values))
                prompt = _clean_prompt(row.get("prompt"))
                if not prompt:
                    continue
                seed_text = _first_present(
                    row,
                    ["evaluation_seed", "sd_seed", "seed"],
                )
                case = _first_present(
                    row,
                    ["case_number", "id", "Unnamed: 0"],
                )
                target_concept = _first_present(
                    row,
                    ["target_concept", "concept"],
                )
                records.append(
                    {
                        "prompt": prompt,
                        "seed": int(seed_text) if seed_text else base_seed + index,
                        "case_number": case or str(index),
                        "target_concept": target_concept,
                    }
                )
        else:
            for index, row in enumerate(rows):
                prompt = _clean_prompt(row[0] if row else "")
                if prompt:
                    records.append(
                        {
                            "prompt": prompt,
                            "seed": base_seed + index,
                            "case_number": str(index),
                        }
                    )
    else:
        for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            prompt = _clean_prompt(line)
            if prompt:
                records.append(
                    {
                        "prompt": prompt,
                        "seed": base_seed + index,
                        "case_number": str(index),
                    }
                )
    if max_num is not None:
        records = records[: int(max_num)]
    if not records:
        raise ValueError(f"no prompts found in {path}")
    return records


def _safe_name(value):
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return text[:80] or "case"


def _prompt_filename(prompt, seed, index, max_length=180):
    text = re.sub(r"[^\w\s.-]+", "", str(prompt))
    text = re.sub(r"\s+", " ", text).strip().replace(" ", "_")
    suffix = f"_{int(seed)}_{int(index):04d}.png"
    text = text[: max(1, max_length - len(suffix))].strip("._")
    return f"{text or 'prompt'}{suffix}"


def load_lora_adapters(pipe, lora_paths, weights, adapter_names=None):
    if not lora_paths:
        return []
    names = parse_csv_values(adapter_names)
    if not names:
        names = [f"erase_{index}" for index in range(len(lora_paths))]
    if len(names) != len(lora_paths):
        raise ValueError(
            f"received {len(names)} adapter names for {len(lora_paths)} LoRAs"
        )
    for path, name in zip(lora_paths, names):
        pipe.load_lora_weights(path, adapter_name=name)
    if len(names) == 1 and weights == [1.0]:
        pipe.set_adapters(names)
    else:
        pipe.set_adapters(names, adapter_weights=weights)
    return names


@torch.no_grad()
def generate_records(
    pipe,
    records,
    output_dir,
    height,
    width,
    num_inference_steps,
    max_sequence_length,
    filename_mode,
    manifest_extra=None,
):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "num_images": len(records),
        "height": int(height),
        "width": int(width),
        "num_inference_steps": int(num_inference_steps),
        "max_sequence_length": int(max_sequence_length),
        "records": [],
    }
    if manifest_extra:
        manifest.update(manifest_extra)

    for index, record in enumerate(records):
        generator = torch.Generator(device=pipe.device).manual_seed(
            int(record["seed"])
        )
        image = pipe(
            prompt=record["prompt"],
            generator=generator,
            height=int(height),
            width=int(width),
            num_inference_steps=int(num_inference_steps),
            max_sequence_length=int(max_sequence_length),
        ).images[0]
        if filename_mode == "prompt":
            filename = _prompt_filename(
                record["prompt"],
                record["seed"],
                index,
            )
        else:
            filename = f"{index:04d}_{_safe_name(record['case_number'])}.png"
        image.save(output / filename)
        manifest["records"].append(
            {
                "file": filename,
                "prompt": record["prompt"],
                "seed": int(record["seed"]),
                "case_number": str(record["case_number"]),
                "target_concept": record.get("target_concept"),
            }
        )
    write_metadata(output / "manifest.json", manifest)
    return manifest


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--lora", help="Comma-separated LoRA checkpoint directories")
    parser.add_argument("--lora-weights", help="Comma-separated LoRA weights")
    parser.add_argument("--lora-adapter-names")
    parser.add_argument("--no-normalize-lora-weights", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt", default="a photo of a person")
    parser.add_argument("--prompt-file")
    parser.add_argument("--max-num", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-lora", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("--num-inference-steps", type=int, default=28)
    parser.add_argument(
        "--filename-mode",
        choices=["index", "prompt"],
        default="index",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    from diffusers import Flux2KleinPipeline

    lora_paths = [] if args.skip_lora else parse_csv_values(args.lora)
    if not args.skip_lora and not lora_paths:
        raise ValueError("--lora is required unless --skip-lora is set")
    weights = normalize_lora_weights(
        len(lora_paths),
        args.lora_weights,
        normalize=not args.no_normalize_lora_weights,
    ) if lora_paths else []

    records = (
        load_prompt_records(args.prompt_file, args.seed, args.max_num)
        if args.prompt_file
        else [
            {
                "prompt": args.prompt,
                "seed": args.seed,
                "case_number": "0",
            }
        ]
    )
    pipe = Flux2KleinPipeline.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        local_files_only=Path(args.model).is_dir(),
    ).to(args.device)
    adapter_names = load_lora_adapters(
        pipe,
        lora_paths,
        weights,
        args.lora_adapter_names,
    )
    generate_records(
        pipe,
        records,
        output_dir=args.output,
        height=args.height,
        width=args.width,
        num_inference_steps=args.num_inference_steps,
        max_sequence_length=args.max_sequence_length,
        filename_mode=args.filename_mode,
        manifest_extra={
            "lora_paths": lora_paths,
            "lora_adapter_names": adapter_names,
            "lora_weights": weights,
        },
    )


if __name__ == "__main__":
    main()
