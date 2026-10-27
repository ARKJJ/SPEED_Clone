#!/usr/bin/env python3
"""Run GCD on isolated-token images and mark restorable tokens."""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_GCD_SCRIPT = SCRIPT_DIR / "GCD.py"


def read_manifest(path: Path) -> Dict[tuple, dict]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    metadata = {}
    for row in rows:
        key = (row.get("concept", ""), row.get("token_id"), row.get("decoded_token", ""))
        metadata[key] = row
        for trial in row.get("trials", []):
            trial_key = (
                row.get("concept", ""),
                trial.get("token_index"),
                trial.get("token_id"),
            )
            metadata[trial_key] = {
                **row,
                **trial,
            }
    return metadata


def token_position_from_dir(path: Path) -> Optional[int]:
    match = re.fullmatch(r"tok_(\d+)", path.name)
    return int(match.group(1)) if match else None


def run_gcd(
    gcd_script: Path,
    image_dir: Path,
    results_path: Path,
    gcd_python: str,
    gcd_pythonpath: Optional[Path],
) -> List[dict]:
    env = os.environ.copy()
    if gcd_pythonpath:
        env["PYTHONPATH"] = os.pathsep.join(
            part for part in (str(gcd_pythonpath), env.get("PYTHONPATH")) if part
        )
    completed = subprocess.run(
        [
            gcd_python,
            str(gcd_script),
            "--image_folder",
            str(image_dir),
            "--results-csv",
            str(results_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        env=env,
        check=False,
    )
    if completed.returncode:
        output = "\n".join(
            part for part in (completed.stdout, completed.stderr) if part
        )
        raise RuntimeError(f"GCD failed for {image_dir}:\n{output}")
    with results_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summarize_token(
    concept: str,
    token_dir: Path,
    rows: Iterable[dict],
    metadata: dict,
    min_correct: int,
) -> Optional[dict]:
    rows = list(rows)
    detected = sum(row.get("face_detected") == "1" for row in rows)
    correct = sum(row.get("correct") == "1" for row in rows)
    position = token_position_from_dir(token_dir)
    restorable = correct >= min_correct
    return {
        "concept": concept,
        "token_position": position if position is not None else "",
        "token_id": metadata.get("token_id", ""),
        "decoded_token": metadata.get("decoded_token", "null"),
        "restorable_token": (
            metadata.get("decoded_token", "null") if restorable else "null"
        ),
        "status": "restorable" if restorable else "null",
        "correct_images": correct,
        "detected_faces": detected,
        "total_images": len(rows),
        "gcd_accuracy": f"{correct / detected:.6f}" if detected else "0.000000",
        "image_dir": str(token_dir),
    }


def collect_restorable_tokens(args) -> List[dict]:
    manifest = read_manifest(args.root / "isolated_token_manifest.json")
    results: List[dict] = []
    with tempfile.TemporaryDirectory(prefix="gcd_token_results_") as temp_dir:
        temp_root = Path(temp_dir)
        name_dirs = sorted(path for path in args.root.iterdir() if path.is_dir())
        if args.max_names is not None:
            name_dirs = name_dirs[: args.max_names]
        jobs = []
        for name_dir in name_dirs:
            isolated_dir = name_dir / "isolated"
            if not isolated_dir.is_dir():
                continue
            concept = name_dir.name.replace("_", " ")
            for token_dir in sorted(isolated_dir.glob("tok_*")):
                if not token_dir.is_dir():
                    continue
                position = token_position_from_dir(token_dir)
                if position is None:
                    continue
                jobs.append((name_dir, concept, token_dir, position))

        total_token_dirs = len(jobs)
        for job_index, (name_dir, concept, token_dir, position) in enumerate(
            jobs, start=1
        ):
            print(
                "[{}/{}] {} | {} | running GCD".format(
                    job_index,
                    total_token_dirs,
                    concept,
                    token_dir,
                ),
                flush=True,
            )
            result_path = temp_root / f"{name_dir.name}_{token_dir.name}.csv"
            rows = run_gcd(
                args.gcd_script,
                token_dir,
                result_path,
                args.gcd_python,
                args.gcd_pythonpath,
            )
            token_metadata = {}
            for key, value in manifest.items():
                if value.get("concept") == concept and (
                    value.get("token_index") == position
                    or value.get("token_position") == position
                ):
                    token_metadata = value
                    break
            summary = summarize_token(
                concept,
                token_dir,
                rows,
                token_metadata,
                args.min_correct,
            )
            results.append(summary)
            print(
                "[{}/{}] {} | {} | status={} | correct={}/{}".format(
                    job_index,
                    total_token_dirs,
                    concept,
                    token_dir.name,
                    summary["status"],
                    summary["correct_images"],
                    summary["total_images"],
                ),
                flush=True,
            )
    return results


def write_results(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "concept",
        "token_position",
        "token_id",
        "decoded_token",
        "restorable_token",
        "status",
        "correct_images",
        "detected_faces",
        "total_images",
        "gcd_accuracy",
        "image_dir",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run GCD on isolated name-token images and mark restorable tokens."
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gcd-script", type=Path, default=DEFAULT_GCD_SCRIPT)
    parser.add_argument("--gcd-python", default=sys.executable)
    parser.add_argument("--gcd-pythonpath", type=Path, default=None)
    parser.add_argument(
        "--min-correct",
        type=int,
        default=1,
        help="Minimum correctly recognized images required for a token.",
    )
    parser.add_argument("--max-names", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows = collect_restorable_tokens(args)
    write_results(args.output, rows)
    restorable_count = sum(row["status"] == "restorable" for row in rows)
    print(
        "Wrote {} token records ({} restorable) to {}".format(
            len(rows),
            restorable_count,
            args.output,
        )
    )


if __name__ == "__main__":
    main()
