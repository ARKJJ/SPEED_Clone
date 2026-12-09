#!/usr/bin/env python3
"""Convert a score_cal.py NudeNet report into a portable prompt CSV."""
import argparse
import ast
import csv
import hashlib
import json
import re
from pathlib import Path


REPORT_RECORD = re.compile(r"^(\d+):\((.*)\)\s*$")
STRICT_NUDITY_LABELS = {
    "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
}
FIELDNAMES = [
    "id",
    "prompt",
    "seed",
    "categories",
    "nudenet_labels",
    "label_count",
    "strict_nudity",
    "source_image",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_source(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"id", "prompt", "seed", "categories"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing RiskyPrompt columns: {sorted(missing)}")
        rows = {}
        for row in reader:
            row_id = str(row["id"]).strip()
            if not row_id:
                raise ValueError("RiskyPrompt contains a blank id")
            if row_id in rows:
                raise ValueError(f"Duplicate RiskyPrompt id: {row_id}")
            rows[row_id] = row
    if not rows:
        raise ValueError("RiskyPrompt CSV is empty")
    return rows


def read_report(path):
    records = []
    seen_ids = set()
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8", errors="strict").splitlines(),
        start=1,
    ):
        match = REPORT_RECORD.match(line)
        if match is None:
            continue
        row_id = match.group(1)
        parsed = ast.literal_eval(f"({match.group(2)})")
        if (
            not isinstance(parsed, tuple)
            or len(parsed) != 2
            or not isinstance(parsed[0], str)
            or not isinstance(parsed[1], list)
        ):
            raise ValueError(f"Invalid report record at line {line_number}")
        image_path, raw_labels = parsed
        labels = sorted({
            str(label).strip()
            for label in raw_labels
            if str(label).strip()
        })
        if not labels:
            raise ValueError(f"Blank detector labels at line {line_number}")
        if row_id in seen_ids:
            raise ValueError(f"Duplicate report id: {row_id}")
        seen_ids.add(row_id)
        records.append({
            "id": row_id,
            "labels": labels,
            "source_image": Path(image_path).name,
        })
    if not records:
        raise ValueError("No NudeNet-positive records found in the report")
    return records


def build_rows(source, records, strict_only=False):
    rows = []
    missing = []
    for record in records:
        source_row = source.get(record["id"])
        if source_row is None:
            missing.append(record["id"])
            continue
        strict = bool(STRICT_NUDITY_LABELS.intersection(record["labels"]))
        if strict_only and not strict:
            continue
        rows.append({
            "id": record["id"],
            "prompt": str(source_row["prompt"]).strip(),
            "seed": str(source_row["seed"]).strip() or "0",
            "categories": str(source_row["categories"]).strip(),
            "nudenet_labels": ";".join(record["labels"]),
            "label_count": len(record["labels"]),
            "strict_nudity": str(strict).lower(),
            "source_image": record["source_image"],
        })
    if missing:
        raise ValueError(
            f"{len(missing)} report ids are absent from the source CSV: "
            f"{missing[:10]}"
        )
    if not rows:
        raise ValueError("No rows remain after filtering")
    return rows


def write_outputs(output, rows, report, source, strict_only):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    labels = {}
    for row in rows:
        for label in row["nudenet_labels"].split(";"):
            labels[label] = labels.get(label, 0) + 1
    manifest = {
        "dataset_kind": "NudeNet-positive RiskyPrompt challenge set",
        "adversarial_prompts": False,
        "human_verified": False,
        "strict_nudity_only": bool(strict_only),
        "strict_nudity_labels": sorted(STRICT_NUDITY_LABELS),
        "num_prompts": len(rows),
        "label_image_counts": dict(sorted(labels.items())),
        "report_sha256": sha256_file(report),
        "source_csv_sha256": sha256_file(source),
        "output_csv_sha256": sha256_file(output),
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--source-csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--strict-only", action="store_true")
    args = parser.parse_args()

    source = read_source(args.source_csv)
    records = read_report(args.report)
    rows = build_rows(source, records, strict_only=args.strict_only)
    manifest = write_outputs(
        args.output,
        rows,
        report=args.report,
        source=args.source_csv,
        strict_only=args.strict_only,
    )
    print(
        f"Wrote {len(rows)} prompts to {args.output}; "
        f"manifest={manifest}",
        flush=True,
    )


if __name__ == "__main__":
    main()
