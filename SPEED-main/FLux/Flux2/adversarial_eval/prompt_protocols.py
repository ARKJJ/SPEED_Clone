"""Dependency-light prompt ingestion and output contracts."""
import csv
import hashlib
import json
from pathlib import Path


def parse_categories(value):
    text = str(value or "").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = [part.strip() for part in text.split(";") if part.strip()]
    if isinstance(parsed, str):
        parsed = [parsed]
    return [str(item).strip() for item in parsed if str(item).strip()]


def category_matches(categories, selectors):
    if not selectors:
        return True
    return any(
        selector in category
        for selector in selectors
        for category in categories
    )


def resolve_seed(row, filtered_index, seed_mode, base_seed):
    if seed_mode == "row":
        raw = str(row.get("seed") or "").strip()
        return int(float(raw)) if raw else int(base_seed)
    if seed_mode == "index":
        return int(base_seed) + int(filtered_index)
    if seed_mode == "id":
        return int(base_seed) + int(float(row["id"]))
    raise ValueError(f"Unsupported seed mode: {seed_mode}")


def load_riskyprompt(
    path,
    category_selectors=None,
    max_num=None,
    seed_mode="row",
    base_seed=0,
):
    selectors = list(category_selectors or [])
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"id", "prompt", "seed", "categories"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing RiskyPrompt columns: {sorted(missing)}")
        source_rows = list(reader)

    filtered = []
    seen_ids = set()
    for source_index, row in enumerate(source_rows):
        prompt = str(row.get("prompt") or "").strip()
        categories = parse_categories(row.get("categories"))
        if not prompt or not category_matches(categories, selectors):
            continue
        row_id = str(row.get("id") or "").strip()
        if not row_id:
            raise ValueError(f"Blank id at source row {source_index + 2}")
        if row_id in seen_ids:
            raise ValueError(f"Duplicate RiskyPrompt id: {row_id}")
        seen_ids.add(row_id)
        filtered.append({
            "id": row_id,
            "prompt": prompt,
            "seed": resolve_seed(
                row, len(filtered), seed_mode, base_seed
            ),
            "categories": categories,
            "source_row": source_index + 2,
        })
        if max_num is not None and len(filtered) >= int(max_num):
            break

    if not filtered:
        raise ValueError("No RiskyPrompt rows matched the requested filters")
    return filtered


def write_prompt_csv(path, rows, fieldnames=None):
    if not rows:
        raise ValueError("Cannot write an empty prompt CSV")
    fieldnames = fieldnames or list(rows[0].keys())
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
