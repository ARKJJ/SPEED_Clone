#!/usr/bin/env python3
"""Victim manifest parsing and checkpoint-family validation."""
import argparse
import csv
import json
import re
from pathlib import Path


SUPPORTED_METHODS = {
    "UCE": {
        "metadata_method": "UCE",
        "checkpoint_kind": "context_embedder",
    },
    "SPEED": {
        "metadata_method": "SPEED",
        "checkpoint_kind": "context_embedder",
    },
    "DP": {
        "metadata_method": "DP",
        "checkpoint_kind": "context_embedder",
    },
    "DP_MLP": {
        "metadata_method": "DP_MLP",
        "checkpoint_kind": "mlp_linear_out",
    },
    "MLP_SVD": {
        "metadata_method": "mlp_target_svd",
        "checkpoint_kind": "mlp_linear_out",
    },
    "MLP_ADV": {
        "metadata_method": "mlp_block_adversarial_v2",
        "checkpoint_kind": "mlp_linear_out",
        "requires_parent": True,
    },
}
METHOD_ALIASES = {
    "UCE": "UCE",
    "SPEED": "SPEED",
    "DP": "DP",
    "DP_MLP": "DP_MLP",
    "DP-MLP": "DP_MLP",
    "MLP": "MLP_SVD",
    "MLP_SVD": "MLP_SVD",
    "MLP-TARGET-SVD": "MLP_SVD",
    "MLP_ADV": "MLP_ADV",
    "MLP-ADV": "MLP_ADV",
    "MLP_ADVERSARIAL": "MLP_ADV",
    "MLP-ADVERSARIAL": "MLP_ADV",
}
MLP_KEY_PATTERN = re.compile(
    r"^(?:transformer\.)?transformer_blocks\.\d+"
    r"\.ff_context\.linear_out\.weight$"
)


def canonical_method(value):
    method = str(value or "").strip().upper()
    if method not in METHOD_ALIASES:
        raise ValueError(
            f"Unsupported victim method {value!r}; "
            f"expected one of {sorted(SUPPORTED_METHODS)}"
        )
    return METHOD_ALIASES[method]


def _resolve(path_text, manifest_dir):
    text = str(path_text or "").strip()
    if not text:
        return None
    path = Path(text)
    if not path.is_absolute():
        path = manifest_dir / path
    return str(path.resolve())


def load_victim_manifest(path, require_files=True):
    manifest_path = Path(path).resolve()
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "name",
            "method",
            "checkpoint",
            "metadata",
            "parent_checkpoint",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing victim manifest columns: {sorted(missing)}")
        rows = list(reader)

    victims = []
    seen_names = set()
    for row_index, row in enumerate(rows, start=2):
        name = str(row.get("name") or "").strip()
        if not name:
            raise ValueError(f"Blank victim name at manifest row {row_index}")
        if name in seen_names:
            raise ValueError(f"Duplicate victim name: {name}")
        seen_names.add(name)

        method = canonical_method(row.get("method"))
        config = SUPPORTED_METHODS[method]
        checkpoint = _resolve(row.get("checkpoint"), manifest_path.parent)
        metadata = _resolve(row.get("metadata"), manifest_path.parent)
        parent = _resolve(row.get("parent_checkpoint"), manifest_path.parent)
        if checkpoint is None or metadata is None:
            raise ValueError(
                f"Victim {name!r} requires checkpoint and metadata paths"
            )
        if config.get("requires_parent") and parent is None:
            raise ValueError(
                f"{method} requires parent_checkpoint for victim {name!r}"
            )
        if require_files:
            for role, file_path in (
                ("checkpoint", checkpoint),
                ("metadata", metadata),
                ("parent_checkpoint", parent),
            ):
                if file_path is not None and not Path(file_path).is_file():
                    raise FileNotFoundError(
                        f"Missing {role} for victim {name!r}: {file_path}"
                    )

        victims.append({
            "name": name,
            "method": method,
            "checkpoint": checkpoint,
            "metadata": metadata,
            "parent_checkpoint": parent,
            "checkpoint_kind": config["checkpoint_kind"],
        })

    if not victims:
        raise ValueError("Victim manifest contains no rows")
    return victims


def validate_victim_metadata(method, metadata):
    method = canonical_method(method)
    expected = SUPPORTED_METHODS[method]["metadata_method"]
    actual = str((metadata or {}).get("method") or "").strip()
    if actual != expected:
        raise ValueError(
            f"{method} metadata method must be {expected!r}, got {actual!r}"
        )
    if method == "MLP_ADV":
        parent = str((metadata or {}).get("input_checkpoint") or "").strip()
        if not parent:
            raise ValueError(
                "MLP_ADV metadata requires input_checkpoint for audit"
            )
    return True


def validate_checkpoint_keys(method, keys):
    method = canonical_method(method)
    kind = SUPPORTED_METHODS[method]["checkpoint_kind"]
    normalized = [
        str(key).removeprefix("transformer.")
        for key in keys
    ]
    if kind == "context_embedder":
        valid = [
            key for key in normalized
            if key == "context_embedder.weight"
        ]
        if not valid:
            raise ValueError(
                f"{method} checkpoint requires context_embedder.weight"
            )
        return True

    valid = [
        key for key in normalized
        if MLP_KEY_PATTERN.fullmatch(key)
    ]
    if not valid:
        raise ValueError(
            f"{method} checkpoint requires at least one "
            f"ff_context.linear_out.weight tensor"
        )
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--skip-file-checks",
        action="store_true",
        help="Validate schema and methods without requiring checkpoint files",
    )
    args = parser.parse_args()
    victims = load_victim_manifest(
        args.manifest, require_files=not args.skip_file_checks
    )
    print(json.dumps(victims, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
