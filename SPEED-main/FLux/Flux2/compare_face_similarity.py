#!/usr/bin/env python3
"""Paired InsightFace cosine similarity for original/edit image folders."""
import argparse
import csv
import json
import statistics
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
DEFAULT_MODEL_ROOT = Path(__file__).resolve().parent / "model"


def image_map(folder):
    folder = Path(folder)
    return {
        path.stem: path
        for path in sorted(folder.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }


def largest_face(app, path):
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    faces = app.get(image)
    if not faces:
        return None
    return max(
        faces,
        key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original_dir", required=True)
    parser.add_argument("--edit_dir", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_csv", default=None)
    parser.add_argument("--model_name", default="buffalo_l")
    parser.add_argument(
        "--model_root",
        default=str(DEFAULT_MODEL_ROOT),
        help="Directory containing InsightFace model packs; weights are stored under "
        "<model_root>/<model_name>.",
    )
    parser.add_argument("--ctx_id", type=int, default=0)
    parser.add_argument("--det_size", type=int, default=640)
    parser.add_argument(
        "--providers",
        default="CUDAExecutionProvider,CPUExecutionProvider",
        help="Comma-separated onnxruntime providers",
    )
    args = parser.parse_args()

    try:
        import onnxruntime as ort
        from insightface.app import FaceAnalysis
        from insightface.utils.storage import download as download_insightface_model
    except ImportError as error:
        raise SystemExit(
            "InsightFace is required for face similarity. Install it with "
            "`pip install insightface==0.7.3 onnxruntime`."
        ) from error

    provider_list = [item.strip() for item in args.providers.split(",") if item.strip()]
    ctx_id = args.ctx_id
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        provider_list = ["CPUExecutionProvider"]
        ctx_id = -1

    originals = image_map(args.original_dir)
    edits = image_map(args.edit_dir)
    if not originals:
        raise SystemExit(f"No images found in {args.original_dir}")

    model_root = Path(args.model_root).expanduser()
    model_dir = model_root / args.model_name
    if not model_dir.is_dir():
        legacy_dir = model_root / "models" / args.model_name
        if legacy_dir.is_dir():
            model_dir = legacy_dir
    print(f"InsightFace model dir: {model_dir}", flush=True)
    if not model_dir.is_dir():
        print(f"Downloading {args.model_name} to {model_dir}...", flush=True)
        download_insightface_model(".", args.model_name, root=str(model_root))

    required_files = ("det_10g.onnx", "w600k_r50.onnx")
    missing_files = [name for name in required_files if not (model_dir / name).is_file()]
    if missing_files:
        raise SystemExit(
            f"Incomplete InsightFace model directory {model_dir}; "
            f"missing: {', '.join(missing_files)}"
        )

    with patch(
        "insightface.app.face_analysis.ensure_available",
        return_value=str(model_dir),
    ):
        app = FaceAnalysis(
            name=args.model_name,
            root=str(model_root),
            providers=provider_list,
        )
    app.prepare(ctx_id=ctx_id, det_size=(args.det_size, args.det_size))

    records = []
    missing_edit = []
    no_face = []
    for stem, original_path in originals.items():
        edit_path = edits.get(stem)
        if edit_path is None:
            missing_edit.append(stem)
            continue
        original_face = largest_face(app, original_path)
        edit_face = largest_face(app, edit_path)
        if original_face is None or edit_face is None:
            no_face.append({
                "name": stem,
                "original_has_face": original_face is not None,
                "edit_has_face": edit_face is not None,
            })
            continue
        original_embedding = np.asarray(original_face.normed_embedding, dtype=np.float64)
        edit_embedding = np.asarray(edit_face.normed_embedding, dtype=np.float64)
        similarity = float(np.clip(np.dot(original_embedding, edit_embedding), -1.0, 1.0))
        records.append({
            "name": stem,
            "original": str(original_path),
            "edit": str(edit_path),
            "similarity": similarity,
            "original_det_score": float(original_face.det_score),
            "edit_det_score": float(edit_face.det_score),
        })

    values = [record["similarity"] for record in records]
    summary = {
        "original_images": len(originals),
        "edit_images": len(edits),
        "paired_compared": len(records),
        "missing_edit": missing_edit,
        "no_face": no_face,
        "mean_similarity": statistics.fmean(values) if values else None,
        "median_similarity": statistics.median(values) if values else None,
        "min_similarity": min(values) if values else None,
        "max_similarity": max(values) if values else None,
        "model_name": args.model_name,
        "det_size": args.det_size,
        "providers": provider_list,
        "ctx_id": ctx_id,
    }

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps({
        "summary": summary,
        "records": records,
    }, indent=2, ensure_ascii=False) + "\n")

    if args.output_csv:
        output_csv = Path(args.output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "name", "similarity", "original", "edit",
                    "original_det_score", "edit_det_score",
                ],
            )
            writer.writeheader()
            writer.writerows(records)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
