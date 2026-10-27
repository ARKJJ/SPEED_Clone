import argparse
import os
import traceback

import torch
from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer


def _as_feature_tensor(output):
    if torch.is_tensor(output):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0]
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise TypeError(f"Cannot extract feature tensor from {type(output).__name__}")


class GenerateDataset(Dataset):
    def __init__(self, path, content, sub_root):
        root_path = os.path.join(path, content, sub_root)
        if not os.path.isdir(root_path):
            raise FileNotFoundError(f"Missing image directory: {root_path}")
        self.images = [
            os.path.join(root_path, name)
            for name in sorted(os.listdir(root_path))
            if name.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        ]
        if not self.images:
            raise RuntimeError(f"No images found in {root_path}")
        self.texts = [
            "_".join(os.path.splitext(os.path.basename(path))[0].split("_")[:-1])
            for path in self.images
        ]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return {
            "text": self.texts[idx],
            "image": self.images[idx],
        }


class CLIPScore:
    def __init__(
        self,
        version,
        device="cuda" if torch.cuda.is_available() else "cpu",
    ):
        if not os.path.isdir(version):
            raise FileNotFoundError(
                "CLIP_MODEL_PATH must point to an existing local directory; "
                f"got {version!r}. This scorer will not download models."
            )
        load_kwargs = {"local_files_only": True}
        self.model = CLIPModel.from_pretrained(version, **load_kwargs).to(device)
        self.processor = CLIPProcessor.from_pretrained(version, **load_kwargs)
        self.tokenizer = CLIPTokenizer.from_pretrained(version, **load_kwargs)
        self.device = device

    def __call__(self, dataloader):
        total_score = 0.0
        for item in dataloader:
            total_score += self.model_output(
                images=item["image"],
                texts=item["text"],
            ).mean().item()
        return total_score / len(dataloader)

    def model_output(self, images, texts):
        image_inputs = self.processor(
            images=[Image.open(path).convert("RGB") for path in images],
            return_tensors="pt",
        ).to(self.device)
        text_inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(self.device)
        image_features = _as_feature_tensor(
            self.model.get_image_features(**image_inputs)
        )
        text_features = _as_feature_tensor(
            self.model.get_text_features(**text_inputs)
        )
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)
        return (image_features * text_features).sum(-1)


def find_root_paths(root_dir, sub_root):
    return sorted(
        {
            os.path.abspath(os.path.join(dirpath, ".."))
            for dirpath, dirnames, _ in os.walk(root_dir)
            if sub_root in dirnames
        }
    )


def has_cs_record(text, content):
    return any(
        line.startswith(f"{content}:")
        and "Edit CS" in line
        and "Baseline CS" in line
        for line in text.splitlines()
    )


def main():
    parser = argparse.ArgumentParser(description="Calculate CLIP CS only.")
    parser.add_argument("--contents", type=str, required=True)
    parser.add_argument("--root_path", type=str, required=True)
    parser.add_argument("--sub_root", type=str, default="edit")
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument(
        "--clip_model_path",
        type=str,
        default=os.environ.get("CLIP_MODEL_PATH"),
        required=os.environ.get("CLIP_MODEL_PATH") is None,
        help="Existing local CLIP directory. No network download is attempted.",
    )
    parser.add_argument(
        "--baseline_sub_root",
        type=str,
        default="original",
        help="Sibling output directory used for baseline CS.",
    )
    args = parser.parse_args()

    contents = [item.strip() for item in args.contents.split(",") if item.strip()]
    root_paths = find_root_paths(args.root_path, args.sub_root)
    if not root_paths:
        raise RuntimeError(f"No '{args.sub_root}' directories found under {args.root_path}")

    calculator = CLIPScore(args.clip_model_path)
    for root_path in root_paths:
        save_txt = os.path.join(root_path, "record_metrics.txt")
        try:
            with open(save_txt, "a+", encoding="utf-8") as handle:
                handle.seek(0)
                existing = handle.read()
                handle.write("***************************\n")
                handle.write(f"Calculating CS-only metrics for {root_path}\n")

                for content in tqdm(contents):
                    if has_cs_record(existing, content):
                        continue
                    edit_dataset = GenerateDataset(root_path, content, args.sub_root)
                    baseline_dataset = GenerateDataset(
                        root_path,
                        content,
                        args.baseline_sub_root,
                    )
                    edit_cs = calculator(
                        DataLoader(edit_dataset, batch_size=args.batch_size)
                    )
                    baseline_cs = calculator(
                        DataLoader(baseline_dataset, batch_size=args.batch_size)
                    )
                    handle.write(
                        f"{content}: Edit CS is {edit_cs * 100}, "
                        f"Baseline CS is {baseline_cs * 100}\n"
                    )
                    handle.flush()
        except Exception as exc:
            traceback.print_exc()
            raise RuntimeError(f"Failed to calculate CS for {root_path}") from exc


if __name__ == "__main__":
    main()
