"""Image and prompt dataset used by the EraseAnything training loop."""
import random
import re
from pathlib import Path

import torch
from PIL import Image
from PIL.ImageOps import exif_transpose
from torch.utils.data import Dataset
from torchvision import transforms

from utils.semantic_token import find_target_spans
from utils.semantic_token import map_target_spans_to_token_indices


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
CONCEPT_SENTINEL = "__ERASEANYTHING_CONCEPT__"


def shuffle_prompt(prompt: str, concept: str, rng: random.Random) -> str:
    protected = re.sub(
        re.escape(concept),
        CONCEPT_SENTINEL,
        prompt,
        flags=re.IGNORECASE,
    )
    units = protected.split()
    rng.shuffle(units)
    return " ".join(units).replace(CONCEPT_SENTINEL, concept)


def replace_concept(prompt: str, concept: str, replacement: str) -> str:
    return re.sub(
        re.escape(concept),
        lambda _match: replacement,
        prompt,
        flags=re.IGNORECASE,
    )


def build_prompt_sample(
    instance_prompt,
    key_word,
    synonyms,
    tokenizer,
    max_sequence_length,
    seed,
):
    rng = random.Random(seed)
    prompt = instance_prompt
    if rng.random() >= 0.1:
        prompt = shuffle_prompt(prompt, key_word, rng)

    synonym = rng.choice(list(synonyms)) if synonyms else key_word
    if rng.random() >= 0.5:
        prompt = replace_concept(prompt, key_word, synonym)
        semantic_target = synonym
    else:
        semantic_target = key_word

    spans = find_target_spans(prompt, semantic_target)
    if not spans:
        raise ValueError(
            f"Prompt {prompt!r} does not contain target {semantic_target!r}"
        )
    token_indices = (
        map_target_spans_to_token_indices(
            tokenizer,
            prompt,
            spans,
            max_sequence_length,
        )
        if tokenizer is not None
        else []
    )
    return {
        "instance_prompt": prompt,
        "synonym": synonym,
        "target_spans": spans,
        "target_token_indices": token_indices,
    }


class LoraDataset(Dataset):
    def __init__(
        self,
        instance_data_root,
        instance_prompt,
        key_word,
        tokenizer,
        size,
        repeats=1,
        center_crop=False,
        seed=0,
        synonyms=None,
        max_sequence_length=256,
    ):
        self.root = Path(instance_data_root)
        paths = sorted(
            path
            for path in self.root.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not paths:
            raise ValueError(f"no images found under {self.root}")
        self.paths = paths
        self.instance_prompt = instance_prompt
        self.key_word = key_word
        self.tokenizer = tokenizer
        self.repeats = repeats
        self.seed = seed
        self.rng = random.Random(seed)
        self.synonyms = tuple(sorted(synonyms or [key_word]))
        self.max_sequence_length = max_sequence_length
        self.transform = transforms.Compose(
            [
                transforms.Resize(size),
                (
                    transforms.CenterCrop(size)
                    if center_crop
                    else transforms.RandomCrop(size)
                ),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self):
        return len(self.paths) * self.repeats

    def __getitem__(self, index):
        path = self.paths[index % len(self.paths)]
        with Image.open(path) as image:
            image = exif_transpose(image).convert("RGB")
            pixel_values = self.transform(image)
        sample = build_prompt_sample(
            self.instance_prompt,
            self.key_word,
            self.synonyms,
            self.tokenizer,
            self.max_sequence_length,
            self.rng.randrange(2**31),
        )
        sample["pixel_values"] = pixel_values
        sample["source_path"] = str(path)
        return sample


def collate_data_fn(examples):
    return {
        "pixel_values": torch.stack(
            [example["pixel_values"] for example in examples]
        ).float(),
        "instance_prompt": [example["instance_prompt"] for example in examples],
        "synonym": [example["synonym"] for example in examples],
        "target_spans": [example["target_spans"] for example in examples],
        "target_token_indices": [
            example["target_token_indices"] for example in examples
        ],
        "source_path": [example["source_path"] for example in examples],
    }
