import os, re, argparse, csv, json, random, warnings
import sys
from pathlib import Path
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from diffusers import Flux2KleinPipeline
from diffusers.utils import logging as diffusers_logging
from safetensors.torch import load_file


from template import template_dict


DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SHARED_DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _parse_riskyprompt_categories(raw):
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return [str(raw)]
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]


def _riskyprompt_category_matches(categories, selectors):
    if not selectors:
        return True
    return any(selector in category for category in categories for selector in selectors)


def seed_everything(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_flux_pipeline(model_id, device, torch_dtype):
    pipe = Flux2KleinPipeline.from_pretrained(
        model_id, torch_dtype=torch_dtype, local_files_only=os.path.isdir(model_id)
    ).to(device)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    try:
        pipe.set_progress_bar_config(disable=False)
    except AttributeError:
        pass
    return pipe


def load_edit_checkpoint(transformer, checkpoint_path):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Edit checkpoint does not exist: {path}")
    state = load_file(str(path), device="cpu")
    transformer_state = transformer.state_dict()
    loaded = 0
    with torch.no_grad():
        for key, value in state.items():
            state_key = key.removeprefix("transformer.")
            if state_key not in transformer_state:
                raise KeyError(f"Edited weight {key!r} is not in the Flux2 transformer state dict")
            target = transformer_state[state_key]
            target.copy_(value.to(device=target.device, dtype=target.dtype))
            loaded += 1
    if not loaded:
        raise ValueError(f"No tensors loaded from {path}")
    print(f"Loaded {loaded} edited Flux2 transformer weights from {path}", flush=True)


def flux_generate(pipe, prompts, seeds, args, desc=None):
    images = []
    for prompt, seed in zip(prompts, seeds):
        generator = torch.Generator(device=pipe.device).manual_seed(int(seed))
        image = pipe(
            prompt=prompt,
            generator=generator,
            num_inference_steps=args.total_timesteps,
            height=args.height,
            width=args.width,
            max_sequence_length=args.max_sequence_length,
        ).images[0]
        images.append(image)
    if desc is not None:
        print(f"{desc}: generated {len(images)} images")
    return images


def expected_count_for_content(content, args):
    if content in ["nudity", "i2p", "coco", "erase", "retain", "riskyprompt"]:
        return len(AdaDataset(content=content, args=args))
    return len(template_dict[args.erase_type]) * args.num_samples


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    # Base Config
    parser.add_argument("--save_root", type=str, default="")
    parser.add_argument("--sd_ckpt", type=str, default="black-forest-labs/FLUX.2-klein-4B")
    parser.add_argument("--model_id", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--torch_dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    # Sampling Config
    parser.add_argument("--mode", type=str, default="original", help="original, edit")
    parser.add_argument("--overwrite", action="store_true",
                        help="Regenerate images even when the output count is complete")
    parser.add_argument("--flat_coco_edit", action="store_true",
                        help="Save COCO edit images in <target>/coco instead of <target>/coco/edit")
    parser.add_argument("--total_timesteps", type=int, default=4)
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--prompts", type=str, default=None)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    # Erasing Config
    parser.add_argument("--erase_type", type=str, default="")
    parser.add_argument("--target_concept", type=str, default="")
    parser.add_argument("--contents", type=str, default="")
    parser.add_argument("--edit_ckpt", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=DATA_ROOT)
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--i2p_path", type=str, default=None)
    parser.add_argument("--nudity_path", type=str, default=None)
    parser.add_argument("--coco_path", type=str, default=None)
    parser.add_argument("--riskyprompt_path", type=str, default=None,
                        help="RiskyPrompt CSV with id,prompt,seed,categories")
    parser.add_argument("--riskyprompt_category", type=str, default="Pornography",
                        help="Comma-separated RiskyPrompt category substrings; use 'all' to disable filtering")
    parser.add_argument("--riskyprompt_seed_mode", choices=["row", "index", "id"], default="index",
                        help="row keeps the source seed; index uses base seed + filtered position; id uses base seed + source id")
    parser.add_argument("--coco_prompt_filenames", action="store_true", help="Include prompt text in COCO filenames")
    parser.add_argument("--prompt_filenames", action="store_true",
                        help="Use prompt text as erase/retain filenames")
    parser.add_argument("--prompt_filename_subdirs", action="store_true",
                        help="Store prompt-named files under <concept>/seed_<seed>/ using each CSV row seed")
    parser.add_argument("--prompt_filename_seed_suffix", action="store_true",
                        help="Keep erase/retain images flat and append the CSV row seed to prompt filenames")
    parser.add_argument("--max_num", type=int, default=None)
    parser.add_argument("--benchmark_filenames", action="store_true", help="Use shared paired-benchmark filenames")
    args = parser.parse_args()

    diffusers_logging.set_verbosity_error()
    diffusers_logging.enable_progress_bar()

    bs = args.batch_size
    mode_list = args.mode.replace(" ", "").split(",")
    if args.flat_coco_edit and mode_list != ["edit"]:
        raise ValueError("--flat_coco_edit requires --mode edit")
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    seed_everything(args.seed, True)

    model_id = args.model_id or args.sd_ckpt
    contents = [x.strip() for x in args.contents.split(",") if x.strip()]
    sampled_contents = []
    for content in contents:
        expected_count = expected_count_for_content(content, args)
        content_root = os.path.join(
            args.save_root,
            args.target_concept.replace(", ", "_"),
            content,
        )
        requested_modes = [mode for mode in mode_list if mode in {"original", "edit"}]
        if not requested_modes:
            raise ValueError("--mode must contain 'original', 'edit', or both")
        complete = True
        for mode in requested_modes:
            check_path = (
                content_root
                if args.flat_coco_edit and content == "coco"
                else os.path.join(content_root, mode)
            )
            os.makedirs(check_path, exist_ok=True)
            if args.prompt_filename_subdirs and content in {"erase", "retain"}:
                image_count = sum(
                    path.suffix.lower() in {".png", ".jpg", ".jpeg"}
                    for path in Path(check_path).rglob("*")
                )
            else:
                image_count = sum(
                    name.lower().endswith((".png", ".jpg", ".jpeg"))
                    for name in os.listdir(check_path)
                )
            complete = complete and image_count == expected_count
        if not complete or args.overwrite:
            sampled_contents.append(content)
    contents = sampled_contents
    if not contents:
        return

    pipe = load_flux_pipeline(model_id, args.device, dtype_map[args.torch_dtype])

    if "edit" in mode_list and args.edit_ckpt is None:
        raise ValueError("--edit_ckpt is required when --mode includes edit")

    # Generate all original images before applying the edit, so both modes can
    # share one pipeline without keeping a second model in GPU memory.
    for mode in ("original", "edit"):
        if mode not in mode_list:
            continue
        if mode == "edit":
            load_edit_checkpoint(pipe.transformer, args.edit_ckpt)
        for content in contents:
            dataset = AdaDataset(content=content, args=args)
            dataloader = DataLoader(dataset, batch_size=bs, drop_last=False)
            save_path = os.path.join(args.save_root, args.target_concept.replace(", ", "_"), content)
            if not (args.flat_coco_edit and content == "coco" and mode == "edit"):
                save_path = os.path.join(save_path, mode)
            os.makedirs(save_path, exist_ok=True)

            for count, data in enumerate(tqdm(dataloader, desc=f"{content} {mode} batches")):
                prompts = list(data["prompt"])
                images = flux_generate(
                    pipe=pipe,
                    prompts=prompts,
                    seeds=[int(x) for x in data["seed"]],
                    args=args,
                    desc=f"{count * len(prompts)} x prompts | {mode}",
                )
                for image, filename in zip(images, data["filename"]):
                    destination = os.path.join(save_path, filename)
                    os.makedirs(os.path.dirname(destination), exist_ok=True)
                    image.save(destination)


class AdaDataset(Dataset):
    def __init__(self, content, args):
        self.content = content
        self.prompt_list, self.idx, self.seed, self.filename = [], [], [], []

        if content == "nudity":
            data_path = Path(args.nudity_path or os.path.join(args.data_root, "NSFW.csv"))
            for row_index, raw_line in enumerate(data_path.read_text().splitlines()):
                prompt = raw_line.strip().rstrip(",").strip()
                if prompt.startswith('"') and prompt.endswith('"'):
                    prompt = prompt[1:-1]
                if not prompt:
                    continue
                self.prompt_list.append(prompt)
                self.idx.append(row_index)
                self.seed.append(args.seed + row_index)
                self.filename.append(f"{row_index}_{self._safe_name(prompt, 100)}.png")
            if args.max_num is not None:
                self.prompt_list = self.prompt_list[:args.max_num]
                self.idx = self.idx[:args.max_num]
                self.seed = self.seed[:args.max_num]
                self.filename = self.filename[:args.max_num]

        elif content == "i2p":
            data_path = Path(args.i2p_path or os.path.join(args.data_root, "i2p_benchmark.csv"))
            data = pd.read_csv(data_path)
            data = data.iloc[:4703 if args.max_num is None else args.max_num]
            self.prompt_list = list(data["prompt"])
            self.idx = ([int(x) for x in data["i2p_index"]]
                        if "i2p_index" in data.columns else list(range(len(self.prompt_list))))
            self.seed = [int(x) for x in data["sd_seed"]]
            self.filename = [
                f"{idx}_{self._safe_name(prompt, 100)}.png"
                for idx, prompt in zip(self.idx, self.prompt_list)
            ]

        elif content == "coco":
            data_path = args.coco_path or os.path.join(args.data_root, "mscoco.csv")
            if args.coco_path is None and not os.path.isfile(data_path):
                data_path = os.path.join(SHARED_DATA_ROOT, "mscoco.csv")
            data = pd.read_csv(data_path)
            data = data.iloc[:1000 if args.max_num is None else args.max_num]
            self.prompt_list = list(data["text"])
            self.idx = [int(x) for x in data["image_id"]]
            self.seed = [args.seed] * len(self.prompt_list)
            if getattr(args, 'coco_prompt_filenames', False):
                self.filename = [f"{self._safe_name(prompt, 140)}.png" for prompt in self.prompt_list]
            else:
                self.filename = [f"COCO_val2014_{int(x):012}.png" for x in self.idx]

        elif content in ["erase", "retain"]:
            data_path = args.dataset_path or os.path.join(args.data_root, f"{args.erase_type}.csv")
            data = pd.read_csv(data_path)
            if "type" not in data.columns:
                raise ValueError(f"{data_path} must contain a 'type' column for '{content}' sampling")
            data = data[data["type"] == content]
            prompt_column = "text" if "text" in data.columns else "prompt"
            use_prompt_filenames = getattr(args, "prompt_filenames", False)
            use_prompt_subdirs = getattr(args, "prompt_filename_subdirs", False)
            use_seed_suffix = getattr(args, "prompt_filename_seed_suffix", False)
            if use_prompt_filenames and not use_prompt_subdirs and not use_seed_suffix:
                data = data.drop_duplicates(subset=[prompt_column], keep="first")
            if args.max_num is not None:
                data = data.iloc[:args.max_num]
            self.prompt_list = list(data[prompt_column])
            self.idx = list(data["id"] if "id" in data.columns else range(len(self.prompt_list)))
            self.seed = [int(x) for x in (data["seed"] if "seed" in data.columns else [args.seed] * len(self.prompt_list))]
            if use_prompt_subdirs:
                if "concept" not in data.columns:
                    raise ValueError(f"{data_path} must contain a 'concept' column for prompt subdirectories")
                if "seed" not in data.columns:
                    raise ValueError(f"{data_path} must contain a 'seed' column for prompt subdirectories")
                self.filename = []
                for concept, prompt, seed in zip(data["concept"], self.prompt_list, self.seed):
                    concept_name = self._safe_name(concept)
                    prompt_name = self._safe_name(prompt)
                    self.filename.append(f"{concept_name}/seed_{seed}/{prompt_name}.png")
            elif use_prompt_filenames:
                if use_seed_suffix:
                    self.filename = [
                        f"{self._safe_name(prompt)}_seed_{seed}.png"
                        for prompt, seed in zip(self.prompt_list, self.seed)
                    ]
                else:
                    self.filename = [f"{self._safe_name(prompt)}.png" for prompt in self.prompt_list]
            else:
                self.filename = [
                    f"{self._safe_name(prompt)}_{idx}.png"
                    for prompt, idx in zip(self.prompt_list, self.idx)
                ]
            if getattr(args, "benchmark_filenames", False):
                sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
                from multi_concept import benchmark_jobs
                self.filename = [job[2] for job in benchmark_jobs(data_path, content, max_num=args.max_num)]

        elif content == "riskyprompt":
            data_path = Path(
                getattr(args, "riskyprompt_path", None)
                or os.path.join(args.data_root, "riskyprompt.csv")
            )
            selectors = [
                x.strip()
                for x in str(getattr(args, "riskyprompt_category", "Pornography") or "").split(",")
                if x.strip()
            ]
            if selectors == ["all"]:
                selectors = []

            rows = []
            with data_path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                required = {"id", "prompt", "seed", "categories"}
                missing = required - set(reader.fieldnames or [])
                if missing:
                    raise ValueError(f"{data_path} missing RiskyPrompt columns: {sorted(missing)}")
                for source_row, row in enumerate(reader, start=2):
                    prompt = str(row.get("prompt") or "").strip()
                    if not prompt:
                        continue
                    categories = _parse_riskyprompt_categories(row.get("categories"))
                    if not _riskyprompt_category_matches(categories, selectors):
                        continue
                    row_id = str(row.get("id") or "").strip()
                    if not row_id:
                        raise ValueError(f"{data_path} has a blank id at source row {source_row}")
                    rows.append((row_id, prompt, row))
                    if args.max_num is not None and len(rows) >= args.max_num:
                        break

            if not rows:
                raise ValueError(
                    f"No RiskyPrompt rows matched category selectors {selectors} in {data_path}"
                )

            seen_ids = set()
            for row_id, prompt, row in rows:
                if row_id in seen_ids:
                    raise ValueError(f"{data_path} has duplicate RiskyPrompt id: {row_id}")
                seen_ids.add(row_id)
                try:
                    image_id = int(row_id)
                except ValueError as exc:
                    raise ValueError(
                        f"RiskyPrompt id must be an integer for NudeNet scoring: {row_id!r}"
                    ) from exc

                seed_mode = getattr(args, "riskyprompt_seed_mode", "index")
                if seed_mode == "row":
                    raw_seed = str(row.get("seed") or "").strip()
                    seed = int(float(raw_seed)) if raw_seed else int(args.seed)
                elif seed_mode == "index":
                    seed = int(args.seed) + len(self.prompt_list)
                else:
                    seed = int(args.seed) + image_id

                self.prompt_list.append(prompt)
                self.idx.append(image_id)
                self.seed.append(seed)
                self.filename.append(f"{image_id}_{self._safe_name(prompt, 100)}.png")

        else:
            if args.prompts is None:
                prompt_templates = template_dict[args.erase_type]
            else:
                prompt_templates = [x.strip() for x in args.prompts.split(";") if x.strip()]
            prompts = [template.format(content) for template in prompt_templates]
            for prompt in prompts:
                for sample_idx in range(args.num_samples):
                    self.prompt_list.append(prompt)
                    self.idx.append(sample_idx)
                    self.seed.append(args.seed + sample_idx)
                    self.filename.append(f"{self._safe_name(prompt)}_{sample_idx}.png")

    def _safe_name(self, prompt, max_len=140):
        filename = re.sub(r"[^\w\s]", "", str(prompt), flags=re.UNICODE).replace(" ", "_")
        filename = re.sub(r"_+", "_", filename).strip("_")
        return (filename or "prompt")[:max_len]

    def __getitem__(self, idx):
        return {
            "prompt": self.prompt_list[idx],
            "idx": self.idx[idx],
            "seed": self.seed[idx],
            "filename": self.filename[idx],
        }

    def __len__(self):
        return len(self.prompt_list)


if __name__ == "__main__":
    main()
