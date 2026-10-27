import argparse
import copy
import os
import re
import warnings

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
warnings.filterwarnings("ignore")

import torch
from diffusers import QwenImage21Pipeline
from diffusers.utils import logging as diffusers_logging
from PIL import Image
from safetensors.torch import load_file

from template import template_dict


MODEL_ID = "Qwen/Qwen-Image-2.1"


def load_pipeline(model_id, device, torch_dtype, local_files_only=False):
    pipeline_kwargs = {"torch_dtype": torch_dtype}
    if local_files_only:
        pipeline_kwargs["local_files_only"] = True
    pipe = QwenImage21Pipeline.from_pretrained(
        model_id,
        **pipeline_kwargs,
    ).to(device)
    print(f"Loaded Qwen-Image 2.1 pipeline: {type(pipe).__name__} | model_id={model_id}")
    return pipe


def load_edit_weights(pipe, edit_ckpt):
    edit_state_dict = load_file(edit_ckpt, device="cpu")
    transformer_state = pipe.transformer.state_dict()
    print(f"Loading edited transformer weights from {edit_ckpt}")
    print(f"Edited checkpoint keys: {len(edit_state_dict)}")

    max_pre_load_diff = 0.0
    max_post_load_diff = 0.0
    for key, value in edit_state_dict.items():
        state_key = key[len("transformer."):] if key.startswith("transformer.") else key
        if state_key not in transformer_state:
            raise KeyError(
                f"Edited weight {key!r} is not in the Qwen-Image transformer state dict"
            )
        expected = transformer_state[state_key]
        loaded_value = value.to(device=expected.device, dtype=expected.dtype)
        pre_load_diff = (expected.float() - loaded_value.float()).norm()
        expected.copy_(loaded_value)
        post_load_diff = (expected.float() - loaded_value.float()).norm()
        max_pre_load_diff = max(max_pre_load_diff, pre_load_diff.item())
        max_post_load_diff = max(max_post_load_diff, post_load_diff.item())

    print(
        f"Loaded {len(edit_state_dict)} edited transformer weights | "
        f"max_pre_load_diff={max_pre_load_diff:.6f} | "
        f"max_post_load_diff={max_post_load_diff:.6f}"
    )


def generate(pipe, prompt, seed, args):
    generator = torch.Generator(device=pipe.device).manual_seed(seed)
    return pipe(
        prompt=prompt,
        generator=generator,
        num_inference_steps=args.num_inference_steps,
        height=args.height,
        width=args.width,
    ).images[0]


def combine_images_horizontally(images):
    widths, heights = zip(*(image.size for image in images))
    combined = Image.new("RGB", (sum(widths), max(heights)))
    x_offset = 0
    for image in images:
        combined.paste(image, (x_offset, 0))
        x_offset += image.width
    return combined


def safe_filename(prompt, seed):
    name = re.sub(r"[^\w\s-]", "", prompt).strip()
    name = re.sub(r"\s+", "_", name)[:160] or "prompt"
    return f"{name}_{seed}.png"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_id",
        type=str,
        default=os.environ.get("QWEN_MODEL_PATH", MODEL_ID),
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Load the Qwen pipeline only from the local model path/cache.",
    )
    parser.add_argument("--edit_ckpt", type=str, default=None)
    parser.add_argument("--save_root", type=str, default="logs/samples/qwenimage21")
    parser.add_argument("--prompts", type=str, default=None,
                        help="Prompts separated by ';'")
    parser.add_argument("--mode", type=str, default="original",
                        help="original, edit, or original,edit")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--erase_type", type=str, default="instance",
                        help="instance, style, or celebrity")
    parser.add_argument("--target_concept", type=str, default="")
    parser.add_argument("--contents", type=str, default="")
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
    )
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    mode_list = [item.strip() for item in args.mode.split(",") if item.strip()]
    valid_modes = {"original", "edit"}
    if not mode_list or any(mode not in valid_modes for mode in mode_list):
        raise ValueError("--mode must contain original, edit, or both")
    if len(set(mode_list)) != len(mode_list):
        raise ValueError("--mode contains duplicate modes")
    if "edit" in mode_list and args.edit_ckpt is None:
        raise ValueError("--edit_ckpt is required when --mode includes edit")

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if args.erase_type not in template_dict:
        raise ValueError(
            f"--erase_type must be one of {sorted(template_dict)}, "
            f"got {args.erase_type!r}"
        )
    if args.prompts is None:
        concepts = [item.strip() for item in args.contents.split(",") if item.strip()]
        if not concepts:
            raise ValueError("--contents must contain at least one non-empty concept")
        if not args.target_concept:
            raise ValueError(
                "--target_concept is required when prompts are generated from templates"
            )
        prompt_groups = [
            [template.format(concept) for template in template_dict[args.erase_type]]
            for concept in concepts
        ]
    else:
        prompts = [prompt.strip() for prompt in args.prompts.split(";") if prompt.strip()]
        if not prompts:
            raise ValueError("--prompts must contain at least one non-empty prompt")
        prompt_groups = [prompts]

    diffusers_logging.set_verbosity_error()
    diffusers_logging.enable_progress_bar()
    pipe = load_pipeline(
        args.model_id,
        args.device,
        dtype_map[args.torch_dtype],
        local_files_only=args.local_files_only,
    )

    pipe_edit = None
    if "edit" in mode_list:
        pipe_edit = copy.deepcopy(pipe) if "original" in mode_list else pipe
        load_edit_weights(pipe_edit, args.edit_ckpt)

    output_modes = list(mode_list)
    if len(mode_list) == 2:
        output_modes.append("combine")
    original_root = os.path.join(args.save_root, "original")
    edit_root = os.path.join(args.save_root, "edit")
    combine_root = os.path.join(args.save_root, "combine")
    for mode, root in (
        ("original", original_root),
        ("edit", edit_root),
        ("combine", combine_root),
    ):
        if mode in output_modes:
            os.makedirs(root, exist_ok=True)

    for prompt_group in prompt_groups:
        for prompt_index, prompt in enumerate(prompt_group):
            for sample_index in range(args.num_samples):
                seed = args.seed + sample_index
                images = {}
                if "original" in mode_list:
                    images["original"] = generate(pipe, prompt, seed, args)
                    print(f"prompt={prompt_index} seed={seed} original generated")
                if "edit" in mode_list:
                    images["edit"] = generate(pipe_edit, prompt, seed, args)
                    print(f"prompt={prompt_index} seed={seed} edit generated")

                filename = safe_filename(prompt, seed)
                if "original" in mode_list:
                    images["original"].save(os.path.join(original_root, filename))
                if "edit" in mode_list:
                    images["edit"].save(os.path.join(edit_root, filename))
                if len(mode_list) == 2:
                    combine_images_horizontally(
                        [images[mode] for mode in mode_list]
                    ).save(os.path.join(combine_root, filename))


if __name__ == "__main__":
    main()
