"""FLUX.2/Qwen3 prompt-condition helpers."""
import torch


@torch.no_grad()
def encode_flux2_prompt(pipe, prompt: str, max_sequence_length: int):
    return pipe.encode_prompt(
        prompt=prompt,
        device=getattr(pipe, "_execution_device", None),
        max_sequence_length=max_sequence_length,
    )


@torch.no_grad()
def build_condition_bundle(
    pipe,
    target_prompt: str,
    negative_prompt: str,
    synonym_prompt: str,
    irrelevant_prompts: list[str],
    max_sequence_length: int,
):
    bundle = {
        "target": encode_flux2_prompt(pipe, target_prompt, max_sequence_length),
        "negative": encode_flux2_prompt(
            pipe,
            negative_prompt,
            max_sequence_length,
        ),
        "synonym": encode_flux2_prompt(pipe, synonym_prompt, max_sequence_length),
    }
    for index, prompt in enumerate(irrelevant_prompts):
        bundle[f"irrelevant_{index}"] = encode_flux2_prompt(
            pipe, prompt, max_sequence_length
        )
    return bundle
