import csv

import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM


@torch.inference_mode()
def compute_and_save_Cg_flux2(
    text_encoder,
    tokenizer,
    dataset_path="data/mscoco.csv",
    save_path="Cg_flux2.pt",
    batch_size=1,
    device="cuda",
    max_sequence_length=512,
    hidden_states_layers=(9, 18, 27),
    shrinkage_alpha=0.0,
):
    with open(dataset_path, newline="", encoding="utf-8-sig") as stream:
        prompts = [
            row["text"].strip()
            for row in csv.DictReader(stream)
            if (row.get("text") or "").strip()
        ]

    C = None
    count = 0
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        inputs = []
        for prompt in batch:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs.append(
                tokenizer(
                    text,
                    padding="max_length",
                    truncation=True,
                    max_length=max_sequence_length,
                    return_tensors="pt",
                )
            )

        input_ids = torch.cat([item["input_ids"] for item in inputs]).to(device)
        attention_mask = torch.cat(
            [item["attention_mask"] for item in inputs]
        ).to(device)
        output = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )

        hidden_states = torch.stack(
            [output.hidden_states[index] for index in hidden_states_layers],
            dim=1,
        )
        batch_size_, num_layers, seq_len, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.permute(0, 2, 1, 3).reshape(
            batch_size_, seq_len, num_layers * hidden_dim
        )
        tokens = hidden_states.reshape(-1, hidden_states.shape[-1])[
            attention_mask.reshape(-1).bool()
        ]

        if C is None:
            C = torch.zeros(
                hidden_states.shape[-1],
                hidden_states.shape[-1],
                device=device,
                dtype=torch.float32,
            )
        tokens = tokens.float()
        C += tokens.T @ tokens
        count += tokens.shape[0]

    if count == 0:
        raise ValueError("No valid Qwen token was found in the Cg prompt set")

    C /= count
    if shrinkage_alpha > 0:
        sigma = torch.mean(torch.diag(C))
        C = (1 - shrinkage_alpha) * C + shrinkage_alpha * sigma * torch.eye(
            C.shape[0], device=C.device
        )
    torch.save({"C": C.cpu(), "count": count}, save_path)
    return C, count


if __name__ == "__main__":
    model_id = "model/FLUX.2-klein-4B"
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        subfolder="tokenizer",
        local_files_only=True,
    )
    text_encoder = Qwen3ForCausalLM.from_pretrained(
        model_id,
        subfolder="text_encoder",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to("cuda")
    text_encoder.eval()
    compute_and_save_Cg_flux2(text_encoder, tokenizer)
