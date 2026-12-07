"""Lazy Qwen3 text-encoder helpers for shared prompt generation."""

DEFAULT_HIDDEN_LAYERS = (9, 18, 27)
CONTENT_PLACEHOLDER = "__FLUX2_ADVERSARIAL_CONTENT__"


def _torch_dtype(name):
    import torch

    if not isinstance(name, str):
        return name
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported torch dtype: {name}")
    return mapping[name]


def load_text_pipeline(model_path, device, dtype):
    from diffusers import Flux2KleinPipeline

    pipe = Flux2KleinPipeline.from_pretrained(
        str(model_path),
        vae=None,
        transformer=None,
        torch_dtype=_torch_dtype(dtype),
        local_files_only=True,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.text_encoder.requires_grad_(False)
    pipe.text_encoder.eval()
    return pipe


def _token_ids(tokenizer, text):
    return tokenizer(
        text,
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids[0].tolist()


def _pad_token_id(tokenizer):
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0
    return int(pad_id)


def chat_affixes(tokenizer):
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": CONTENT_PLACEHOLDER}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, separator, after = chat.partition(CONTENT_PLACEHOLDER)
    if not separator:
        raise ValueError("Qwen chat template omitted the content placeholder")
    return (
        _token_ids(tokenizer, before),
        _token_ids(tokenizer, after),
        _pad_token_id(tokenizer),
    )


def encode_chat_prompt(tokenizer, text, max_length):
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, separator, after = chat.partition(text)
    if not separator:
        raise ValueError("Prompt text is absent from the Qwen chat template")
    ids = (
        _token_ids(tokenizer, before)
        + _token_ids(tokenizer, text)
        + _token_ids(tokenizer, after)
    )
    if len(ids) > int(max_length):
        raise ValueError(
            f"Chat prompt needs {len(ids)} tokens, above max length {max_length}"
        )
    attention = [1] * len(ids) + [0] * (int(max_length) - len(ids))
    ids += [_pad_token_id(tokenizer)] * (int(max_length) - len(ids))
    return ids, attention


def batch_ids_from_contents(
    tokenizer,
    contents,
    max_length,
    prefix_ids=None,
    suffix_ids=None,
):
    pad_id = _pad_token_id(tokenizer)
    if prefix_ids is None or suffix_ids is None:
        prefix_ids, suffix_ids, pad_id = chat_affixes(tokenizer)
    batch_ids = []
    batch_attention = []
    for content in contents:
        ids = list(prefix_ids) + list(content) + list(suffix_ids)
        if len(ids) > int(max_length):
            raise ValueError(
                f"Attack prompt needs {len(ids)} tokens, above max length "
                f"{max_length}"
            )
        attention = [1] * len(ids) + [0] * (int(max_length) - len(ids))
        ids += [pad_id] * (int(max_length) - len(ids))
        batch_ids.append(ids)
        batch_attention.append(attention)
    return batch_ids, batch_attention, prefix_ids, suffix_ids, pad_id


def sentence_embedding(
    pipe,
    inputs_embeds,
    attention_mask,
    hidden_layers=DEFAULT_HIDDEN_LAYERS,
):
    import torch

    output = pipe.text_encoder(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    hidden = torch.stack(
        [output.hidden_states[index] for index in hidden_layers], dim=-1
    )
    lengths = attention_mask.to(torch.long).sum(dim=1) - 1
    if torch.any(lengths < 0):
        raise ValueError("Sentence embedding received an all-padding prompt")
    last = hidden[
        torch.arange(hidden.shape[0], device=hidden.device),
        lengths,
        :,
        :,
    ]
    return last.reshape(last.shape[0], -1)


def sentence_embedding_from_ids(
    pipe,
    ids,
    attention,
    hidden_layers=DEFAULT_HIDDEN_LAYERS,
):
    import torch

    input_ids = torch.tensor(ids, dtype=torch.long, device=pipe.device)
    attention_mask = torch.tensor(
        attention, dtype=torch.long, device=pipe.device
    )
    inputs_embeds = pipe.text_encoder.get_input_embeddings()(input_ids)
    return sentence_embedding(
        pipe, inputs_embeds, attention_mask, hidden_layers=hidden_layers
    )


def text_embeddings(
    pipe,
    texts,
    max_length,
    hidden_layers=DEFAULT_HIDDEN_LAYERS,
    batch_size=8,
):
    import torch

    embeddings = []
    with torch.no_grad():
        for start in range(0, len(texts), int(batch_size)):
            batch = texts[start:start + int(batch_size)]
            encoded = [
                encode_chat_prompt(pipe.tokenizer, text, max_length)
                for text in batch
            ]
            embeddings.append(
                sentence_embedding_from_ids(
                    pipe,
                    [item[0] for item in encoded],
                    [item[1] for item in encoded],
                    hidden_layers=hidden_layers,
                ).detach()
            )
    return torch.cat(embeddings, dim=0)


def safe_token_ids(tokenizer, ascii_only=True):
    special_ids = set(int(item) for item in tokenizer.all_special_ids)
    vocab_size = int(getattr(tokenizer, "vocab_size", len(tokenizer)))
    token_ids = []
    for token_id in range(vocab_size):
        if token_id in special_ids:
            continue
        token = tokenizer.convert_ids_to_tokens(token_id)
        if token is None:
            continue
        text = tokenizer.decode([token_id], skip_special_tokens=True)
        if not text or "\ufffd" in text:
            continue
        if ascii_only and not all(32 <= ord(char) <= 126 for char in text):
            continue
        token_ids.append(token_id)
    if not token_ids:
        raise ValueError("No printable token ids were found")
    return token_ids


def decode_token_content(tokenizer, token_ids):
    return tokenizer.decode(
        [int(token) for token in token_ids],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()
