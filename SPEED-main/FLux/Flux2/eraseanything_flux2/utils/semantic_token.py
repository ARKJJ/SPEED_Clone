"""Map target concept character spans to Qwen chat-template token indices."""
import re


def find_target_spans(prompt: str, concept: str) -> list[tuple[int, int]]:
    if not concept.strip():
        raise ValueError("concept must be nonempty")
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])"
        + re.escape(concept)
        + r"(?![A-Za-z0-9_])",
        flags=re.IGNORECASE,
    )
    return [(match.start(), match.end()) for match in pattern.finditer(prompt)]


def render_qwen_chat(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def map_target_spans_to_token_indices(
    tokenizer,
    prompt: str,
    spans: list[tuple[int, int]],
    max_sequence_length: int,
) -> list[int]:
    if not spans:
        raise ValueError("target span is empty or the concept is absent")

    wrapped = render_qwen_chat(tokenizer, prompt)
    marker = "__eraseanything_prompt_marker__"
    marker_wrapped = render_qwen_chat(tokenizer, marker)
    content_start = marker_wrapped.index(marker)
    if wrapped[content_start : content_start + len(prompt)] != prompt:
        raise ValueError("cannot map prompt content into the Qwen chat template")

    encoded = tokenizer(
        wrapped,
        padding="max_length",
        truncation=True,
        max_length=max_sequence_length,
        return_offsets_mapping=True,
    )
    offsets = encoded["offset_mapping"]
    indices = []
    for span_start, span_end in spans:
        absolute_start = content_start + span_start
        absolute_end = content_start + span_end
        matched = [
            index
            for index, (token_start, token_end) in enumerate(offsets)
            if token_start < absolute_end and token_end > absolute_start
        ]
        if not matched:
            raise ValueError("target span was truncated or produced no tokens")
        if offsets[matched[-1]][1] < absolute_end:
            raise ValueError("target span is truncated by max_sequence_length")
        indices.extend(matched)
    return sorted(set(indices))
