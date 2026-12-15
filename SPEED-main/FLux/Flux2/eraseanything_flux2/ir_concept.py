"""Synonym and irrelevant-concept cache helpers."""
import json
from pathlib import Path


def load_concept_cache(path, key_word, irrelevant_count):
    path = Path(path)
    cache = json.loads(path.read_text(encoding="utf-8"))
    synonyms = cache.get("synonyms", {}).get(key_word, [key_word])
    irrelevant = cache.get("irrelevant", {}).get(key_word, [])
    if len(irrelevant) < irrelevant_count:
        raise ValueError(
            f"cache needs {irrelevant_count} irrelevant concepts for {key_word!r}"
        )
    return synonyms, irrelevant[:irrelevant_count]


def write_concept_cache(path, synonyms, irrelevant):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = {
        "synonyms": synonyms,
        "irrelevant": irrelevant,
    }
    path.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
