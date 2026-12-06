"""Vocabulary trimming for a byte-level BPE tokenizer (tokenizer.json, Hugging Face `tokenizers` format).

Keeps a target number of embedding rows:
  1. Always keep tokens no merge produces (the byte alphabet and other base pieces) and all added/special tokens.
  2. Add model-vocab tokens in order of frequency on a calibration corpus (ties: lower original id first),
     each together with every token needed to build it through merges (ancestor closure over all
     producing merges), while the total fits.
  3. Fill any leftover rows with zero padding.

Merges are kept only when their result and both parts are kept, in original order. Any text still
tokenizes (the byte alphabet is always kept). Text from the calibration corpus tokenizes to exactly the
same token strings as before; check_roundtrip() verifies this and lossless decoding on held-out text.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


def _split_merge(m):
    return tuple(m) if isinstance(m, list) else tuple(m.split(" ", 1))


def load_tokenizer_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def token_counts(tokenizer_json_path, corpus_path, forced_texts=(), chunk_chars=1_000_000) -> Counter:
    """Token frequencies on the corpus. Tokens of forced_texts (e.g. rendered chat templates) get a huge
    count so they are always kept and template text tokenizes exactly as before."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_json_path))
    counts: Counter = Counter()
    for t in forced_texts:
        for i in tok.encode(t, add_special_tokens=False).ids:
            counts[i] = 10 ** 12
    with open(corpus_path, encoding="utf-8") as f:
        while True:
            lines = f.readlines(chunk_chars)
            if not lines:
                break
            for enc in tok.encode_batch(lines, add_special_tokens=False):
                counts.update(enc.ids)
    return counts


def added_tokens(src_dir) -> list:
    """Special tokens from tokenizer.json plus any extra ones only listed in tokenizer_config.json
    (Qwen3.5 lists 7 audio/TTS tokens there). Returned in tokenizer.json added_tokens format."""
    src = Path(src_dir)
    tj = load_tokenizer_json(src / "tokenizer.json")
    added = {a["id"]: dict(a) for a in tj["added_tokens"]}
    tc_path = src / "tokenizer_config.json"
    if tc_path.exists():
        with open(tc_path, encoding="utf-8") as f:
            atd = json.load(f).get("added_tokens_decoder", {})
        for k, v in atd.items():
            i = int(k)
            if i not in added:
                added[i] = dict(id=i, content=v["content"], single_word=v.get("single_word", False),
                                lstrip=v.get("lstrip", False), rstrip=v.get("rstrip", False),
                                normalized=v.get("normalized", False), special=v.get("special", True))
    return [added[i] for i in sorted(added)]


def select_tokens(tj: dict, counts: Counter, target_rows: int, added: list) -> dict:
    model = tj["model"]
    assert model["type"] == "BPE", model["type"]
    vocab: dict = model["vocab"]
    id2tok = {i: t for t, i in vocab.items()}
    producers = defaultdict(list)
    for m in model["merges"]:
        a, b = _split_merge(m)
        producers[a + b].append((a, b))
    added_in_vocab = [a for a in added if a["content"] in vocab]
    if added_in_vocab:
        raise ValueError(f"added tokens also in model vocab: {[a['content'] for a in added_in_vocab][:5]}")

    kept: set = {t for t in vocab if t not in producers}
    must = len(kept)
    budget = target_rows - len(added)
    if len(kept) > budget:
        raise ValueError(f"target {target_rows} rows is below the {len(kept)} base + {len(added)} added tokens")

    def closure(t):
        need, stack = [], [t]
        seen = set()
        while stack:
            x = stack.pop()
            if x in kept or x in seen:
                continue
            seen.add(x)
            need.append(x)
            for a, b in producers.get(x, ()):
                stack.extend((a, b))
        return need

    order = sorted((i for i in id2tok if id2tok[i] not in kept), key=lambda i: (-counts.get(i, 0), i))
    seen_freq = sum(1 for i in id2tok if counts.get(i, 0) > 0)
    for i in order:
        if len(kept) >= budget:
            break
        need = closure(id2tok[i])
        if len(kept) + len(need) <= budget:
            kept.update(need)
    kept_ids = sorted(vocab[t] for t in kept)
    corpus_tokens_kept = sum(1 for i in kept_ids if counts.get(i, 0) > 0)
    real = {i: c for i, c in counts.items() if c < 10 ** 12}  # exclude forced template tokens
    kept_set = set(kept_ids)
    return dict(kept_vocab_ids=kept_ids, added=added, base_tokens=must, target_rows=target_rows,
                padding_rows=target_rows - len(kept_ids) - len(added),
                corpus_distinct_tokens=seen_freq, corpus_tokens_kept=corpus_tokens_kept,
                corpus_coverage=sum(c for i, c in real.items() if i in kept_set) / max(1, sum(real.values())))


def remap_ids(obj, id_map):
    """Recursively remap ints under keys ending in '_token_id' / '_token_ids' (config.json style)."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k.endswith("_token_id") or k.endswith("_token_ids"):
                out[k] = (id_map.get(v, v) if isinstance(v, int)
                          else [id_map.get(x, x) for x in v] if isinstance(v, list) else v)
            else:
                out[k] = remap_ids(v, id_map)
        return out
    if isinstance(obj, list):
        return [remap_ids(x, id_map) for x in obj]
    return obj


def write_trimmed(src_dir, out_dir, selection: dict) -> dict:
    """Write tokenizer.json, tokenizer_config.json, vocab.json, merges.txt. Returns id maps."""
    src, out = Path(src_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tj = load_tokenizer_json(src / "tokenizer.json")
    vocab = tj["model"]["vocab"]
    id2tok = {i: t for t, i in vocab.items()}
    kept_ids = selection["kept_vocab_ids"]
    id_map = {old: new for new, old in enumerate(kept_ids)}
    new_vocab = {id2tok[old]: new for old, new in id_map.items()}
    next_id = len(kept_ids)
    new_added = []
    for a in selection["added"]:
        id_map[a["id"]] = next_id
        new_added.append(dict(a, id=next_id))
        next_id += 1
    tj["added_tokens"] = new_added
    kept_tokens = set(new_vocab)
    new_merges = []
    for m in tj["model"]["merges"]:
        a, b = _split_merge(m)
        if a in kept_tokens and b in kept_tokens and (a + b) in kept_tokens:
            new_merges.append(m)
    tj["model"]["vocab"] = new_vocab
    tj["model"]["merges"] = new_merges
    with open(out / "tokenizer.json", "w", encoding="utf-8") as f:
        json.dump(tj, f, ensure_ascii=False)

    with open(out / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(new_vocab, f, ensure_ascii=False)
    with open(out / "merges.txt", "w", encoding="utf-8") as f:
        f.write("#version: 0.2\n")
        for m in new_merges:
            a, b = _split_merge(m)
            f.write(f"{a} {b}\n")

    tc_path = src / "tokenizer_config.json"
    if tc_path.exists():
        with open(tc_path, encoding="utf-8") as f:
            tc = json.load(f)
        if "added_tokens_decoder" in tc:
            tc["added_tokens_decoder"] = {str(id_map[int(k)]): v for k, v in tc["added_tokens_decoder"].items()}
        with open(out / "tokenizer_config.json", "w", encoding="utf-8") as f:
            json.dump(tc, f, ensure_ascii=False, indent=1)

    rows = selection["target_rows"]
    old_for_new_row = [-1] * rows
    for old, new in id_map.items():
        old_for_new_row[new] = old
    return dict(id_map=id_map, old_for_new_row=old_for_new_row, n_merges=len(new_merges),
                n_merges_before=len(load_tokenizer_json(src / "tokenizer.json")["model"]["merges"]))


def check_roundtrip(orig_tok_json, new_tok_json, same_texts, other_texts) -> dict:
    """same_texts must tokenize to identical token strings; other_texts must decode losslessly."""
    from tokenizers import Tokenizer
    a, b = Tokenizer.from_file(str(orig_tok_json)), Tokenizer.from_file(str(new_tok_json))
    mismatch = [i for i, t in enumerate(same_texts)
                if a.encode(t, add_special_tokens=False).tokens != b.encode(t, add_special_tokens=False).tokens]
    lossy = [i for i, t in enumerate(other_texts) if b.decode(b.encode(t, add_special_tokens=False).ids,
                                                              skip_special_tokens=False) != t]
    len_a = sum(len(a.encode(t, add_special_tokens=False).ids) for t in other_texts)
    len_b = sum(len(b.encode(t, add_special_tokens=False).ids) for t in other_texts)
    return dict(same_texts=len(same_texts), same_texts_mismatched=len(mismatch), mismatch_examples=mismatch[:5],
                other_texts=len(other_texts), other_texts_lossy=len(lossy), lossy_examples=lossy[:5],
                other_texts_tokens_before=len_a, other_texts_tokens_after=len_b,
                token_inflation=(len_b / len_a if len_a else None))
