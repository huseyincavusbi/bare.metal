#!/usr/bin/env python3
"""Build a deterministic long-context Dolly subset with the model tokenizer."""

import argparse
import json
import os
import random
import sys

from tokenizers import Tokenizer


def chatml_text(messages):
    parts = []
    for m in messages[:-1]:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    parts.append(messages[-1]["content"])
    parts.append("<|im_end|>\n")
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="/Users/huseyin/Documents/llmsl/sft-data/dolly_15000.jsonl")
    ap.add_argument("--tokenizer", default="models/smollm2-135m/tokenizer.json")
    ap.add_argument("--out", default="/Users/huseyin/Documents/llmsl/sft-data/dolly_long_512_1024.jsonl")
    ap.add_argument("--min-tokens", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-examples", type=int, default=0)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    rows = []
    lengths = []
    skipped = 0
    for line in open(args.source, encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        messages = row.get("messages") or []
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            skipped += 1
            continue
        text = chatml_text(messages)
        n = len(tok.encode(text, add_special_tokens=False).ids)
        if n < args.min_tokens or n > args.max_tokens:
            skipped += 1
            continue
        rows.append(row)
        lengths.append(n)

    random.Random(args.seed).shuffle(rows)
    if args.max_examples > 0:
        rows = rows[: args.max_examples]
        lengths = lengths[: len(rows)]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if lengths:
        lengths.sort()
        print(f"wrote {len(rows)} examples to {args.out}")
        print(f"tokens p50={lengths[len(lengths)//2]} "
              f"p90={lengths[int(len(lengths)*0.9)]} "
              f"p99={lengths[int(len(lengths)*0.99)]} max={lengths[-1]}")
    else:
        print("no examples matched", file=sys.stderr)
        return 1
    print(f"skipped={skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
