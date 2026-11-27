"""Add a GEC-corrected version of each essay as a new CSV column (``correction``).

The grammar head of the multitask model reads (essay, correction) as a sentence pair,
so it can attend to the differences between what the learner wrote and a fluent
rewrite. Essays are split into sentences, corrected sentence by sentence with a
seq2seq GEC model, and re-joined.

Works with the model trained in the companion ``gec-t5`` repo (prefix "grammar: ") or
with a public model such as ``grammarly/coedit-large``
(prefix "Fix grammatical errors in this sentence: ").

Usage:
    python scripts/add_gec_corrections.py --input data/ELLIPSE_Final_github_train.csv \
        --output data/ellipse_with_corrections.csv \
        --model grammarly/coedit-large --prefix "Fix grammatical errors in this sentence: "
Then set ``data.correction_column: correction`` in the config.
"""

from __future__ import annotations

import argparse
import re

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def split_sentences(text: str) -> list[str]:
    sentences = []
    for paragraph in str(text).split("\n"):
        sentences.extend(s.strip() for s in SENTENCE_SPLIT.split(paragraph) if s.strip())
    return sentences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--text-column", default="full_text")
    parser.add_argument("--model", default="grammarly/coedit-large")
    parser.add_argument("--prefix", default="Fix grammatical errors in this sentence: ")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device).eval()

    df = pd.read_csv(args.input)
    essays = df[args.text_column].fillna("").astype(str).tolist()
    sentences, owners = [], []
    for idx, essay in enumerate(essays):
        for sentence in split_sentences(essay):
            sentences.append(sentence)
            owners.append(idx)

    corrected = []
    with torch.no_grad():
        for i in tqdm(range(0, len(sentences), args.batch_size), desc="Correcting"):
            batch = [args.prefix + s for s in sentences[i:i + args.batch_size]]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                            max_length=args.max_length).to(device)
            out = model.generate(**enc, max_length=args.max_length, num_beams=args.num_beams)
            corrected.extend(t.strip() for t in tokenizer.batch_decode(out, skip_special_tokens=True))

    per_essay = [[] for _ in essays]
    for owner, sentence in zip(owners, corrected):
        per_essay[owner].append(sentence)
    df["correction"] = [" ".join(parts) if parts else essay for parts, essay in zip(per_essay, essays)]
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} essays with a 'correction' column to {args.output}")


if __name__ == "__main__":
    main()
