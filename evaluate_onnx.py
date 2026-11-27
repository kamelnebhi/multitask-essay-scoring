"""Evaluate exported ONNX models (FP32 and optionally INT8) on the fixed validation/test splits.

Usage:
    python evaluate_onnx.py --onnx-dir onnx_model --split-dir data/splits
    python evaluate_onnx.py --onnx-dir onnx_model --split-dir data/splits --int8
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer

from export_onnx import session
from src.data import class_to_score, load_jsonl
from src.model import CONFIG_NAME, MultiTaskConfig
from train import harmonic_mean, task_metrics


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def run_inference(sess, tokenizer, df: pd.DataFrame, cfg: MultiTaskConfig, batch_size: int) -> np.ndarray:
    used = {i.name for i in sess.get_inputs()}
    outputs = []
    for start in tqdm(range(0, len(df), batch_size), desc="ONNX inference"):
        batch = df.iloc[start:start + batch_size]
        text_a = batch["text_a"].tolist()
        text_b = batch["text_b"].fillna("").tolist()
        # Mirror the training tokenisation: essay-only pair stream when there are no corrections.
        if any(text_b):
            text_b = [b or a for a, b in zip(text_a, text_b)]
            pair = tokenizer(text_a, text_b, truncation=True, padding="max_length",
                             max_length=cfg.max_length_pair, return_tensors="np")
        else:
            pair = tokenizer(text_a, truncation=True, padding="max_length",
                             max_length=cfg.max_length_pair, return_tensors="np")
        single = tokenizer(text_a, truncation=True, padding="max_length",
                           max_length=cfg.max_length_single, return_tensors="np")
        feeds = {
            "input_ids_pair": pair["input_ids"], "attention_mask_pair": pair["attention_mask"],
            "input_ids_single": single["input_ids"], "attention_mask_single": single["attention_mask"],
        }
        feeds = {k: v.astype(np.int64) for k, v in feeds.items() if k in used}
        outputs.append(sess.run(["logits"], feeds)[0])
    return np.concatenate(outputs, axis=0)


def evaluate(label: str, sess, tokenizer, df: pd.DataFrame, cfg: MultiTaskConfig, min_score: float,
             step: float, batch_size: int, output_dir: str, split: str) -> dict:
    start = time.perf_counter()
    logits = run_inference(sess, tokenizer, df, cfg, batch_size)
    elapsed = time.perf_counter() - start

    summary = {"model": label, "split": split, "n": len(df), "ms_per_essay": round(1000 * elapsed / len(df), 1)}
    preds_out = {"essay_id": df["essay_id"].astype(str)}
    qwks = []
    for i, task in enumerate(cfg.task_names):
        probs = softmax(logits[:, i * cfg.num_labels:(i + 1) * cfg.num_labels])
        preds = probs.argmax(axis=-1)
        trues = df[f"label_{task}"].to_numpy().astype(int)
        m = task_metrics(trues, preds)
        summary.update({f"{task}_{k}": round(v, 4) for k, v in m.items()})
        if not np.isnan(m["qwk"]):
            qwks.append(m["qwk"])
        preds_out[f"true_{task}"] = class_to_score(trues, min_score, step)
        preds_out[f"pred_{task}"] = class_to_score(preds, min_score, step)
    summary["composite_qwk"] = round(harmonic_mean(qwks), 4)
    tag = f"{label.replace(' ', '_')}_{split}"
    pd.DataFrame(preds_out).to_csv(os.path.join(output_dir, f"predictions_{tag}.csv"), index=False)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx-dir", default="onnx_model", help="Directory written by export_onnx.py.")
    parser.add_argument("--split-dir", default="data/splits")
    parser.add_argument("--int8", action="store_true", help="Also evaluate multitask_roberta_int8.onnx.")
    parser.add_argument("--min-score", type=float, default=1.0)
    parser.add_argument("--score-step", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-dir", default="results/onnx_eval")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    with open(os.path.join(args.onnx_dir, CONFIG_NAME), encoding="utf-8") as f:
        cfg = MultiTaskConfig.from_dict(json.load(f))
    tokenizer = AutoTokenizer.from_pretrained(args.onnx_dir)

    models = [("ONNX FP32", os.path.join(args.onnx_dir, "multitask_roberta.onnx"))]
    if args.int8:
        models.append(("ONNX INT8", os.path.join(args.onnx_dir, "multitask_roberta_int8.onnx")))

    summaries = []
    for label, path in models:
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        sess = session(path)
        for split in ("validation", "test"):
            df = load_jsonl(os.path.join(args.split_dir, f"{split}.jsonl"))
            summaries.append(evaluate(label, sess, tokenizer, df, cfg, args.min_score, args.score_step,
                                      args.batch_size, args.output_dir, split))

    table = pd.DataFrame(summaries)
    table.to_csv(os.path.join(args.output_dir, "onnx_eval_summary.csv"), index=False)
    cols = ["model", "split", "ms_per_essay", "composite_qwk"] + [f"{t}_qwk" for t in cfg.task_names]
    print("\n" + table[cols].to_string(index=False))


if __name__ == "__main__":
    main()
