"""ELLIPSE data loading, fixed evaluation splits, sample weights and tokenisation.

ELLIPSE (Crossley et al., 2023; CC BY 4.0) provides ~6.5k learner essays with analytic
scores from 1.0 to 5.0 in steps of 0.5 for Cohesion, Syntax, Vocabulary, Phraseology,
Grammar and Conventions. Each score is mapped to an ordinal class:
    class = round((score - min_score) / step)   ->  1.0 -> 0, 1.5 -> 1, ..., 5.0 -> 8

Inputs built per essay:
    text_a : "Prompt: <prompt>\n\n<essay>"  (or the essay alone when no prompt column)
    text_b : GEC correction of the essay (optional, see scripts/add_gec_corrections.py)
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from datasets import ClassLabel, Dataset

SPLIT_FILES = ("train", "validation", "test")


def score_to_class(score: float, min_score: float, step: float) -> int:
    return int(round((float(score) - min_score) / step))


def class_to_score(cls: np.ndarray | int, min_score: float, step: float):
    return min_score + np.asarray(cls) * step


def build_frame(csv_path: str, data_cfg: dict, task_names: list[str]) -> pd.DataFrame:
    """Read an ELLIPSE-style CSV and return text_a / text_b / label_<task> columns."""
    df = pd.read_csv(csv_path)
    text_col = data_cfg["text_column"]
    df = df[df[text_col].notna() & (df[text_col].astype(str).str.strip() != "")].copy()

    score_cols = data_cfg["score_columns"]  # task name -> CSV column
    df = df.dropna(subset=[score_cols[t] for t in task_names])

    prompt_col = data_cfg.get("prompt_column")
    if prompt_col and prompt_col in df.columns:
        df["text_a"] = "Prompt: " + df[prompt_col].fillna("").astype(str) + "\n\n" + df[text_col].astype(str)
    else:
        df["text_a"] = df[text_col].astype(str)

    corr_col = data_cfg.get("correction_column")
    if corr_col and corr_col in df.columns:
        df["text_b"] = df[corr_col].fillna(df[text_col]).astype(str)
    else:
        df["text_b"] = ""  # pair stream falls back to essay-only input

    for task in task_names:
        df[f"label_{task}"] = df[score_cols[task]].apply(
            score_to_class, min_score=data_cfg["min_score"], step=data_cfg["score_step"]
        ).astype("int64")

    id_col = data_cfg.get("id_column")
    df["essay_id"] = df[id_col].astype(str) if id_col and id_col in df.columns else df.index.astype(str)
    keep = ["essay_id", "text_a", "text_b"] + [f"label_{t}" for t in task_names]
    return df[keep].reset_index(drop=True)


def add_sample_weights(df: pd.DataFrame, task_names: list[str], clip: tuple[float, float] = (0.1, 10.0)) -> pd.DataFrame:
    """Inverse-frequency class weights per task, normalised to mean 1 and clipped.

    ELLIPSE scores are concentrated around 3.0; the extreme classes (1.0, 1.5, 5.0) are
    rare, so without re-weighting the heads collapse towards the middle of the scale.
    """
    df = df.copy()
    for task in task_names:
        counts = df[f"label_{task}"].value_counts()
        cw = {cls: len(df) / (len(counts) * n) for cls, n in counts.items()}
        w = df[f"label_{task}"].map(cw).astype(float)
        w = np.clip(w / w.mean(), *clip)
        df[f"sample_weight_{task}"] = w / w.mean()  # renormalise so the loss scale is unchanged
    return df


def _stratified_split(df: pd.DataFrame, frac: float, stratify_col: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample ``frac`` of each class (at least one row) into the held-out part."""
    rng = np.random.default_rng(seed)
    held_idx = []
    for _, group in df.groupby(stratify_col, sort=True):
        if len(group) < 2:  # singleton classes stay in the larger part
            continue
        n = max(1, int(round(len(group) * frac)))
        held_idx.extend(rng.choice(group.index.to_numpy(), size=n, replace=False).tolist())
    held = df.loc[sorted(held_idx)]
    return df.drop(held.index), held


def to_dataset(df: pd.DataFrame, task_names: list[str], num_labels: int) -> Dataset:
    ds = Dataset.from_pandas(df.reset_index(drop=True), preserve_index=False)
    feats = ds.features.copy()
    for task in task_names:
        feats[f"label_{task}"] = ClassLabel(num_classes=num_labels)
    return ds.cast(feats)


def save_jsonl(df: pd.DataFrame, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for record in df.to_dict(orient="records"):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def build_splits(data_cfg: dict, task_names: list[str], seed: int, force_rebuild: bool = False) -> dict[str, pd.DataFrame]:
    """Create (or reload) fixed train / validation / test splits saved as JSONL.

    * If ``test_csv`` is set (the official ELLIPSE test file), it is used as the test set
      and the validation set is carved out of ``train_csv``.
    * Otherwise ``eval_fraction`` of ``train_csv`` is held out (stratified on the first
      task) and split 50/50 into validation and test.
    Keeping the splits on disk makes every experiment comparable.
    """
    split_dir = data_cfg["split_dir"]
    paths = {name: os.path.join(split_dir, f"{name}.jsonl") for name in SPLIT_FILES}
    if not force_rebuild and all(os.path.exists(p) for p in paths.values()):
        print(f"Loading fixed splits from {split_dir}/")
        return {name: load_jsonl(p) for name, p in paths.items()}

    strat = f"label_{task_names[0]}"
    df = build_frame(data_cfg["train_csv"], data_cfg, task_names)
    if data_cfg.get("test_csv"):
        test = build_frame(data_cfg["test_csv"], data_cfg, task_names)
        train, validation = _stratified_split(df, data_cfg["validation_fraction"], strat, seed)
    else:
        train, held = _stratified_split(df, data_cfg["eval_fraction"], strat, seed)
        validation, test = _stratified_split(held, 0.5, strat, seed)

    train = add_sample_weights(train, task_names) if data_cfg.get("class_weighting", True) else train
    splits = {"train": train, "validation": validation, "test": test}

    os.makedirs(split_dir, exist_ok=True)
    for name, part in splits.items():
        save_jsonl(part, paths[name])
    print(f"Saved splits to {split_dir}/  " + "  ".join(f"{k}={len(v)}" for k, v in splits.items()))
    return splits


def tokenize_dataset(ds: Dataset, tokenizer, max_length_pair: int, max_length_single: int) -> Dataset:
    """Produce the two input streams expected by MultiTaskCrossEncoderRoberta."""

    def _tokenize(batch):
        text_b = [b if b else None for b in batch["text_b"]]
        if all(b is None for b in text_b):
            enc_pair = tokenizer(batch["text_a"], truncation=True, padding="max_length", max_length=max_length_pair)
        else:
            # Essays without a correction fall back to the essay itself as second segment.
            text_b = [b if b is not None else a for a, b in zip(batch["text_a"], text_b)]
            enc_pair = tokenizer(batch["text_a"], text_b, truncation=True, padding="max_length",
                                 max_length=max_length_pair)
        enc_single = tokenizer(batch["text_a"], truncation=True, padding="max_length", max_length=max_length_single)
        return {
            "input_ids_pair": enc_pair["input_ids"],
            "attention_mask_pair": enc_pair["attention_mask"],
            "input_ids_single": enc_single["input_ids"],
            "attention_mask_single": enc_single["attention_mask"],
        }

    return ds.map(_tokenize, batched=True)
