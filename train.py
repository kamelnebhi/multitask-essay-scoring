"""Train the multitask RoBERTa cross-encoder on ELLIPSE analytic scores.

Training objective, per task:
  * ordinal soft-label cross-entropy: the one-hot target is replaced by a Gaussian over
    neighbouring classes (width ``sigma`` per task), so predicting 3.0 for a 3.5 essay is
    penalised less than predicting 1.0;
  * optional per-sample class-balancing weights;
  * task losses combined with learned homoscedastic uncertainty weights:
        L = sum_t exp(-2 * s_t) * L_t + s_t        (s_t = log sigma_t, learned)
  * differential learning rates: slow encoder, fast adapters / projections / heads.

Model selection uses a composite score, the harmonic mean of per-task QWK, which
penalises a model that is good on one task and poor on another.

Usage:
    python train.py --config configs/roberta_large_multitask.yaml
    python train.py --config configs/roberta_large_multitask.yaml --train-csv data/ellipse_with_corrections.csv
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix
from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

from src.data import build_splits, class_to_score, to_dataset, tokenize_dataset
from src.model import MultiTaskConfig, MultiTaskCrossEncoderRoberta


# ============================================================ data collator
class MultiTaskDataCollator:
    INPUT_FIELDS = ["input_ids_pair", "attention_mask_pair", "input_ids_single", "attention_mask_single"]

    def __init__(self, task_names: list[str]):
        self.task_names = task_names

    def __call__(self, features: list[dict]) -> dict:
        batch = {f: torch.tensor([x[f] for x in features], dtype=torch.long) for f in self.INPUT_FIELDS}
        weight_fields = [f"sample_weight_{t}" for t in self.task_names]
        if all(w in features[0] for w in weight_fields):
            batch["sample_weights"] = torch.tensor(
                [[x[w] for w in weight_fields] for x in features], dtype=torch.float32)
        batch["labels"] = torch.tensor(
            [[x[f"label_{t}"] for t in self.task_names] for x in features], dtype=torch.long)
        return batch


# ============================================================ trainer
class MultiTaskOrdinalTrainer(Trainer):
    def __init__(self, *args, sigmas: list[float], encoder_lr: float, head_lr: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.sigmas = sigmas
        self.encoder_lr = encoder_lr
        self.head_lr = head_lr

    def create_optimizer(self):
        if self.optimizer is None:
            encoder_params, head_params = [], []
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    (encoder_params if name.startswith("encoder.") else head_params).append(param)
            self.optimizer = torch.optim.AdamW([
                {"params": encoder_params, "lr": self.encoder_lr, "weight_decay": 0.01},
                {"params": head_params, "lr": self.head_lr, "weight_decay": 0.001},
            ])
        return self.optimizer

    @staticmethod
    def ordinal_loss(logits, labels, sample_weights=None, sigma: float = 0.8):
        classes = torch.arange(logits.shape[-1], device=logits.device).float()
        soft = torch.exp(-((classes.unsqueeze(0) - labels.unsqueeze(1).float()) ** 2) / (2 * sigma ** 2))
        soft = soft / soft.sum(dim=-1, keepdim=True)
        per_sample = -(soft * torch.log_softmax(logits, dim=-1)).sum(dim=-1)
        if sample_weights is not None:
            per_sample = per_sample * sample_weights
        return per_sample.mean()

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        sample_weights = inputs.pop("sample_weights", None)
        outputs = model(**inputs)
        logits = outputs.logits
        core = self.accelerator.unwrap_model(model)  # handles DataParallel / DDP wrappers
        n_labels = core.config.num_labels
        log_sigma = core.log_sigma

        loss = 0.0
        task_losses = []
        for i in range(labels.shape[1]):
            sw = sample_weights[:, i] if sample_weights is not None else None
            task_loss = self.ordinal_loss(logits[:, i * n_labels:(i + 1) * n_labels], labels[:, i], sw, self.sigmas[i])
            loss = loss + torch.exp(-2 * log_sigma[i]) * task_loss + log_sigma[i]
            task_losses.append(task_loss.item())

        if model.training and self.state.global_step % max(1, self.args.logging_steps) == 0:
            weights = torch.exp(-2 * log_sigma).detach().cpu().numpy()
            names = core.config.task_names
            print(f"[step {self.state.global_step}] "
                  + " | ".join(f"{n}: loss={l:.4f} w={w:.3f}" for n, l, w in zip(names, task_losses, weights)))
        return (loss, outputs) if return_outputs else loss


# ============================================================ metrics
def harmonic_mean(values: list[float]) -> float:
    if values and all(v > 0 for v in values):
        return float(len(values) / sum(1.0 / v for v in values))
    return float(np.mean(values)) if values else float("nan")


def task_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "adjacent_acc": float((np.abs(y_pred - y_true) <= 1).mean()),
        "mae_classes": float(np.abs(y_pred - y_true).mean()),
    }
    # A head that collapses to a single class gets QWK = 0 (not NaN), so it cannot be
    # silently dropped from the composite score used for model selection.
    out["qwk"] = float(cohen_kappa_score(y_true, y_pred, weights="quadratic")) if len(set(y_true)) > 1 else float("nan")
    out["pearson"] = float(pearsonr(y_true, y_pred)[0]) if len(set(y_true)) > 1 and len(set(y_pred)) > 1 else float("nan")
    return out


def make_compute_metrics(task_names: list[str], num_labels: int, min_score: float, step: float):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        metrics, qwks, rmses = {}, [], []
        for i, task in enumerate(task_names):
            task_logits = logits[:, i * num_labels:(i + 1) * num_labels]
            preds = np.argmax(task_logits, axis=-1)
            m = task_metrics(labels[:, i], preds)
            # RMSE in score points using the expected score under the predicted distribution.
            probs = np.exp(task_logits - task_logits.max(-1, keepdims=True))
            probs /= probs.sum(-1, keepdims=True)
            expected = probs @ class_to_score(np.arange(num_labels), min_score, step)
            m["rmse"] = float(np.sqrt(np.mean((expected - class_to_score(labels[:, i], min_score, step)) ** 2)))
            metrics.update({f"{task}_{k}": v for k, v in m.items()})
            if not np.isnan(m["qwk"]):
                qwks.append(m["qwk"])
            rmses.append(m["rmse"])
        metrics["composite_qwk"] = harmonic_mean(qwks)
        metrics["mcrmse"] = float(np.mean(rmses))  # mean column-wise RMSE
        return metrics

    return compute_metrics


# ============================================================ evaluation report
def detailed_evaluation(trainer, dataset, task_names, num_labels, min_score, step, out_dir, split_name) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    prediction = trainer.predict(dataset)
    logits, labels = prediction.predictions, prediction.label_ids
    score_names = [f"{s:.1f}" for s in class_to_score(np.arange(num_labels), min_score, step)]

    summary = {"split": split_name}
    rows = {"essay_id": dataset["essay_id"]}
    for i, task in enumerate(task_names):
        task_logits = logits[:, i * num_labels:(i + 1) * num_labels]
        preds, refs = np.argmax(task_logits, axis=-1), labels[:, i]
        probs = torch.softmax(torch.tensor(task_logits), dim=-1).numpy()
        m = task_metrics(refs, preds)
        print(f"\n--- {split_name} | {task.upper()} ---")
        print(classification_report(refs, preds, labels=list(range(num_labels)), target_names=score_names,
                                    zero_division=0))
        print("  " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))
        summary.update({f"{task}_{k}": round(v, 4) for k, v in m.items()})

        cm = confusion_matrix(refs, preds, labels=list(range(num_labels)))
        pd.DataFrame(cm, index=score_names, columns=score_names).to_csv(
            os.path.join(out_dir, f"confusion_matrix_{split_name}_{task}.csv"))
        rows[f"true_{task}"] = class_to_score(refs, min_score, step)
        rows[f"pred_{task}"] = class_to_score(preds, min_score, step)
        rows[f"confidence_{task}"] = probs.max(axis=-1).round(4)

    summary["composite_qwk"] = round(harmonic_mean([summary[f"{t}_qwk"] for t in task_names
                                                    if not np.isnan(summary[f"{t}_qwk"])]), 4)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"predictions_{split_name}.csv"), index=False)
    return summary


# ============================================================ main
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--train-csv", default=os.environ.get("ELLIPSE_CSV"),
                        help="ELLIPSE training CSV (overrides data.train_csv). Env: ELLIPSE_CSV.")
    parser.add_argument("--test-csv", default=os.environ.get("ELLIPSE_TEST_CSV"),
                        help="Optional official ELLIPSE test CSV. Env: ELLIPSE_TEST_CSV.")
    parser.add_argument("--rebuild-splits", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = dict(cfg["data"])
    if args.train_csv:
        data_cfg["train_csv"] = args.train_csv
    if args.test_csv:
        data_cfg["test_csv"] = args.test_csv
    if not data_cfg.get("train_csv"):
        raise SystemExit("Set data.train_csv in the config, pass --train-csv, or export ELLIPSE_CSV.")

    set_seed(cfg["seed"])
    model_cfg = MultiTaskConfig.from_dict(cfg["model"])
    task_names = model_cfg.task_names
    num_labels = model_cfg.num_labels
    min_score, step = data_cfg["min_score"], data_cfg["score_step"]

    splits = build_splits(data_cfg, task_names, seed=cfg["seed"], force_rebuild=args.rebuild_splits)
    tokenizer = AutoTokenizer.from_pretrained(model_cfg.model_name)
    datasets = {
        name: tokenize_dataset(to_dataset(df, task_names, num_labels), tokenizer,
                               model_cfg.max_length_pair, model_cfg.max_length_single)
        for name, df in splits.items()
    }

    model = MultiTaskCrossEncoderRoberta(model_cfg)
    tcfg = cfg["training"]
    output_dir = cfg["output_dir"]
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="steps",
        eval_steps=tcfg["eval_steps"],
        save_strategy="steps",
        save_steps=tcfg["eval_steps"],
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="composite_qwk",
        greater_is_better=True,
        warmup_ratio=tcfg["warmup_ratio"],
        lr_scheduler_type="cosine",
        per_device_train_batch_size=tcfg["batch_size"],
        per_device_eval_batch_size=tcfg["eval_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        num_train_epochs=tcfg["num_epochs"],
        logging_steps=tcfg["logging_steps"],
        fp16=torch.cuda.is_available(),
        remove_unused_columns=False,  # the collator selects the fields it needs
        report_to="wandb" if os.environ.get("WANDB_PROJECT") else "none",
        seed=cfg["seed"],
    )
    trainer = MultiTaskOrdinalTrainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        data_collator=MultiTaskDataCollator(task_names),
        compute_metrics=make_compute_metrics(task_names, num_labels, min_score, step),
        sigmas=tcfg["ordinal_sigmas"],
        encoder_lr=tcfg["encoder_lr"],
        head_lr=tcfg["head_lr"],
    )
    trainer.train()
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")

    best_dir = os.path.join(output_dir, "best")
    trainer.model.save_checkpoint(best_dir, tokenizer)
    print(f"Saved best model to {best_dir}")

    results_dir = cfg["results_dir"]
    summaries = [
        detailed_evaluation(trainer, datasets[split], task_names, num_labels, min_score, step, results_dir, split)
        for split in ("validation", "test")
    ]
    summary = pd.DataFrame(summaries).set_index("split")
    summary.to_csv(os.path.join(results_dir, "summary.csv"))
    print("\n" + summary.T.to_string())


if __name__ == "__main__":
    main()
