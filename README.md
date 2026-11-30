# multitask-essay-scoring

A **multitask RoBERTa cross-encoder** that scores learner essays on several analytic dimensions at once. By default these are *grammar*, *cohesion* and *vocabulary* from the public [ELLIPSE corpus](https://github.com/scrosseye/ELLIPSE-Corpus). The repo also covers ONNX export, INT8 quantisation and ONNX Runtime evaluation for CPU serving.

## Problem

Automated writing evaluation needs more than a single holistic score. Teachers and learners want separate feedback on grammar, organisation and vocabulary. Training one model per dimension triples serving cost and ignores how strongly the dimensions correlate. The scores are also **ordinal** (1.0–5.0 in steps of 0.5) and **imbalanced**, since most essays sit around 3.0.

## Approach

```
              ┌──────── pair stream ────────┐      ┌──── single stream ────┐
              [essay] </s></s> [correction]         [prompt + essay]
                         │                                 │
                         └──────────── RoBERTa-large (shared weights) ─────┘
                                                   │
                              concat(CLS, attention pooling) → shared trunk
                         ┌─────────────────────────┼─────────────────────────┐
                 adapter_grammar           adapter_cohesion          adapter_vocabulary   (residual bottlenecks)
                 proj → head (9)           proj → head (9)           proj → head (9)
```

- **Two input streams through one encoder.** The grammar head sees the essay paired with a **GEC correction** (cross-encoder), so it can attend to the edits. Cohesion and vocabulary see the essay alone. Corrections come from `scripts/add_gec_corrections.py`, using the companion `gec-t5` model or `grammarly/coedit-large`. Without corrections, the pair stream falls back to the essay alone.
- **Pooling**: CLS concatenated with a learned attention pooling over tokens.
- **Task specialisation**: a shared trunk, then per-task residual bottleneck adapters and projection layers of different sizes.
- **Ordinal loss**: cross-entropy against **Gaussian soft labels** centred on the true class, so neighbouring scores are penalised less than distant ones. Each task has its own width.
- **Imbalance**: inverse-frequency sample weights per task, normalised and clipped.
- **Multitask balancing**: learned **homoscedastic uncertainty weighting** (Kendall et al., 2018): `L = Σ exp(-2 s_t) L_t + s_t`.
- **Optimisation**: differential learning rates (encoder 1e-5, heads 3e-4), cosine schedule, warm-up, and gradient accumulation to an effective batch size of 64.
- **Model selection**: the **harmonic mean of per-task QWK**, which favours balanced models over ones that excel on one task.
- **Metrics**: QWK, Pearson, exact and adjacent (±0.5) accuracy, and MCRMSE in score points (the metric of the Kaggle *Feedback Prize – English Language Learning* competition, which used ELLIPSE).
- **Deployment**: ONNX export with dynamic batch and sequence axes, a PyTorch-vs-ONNX logit check, optional INT8 dynamic quantisation (Gemm→MatMul rewrite first), and batched ONNX Runtime evaluation with latency measurement.

Tasks are defined in the YAML config (`model.tasks`). Adding Syntax, Phraseology or Conventions only takes a new entry in the config.

```
.
├── src/model.py               # AttentionPooling, TaskAdapter, MultiTaskCrossEncoderRoberta
├── src/data.py                # ELLIPSE loading, fixed splits, class weights, tokenisation
├── train.py                   # ordinal multitask trainer + detailed evaluation
├── export_onnx.py             # ONNX export, consistency check, INT8 quantisation
├── evaluate_onnx.py           # ONNX Runtime evaluation (FP32 / INT8)
├── scripts/add_gec_corrections.py
└── configs/roberta_large_multitask.yaml
```

## Data

[ELLIPSE](https://github.com/scrosseye/ELLIPSE-Corpus) (Crossley et al., 2023), licensed **CC BY 4.0**, has about 6.5k essays by English language learners in grades 8–12. Each essay has holistic and six analytic scores. Download `ELLIPSE_Final_github_train.csv` (3.9k essays) into `data/`. The test file is a password-protected zip; the password is given in the corpus README. Pass it with `--test-csv`. Without a test file, 15 % of the training CSV is held out as a stratified validation/test split. Splits are saved to `data/splits/` and reused across runs.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ELLIPSE_CSV=data/ELLIPSE_Final_github_train.csv

# (optional) add GEC corrections for the grammar head
python scripts/add_gec_corrections.py --input $ELLIPSE_CSV --output data/ellipse_with_corrections.csv
#   then set data.correction_column: correction and use --train-csv data/ellipse_with_corrections.csv

# train (targets a single >=24 GB GPU; lower training.batch_size or the max lengths if you hit OOM)
python train.py --config configs/roberta_large_multitask.yaml

# export + quantise + evaluate on CPU
python export_onnx.py --checkpoint model_saved/roberta-large-multitask/best --output-dir onnx_model --quantize
python evaluate_onnx.py --onnx-dir onnx_model --split-dir data/splits --int8
```

Outputs (all gitignored) are written to `model_saved/`, `results/` (per-task confusion matrices, predictions, `summary.csv`) and `onnx_model/`.

## Expected results

> **Status:** experiments in progress. The table below will be filled with measured numbers (no estimates).

| Model | Split | Grammar QWK | Cohesion QWK | Vocabulary QWK | Composite QWK | MCRMSE |
|---|---|---|---|---|---|---|
| PyTorch (FP32) | validation | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| PyTorch (FP32) | test | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| ONNX INT8 | test | _TBD_ | _TBD_ | _TBD_ | _TBD_ | — |

Ablations worth reporting: with vs. without GEC corrections; hard labels vs. Gaussian soft labels; fixed vs. uncertainty task weighting.

## Credits

- ELLIPSE corpus: Crossley, S. A., Tian, Y., Baffour, P., Franklin, A., Kim, Y., Morris, W., Benner, B., Picou, A., & Boser, U. (2023). *Measuring second language proficiency using the English Language Learner Insight, Proficiency and Skills Evaluation (ELLIPSE) Corpus.* International Journal of Learner Corpus Research, 9(2), 248–269.
- RoBERTa: Liu, Y., et al. (2019).
- Uncertainty weighting: Kendall, A., Gal, Y., & Cipolla, R. (2018). *Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics.*
- Adapters: Houlsby, N., et al. (2019). *Parameter-Efficient Transfer Learning for NLP.*
- CoEdIT (optional corrections): Raheja, V., et al. (2023).

## License

MIT (see `LICENSE`). ELLIPSE data is CC BY 4.0 and is not redistributed here.
