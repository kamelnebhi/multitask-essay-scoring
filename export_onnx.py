"""Export a trained multitask checkpoint to ONNX, check it against PyTorch, and
optionally produce a dynamically quantised INT8 model.

Usage:
    python export_onnx.py --checkpoint model_saved/roberta-large-multitask/best --output-dir onnx_model
    python export_onnx.py --checkpoint model_saved/roberta-large-multitask/best --output-dir onnx_model --quantize
"""

from __future__ import annotations

import argparse
import inspect
import os
import shutil

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from transformers import AutoTokenizer

from src.model import CONFIG_NAME, MultiTaskCrossEncoderRoberta

STREAMS = ("pair", "single")


class OnnxExportWrapper(nn.Module):
    """Positional-argument wrapper returning plain logits, as torch.onnx.export expects."""

    def __init__(self, model: MultiTaskCrossEncoderRoberta):
        super().__init__()
        self.model = model

    def forward(self, input_ids_pair, attention_mask_pair, input_ids_single, attention_mask_single):
        return self.model(
            input_ids_pair=input_ids_pair,
            attention_mask_pair=attention_mask_pair,
            input_ids_single=input_ids_single,
            attention_mask_single=attention_mask_single,
        ).logits


def input_names() -> list[str]:
    return [f"{kind}_{s}" for s in STREAMS for kind in ("input_ids", "attention_mask")]


def encode(tokenizer, text_a: list[str], text_b: list[str] | None, max_pair: int, max_single: int, tensors: str):
    pair = tokenizer(text_a, text_b, truncation=True, padding="max_length", max_length=max_pair, return_tensors=tensors)
    single = tokenizer(text_a, truncation=True, padding="max_length", max_length=max_single, return_tensors=tensors)
    return {
        "input_ids_pair": pair["input_ids"], "attention_mask_pair": pair["attention_mask"],
        "input_ids_single": single["input_ids"], "attention_mask_single": single["attention_mask"],
    }


def export(model, path: str, max_pair: int, max_single: int, opset: int) -> None:
    wrapper = OnnxExportWrapper(model).eval()
    dummy = (
        torch.ones((1, max_pair), dtype=torch.long), torch.ones((1, max_pair), dtype=torch.long),
        torch.ones((1, max_single), dtype=torch.long), torch.ones((1, max_single), dtype=torch.long),
    )
    dynamic_axes = {name: {0: "batch_size", 1: f"seq_len_{name.rsplit('_', 1)[-1]}"} for name in input_names()}
    dynamic_axes["logits"] = {0: "batch_size"}
    extra = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        extra["dynamo"] = False  # recent torch defaults to the dynamo exporter; keep the TorchScript path
    with torch.no_grad():
        torch.onnx.export(wrapper, dummy, path, opset_version=opset, input_names=input_names(),
                          output_names=["logits"], dynamic_axes=dynamic_axes, do_constant_folding=True, **extra)
    onnx.checker.check_model(onnx.load(path))
    print(f"Exported and validated {path}")


def gemm_to_matmul(input_path: str, output_path: str) -> int:
    """Rewrite Gemm nodes as MatMul + Add, which dynamic quantisation handles more reliably."""
    from onnx import helper, numpy_helper, shape_inference

    model = onnx.load(input_path)
    graph = model.graph
    initializers = {init.name: init for init in graph.initializer}
    to_remove, to_add = [], []
    for node in graph.node:
        if node.op_type != "Gemm":
            continue
        attrs = {a.name: a for a in node.attribute}
        trans_b = attrs["transB"].i if "transB" in attrs else 0
        a, b = node.input[0], node.input[1]
        c = node.input[2] if len(node.input) > 2 else None
        y = node.output[0]
        if trans_b and b in initializers:
            transposed = numpy_helper.from_array(numpy_helper.to_array(initializers[b]).T.copy(), name=b + "_T")
            graph.initializer.append(transposed)
            b = transposed.name
        matmul_out = y + "_matmul" if c else y
        to_add.append(helper.make_node("MatMul", [a, b], [matmul_out], name=node.name + "_matmul"))
        if c:
            to_add.append(helper.make_node("Add", [matmul_out, c], [y], name=node.name + "_add"))
        to_remove.append(node)
    for node in to_remove:
        graph.node.remove(node)
    graph.node.extend(to_add)
    # Drop initializers that are no longer referenced (the original, untransposed weights).
    used = {name for node in graph.node for name in node.input}
    for init in [i for i in graph.initializer if i.name not in used]:
        graph.initializer.remove(init)
    onnx.save(shape_inference.infer_shapes(model), output_path)
    return len(to_remove)


def quantize(fp32_path: str, int8_path: str) -> None:
    from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic

    tmp_matmul = fp32_path.replace(".onnx", "_matmul.onnx")
    tmp_pre = fp32_path.replace(".onnx", "_pre.onnx")
    n = gemm_to_matmul(fp32_path, tmp_matmul)
    print(f"Rewrote {n} Gemm nodes as MatMul + Add")
    quant_pre_process(tmp_matmul, tmp_pre, skip_symbolic_shape=True)
    quantize_dynamic(tmp_pre, int8_path, weight_type=QuantType.QInt8)
    for tmp in (tmp_matmul, tmp_pre):
        os.remove(tmp)
    print(f"Quantised model: {int8_path} ({os.path.getsize(int8_path) / 2**20:.1f} MB)")


def session(path: str) -> ort.InferenceSession:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if ort.get_device() == "GPU" else ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, sess_options=opts, providers=providers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Directory written by train.py (.../best).")
    parser.add_argument("--output-dir", default="onnx_model")
    parser.add_argument("--opset", type=int, default=14)
    parser.add_argument("--atol", type=float, default=1e-2, help="Max abs logit difference PyTorch vs ONNX.")
    parser.add_argument("--quantize", action="store_true", help="Also write an INT8 dynamically quantised model.")
    args = parser.parse_args()

    model = MultiTaskCrossEncoderRoberta.from_checkpoint(args.checkpoint)
    cfg = model.config
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    os.makedirs(args.output_dir, exist_ok=True)
    fp32_path = os.path.join(args.output_dir, "multitask_roberta.onnx")
    export(model, fp32_path, cfg.max_length_pair, cfg.max_length_single, args.opset)

    # Keep tokenizer + config next to the ONNX file so it is self-contained.
    tokenizer.save_pretrained(args.output_dir)
    shutil.copy(os.path.join(args.checkpoint, CONFIG_NAME), os.path.join(args.output_dir, CONFIG_NAME))

    # Consistency check on a sample essay.
    essay = ("Prompt: Should students be required to do community service?\n\n"
             "I think student should do community service because it help them to learn about responsability.")
    correction = ("I think students should do community service because it helps them to learn about responsibility.")
    pt_inputs = encode(tokenizer, [essay], [correction], cfg.max_length_pair, cfg.max_length_single, "pt")
    with torch.no_grad():
        pt_logits = model(**pt_inputs).logits.numpy()
    sess = session(fp32_path)
    used = {i.name for i in sess.get_inputs()}  # an unused stream is pruned from the graph
    np_inputs = {k: v.numpy().astype(np.int64) for k, v in pt_inputs.items() if k in used}
    onnx_logits = sess.run(["logits"], np_inputs)[0]
    max_diff = float(np.abs(pt_logits - onnx_logits).max())
    print(f"PyTorch vs ONNX max |logit diff| = {max_diff:.6f} ({'PASS' if max_diff < args.atol else 'FAIL'})")
    for i, task in enumerate(cfg.task_names):
        sl = slice(i * cfg.num_labels, (i + 1) * cfg.num_labels)
        print(f"  {task:<12} pt_class={int(pt_logits[0, sl].argmax())}  onnx_class={int(onnx_logits[0, sl].argmax())}")
    if max_diff >= args.atol:
        raise SystemExit("PyTorch and ONNX outputs diverge; check the opset or unsupported ops.")

    if args.quantize:
        quantize(fp32_path, os.path.join(args.output_dir, "multitask_roberta_int8.onnx"))
    print(f"FP32 model: {fp32_path} ({os.path.getsize(fp32_path) / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
