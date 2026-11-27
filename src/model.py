"""Multitask RoBERTa cross-encoder with attention pooling and per-task adapters.

Architecture (one shared encoder, two input streams):

    pair stream   : [essay] </s></s> [GEC correction]  -> tasks with input == "pair"
    single stream : [essay]                            -> tasks with input == "single"

    encoder -> concat(CLS, attention pooling) -> shared trunk (Linear + GELU + LayerNorm)
            -> per-task bottleneck adapter (residual) -> per-task projection -> per-task head

Each task head predicts ``num_labels`` ordinal classes. The output is the concatenation of
all task logits, shape ``[batch, n_tasks * num_labels]``, in the order of ``tasks``. The model
also holds one learnable log-sigma per task, used for homoscedastic uncertainty weighting
of the task losses (Kendall et al., 2018).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
from transformers import AutoConfig, RobertaModel
from transformers.modeling_outputs import SequenceClassifierOutput

CONFIG_NAME = "multitask_config.json"


@dataclass
class TaskSpec:
    name: str
    input: str = "single"          # "pair" (essay + correction) or "single" (essay only)
    adapter_bottleneck: int = 64
    proj_dim: int = 256


@dataclass
class MultiTaskConfig:
    model_name: str = "FacebookAI/roberta-large"
    num_labels: int = 9
    trunk_dim: int = 768
    dropout: float = 0.1
    tasks: list[TaskSpec] = field(default_factory=list)
    max_length_pair: int = 512
    max_length_single: int = 256

    @classmethod
    def from_dict(cls, d: dict) -> "MultiTaskConfig":
        d = dict(d)
        d["tasks"] = [t if isinstance(t, TaskSpec) else TaskSpec(**t) for t in d.get("tasks", [])]
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json_string(self) -> str:  # used by some transformers logging callbacks
        return json.dumps(self.to_dict(), indent=2)

    @property
    def task_names(self) -> list[str]:
        return [t.name for t in self.tasks]


class AttentionPooling(nn.Module):
    """Learned attention pooling over sequence positions."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        scores = self.attn(hidden_states).squeeze(-1)
        scores = scores.masked_fill(attention_mask == 0, -1e4)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        return (hidden_states * weights).sum(dim=1)


class TaskAdapter(nn.Module):
    """Residual bottleneck adapter that specialises the shared trunk for one task."""

    def __init__(self, hidden_size: int, bottleneck: int = 64):
        super().__init__()
        self.down = nn.Linear(hidden_size, bottleneck)
        self.up = nn.Linear(bottleneck, hidden_size)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.up(self.act(self.down(x))))


def _projection(in_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, out_dim), nn.GELU(), nn.LayerNorm(out_dim))


class MultiTaskCrossEncoderRoberta(nn.Module):
    def __init__(self, config: MultiTaskConfig, encoder: RobertaModel | None = None):
        super().__init__()
        if not config.tasks:
            raise ValueError("MultiTaskConfig.tasks must not be empty.")
        self.config = config
        self.encoder = encoder if encoder is not None else RobertaModel.from_pretrained(config.model_name)
        hidden = self.encoder.config.hidden_size

        self.attn_pool = AttentionPooling(hidden)
        self.shared_trunk = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(hidden * 2, config.trunk_dim),
            nn.GELU(),
            nn.LayerNorm(config.trunk_dim),
        )
        self.adapters = nn.ModuleDict(
            {t.name: TaskAdapter(config.trunk_dim, t.adapter_bottleneck) for t in config.tasks})
        self.projections = nn.ModuleDict(
            {t.name: _projection(config.trunk_dim, t.proj_dim, config.dropout) for t in config.tasks})
        self.heads = nn.ModuleDict({t.name: nn.Linear(t.proj_dim, config.num_labels) for t in config.tasks})
        self.log_sigma = nn.Parameter(torch.zeros(len(config.tasks)))

    def _encode_and_pool(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = out.last_hidden_state[:, 0, :]
        attn_repr = self.attn_pool(out.last_hidden_state, attention_mask)
        return self.shared_trunk(torch.cat([cls_repr, attn_repr], dim=-1))

    def forward(
        self,
        input_ids_pair=None,
        attention_mask_pair=None,
        input_ids_single=None,
        attention_mask_single=None,
        labels=None,
        **kwargs,
    ) -> SequenceClassifierOutput:
        inputs = {"pair": (input_ids_pair, attention_mask_pair), "single": (input_ids_single, attention_mask_single)}
        shared = {
            stream: self._encode_and_pool(*inputs[stream])
            for stream in {t.input for t in self.config.tasks}
        }
        logits = [
            self.heads[t.name](self.projections[t.name](self.adapters[t.name](shared[t.input])))
            for t in self.config.tasks
        ]
        return SequenceClassifierOutput(loss=None, logits=torch.cat(logits, dim=-1))

    # ------------------------------------------------------------------ I/O
    def save_checkpoint(self, output_dir: str, tokenizer=None) -> None:
        """Save weights, encoder config and multitask config (no Hub download needed to reload)."""
        os.makedirs(output_dir, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(output_dir, "pytorch_model.bin"))
        self.encoder.config.save_pretrained(output_dir)
        with open(os.path.join(output_dir, CONFIG_NAME), "w", encoding="utf-8") as f:
            json.dump(self.config.to_dict(), f, indent=2)
        if tokenizer is not None:
            tokenizer.save_pretrained(output_dir)

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: str, map_location: str = "cpu") -> "MultiTaskCrossEncoderRoberta":
        with open(os.path.join(checkpoint_dir, CONFIG_NAME), encoding="utf-8") as f:
            config = MultiTaskConfig.from_dict(json.load(f))
        config.dropout = 0.0  # inference / export
        encoder = RobertaModel(AutoConfig.from_pretrained(checkpoint_dir), add_pooling_layer=True)
        model = cls(config, encoder=encoder)
        state_dict = torch.load(os.path.join(checkpoint_dir, "pytorch_model.bin"), map_location=map_location)
        model.load_state_dict(state_dict)
        return model.eval()
