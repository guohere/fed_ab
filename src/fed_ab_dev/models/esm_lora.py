"""ESM-2 backbone wrapped with PEFT LoRA adapters and mean-pooled prediction head."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from transformers import AutoModel, AutoTokenizer, EsmConfig, EsmModel

from fed_ab_dev.config import ModelConfig, TaskType


class SimpleAminoAcidTokenizer:
    """Minimal offline ESM-compatible tokenizer for fast CPU unit/smoke tests."""

    _VOCAB_LIST: tuple[str, ...] = (
        "<cls>",
        "<pad>",
        "<eos>",
        "<unk>",
        "L",
        "A",
        "G",
        "V",
        "S",
        "E",
        "R",
        "T",
        "I",
        "D",
        "P",
        "K",
        "Q",
        "N",
        "F",
        "Y",
        "M",
        "H",
        "W",
        "C",
        "X",
        "B",
        "U",
        "Z",
        "O",
        ".",
        "-",
        "<null_1>",
        "<mask>",
    )

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(self._VOCAB_LIST)}
        self.cls_token: str = "<cls>"
        self.pad_token: str = "<pad>"
        self.eos_token: str = "<eos>"
        self.unk_token: str = "<unk>"
        self.cls_token_id: int = self.vocab[self.cls_token]
        self.pad_token_id: int = self.vocab[self.pad_token]
        self.eos_token_id: int = self.vocab[self.eos_token]
        self.unk_token_id: int = self.vocab[self.unk_token]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _encode_single(self, text: str, max_length: int) -> list[int]:
        ids: list[int] = [self.cls_token_id]
        segments = text.split(self.eos_token)
        for seg_idx, segment in enumerate(segments):
            for ch in segment.strip():
                ids.append(self.vocab.get(ch, self.unk_token_id))
            if seg_idx < len(segments) - 1:
                ids.append(self.eos_token_id)
        ids.append(self.eos_token_id)
        if len(ids) > max_length:
            ids = ids[: max_length - 1] + [self.eos_token_id]
        return ids

    def __call__(
        self,
        sequences: list[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 320,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        del truncation, return_tensors
        encoded = [self._encode_single(seq, max_length=max_length) for seq in sequences]
        target_len = max(len(x) for x in encoded) if padding else len(encoded[0])

        input_ids = torch.full((len(encoded), target_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(encoded), target_len), dtype=torch.long)
        for row_idx, seq_ids in enumerate(encoded):
            length = len(seq_ids)
            input_ids[row_idx, :length] = torch.tensor(seq_ids, dtype=torch.long)
            attention_mask[row_idx, :length] = 1

        return {"input_ids": input_ids, "attention_mask": attention_mask}


class AntibodyCollator:
    """Tokenizes '<VH_SEQ></s><VL_SEQ>' batches while mapping '</s>' to tokenizer.eos_token."""

    def __init__(self, tokenizer: Any, max_length: int = 320) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.eos_token: str = str(getattr(tokenizer, "eos_token", "<eos>") or "<eos>")

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        sequences = [
            str(item["sequence"]).replace("</s>", self.eos_token) for item in batch
        ]
        encoded = self.tokenizer(
            sequences,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        labels = torch.stack([item["label"] for item in batch]).float()
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": labels,
            "antibody_ids": [str(item["antibody_id"]) for item in batch],
        }


class EsmLoraDevelopabilityModel(nn.Module):
    """Frozen ESM-2 encoder + PEFT LoRA adapters + masked mean-pooling prediction head."""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        task_type: TaskType = "classification",
        head_dropout: float = 0.1,
        cls_token_id: int | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.hidden_size = hidden_size
        self.task_type: TaskType = task_type
        self.cls_token_id = cls_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(head_dropout),
            nn.Linear(hidden_size, 1),
        )

    def _masked_mean_pool(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        valid_mask = attention_mask.bool()
        if self.cls_token_id is not None:
            valid_mask = valid_mask & (input_ids != self.cls_token_id)
        if self.eos_token_id is not None:
            valid_mask = valid_mask & (input_ids != self.eos_token_id)
        if self.pad_token_id is not None:
            valid_mask = valid_mask & (input_ids != self.pad_token_id)

        # Fall back to attention_mask for any sequence that would otherwise have 0 valid tokens
        empty_rows = valid_mask.sum(dim=1) == 0
        if torch.any(empty_rows):
            valid_mask = torch.where(
                empty_rows.unsqueeze(1),
                attention_mask.bool(),
                valid_mask,
            )

        mask_f = valid_mask.unsqueeze(-1).to(hidden_states.dtype)
        summed = (hidden_states * mask_f).sum(dim=1)
        counts = mask_f.sum(dim=1).clamp(min=1.0)
        return summed / counts

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states: torch.Tensor = outputs.last_hidden_state
        pooled = self._masked_mean_pool(hidden_states, input_ids, attention_mask)
        logits: torch.Tensor = self.head(pooled).squeeze(-1)
        return logits


def build_model_and_tokenizer(
    cfg: ModelConfig,
) -> tuple[EsmLoraDevelopabilityModel, Any]:
    """Instantiate ESM-2 (or tiny dummy ESM) wrapped with rank-r PEFT LoRA adapters."""
    from peft import LoraConfig, get_peft_model

    if cfg.use_tiny_dummy_backbone:
        tokenizer: Any = SimpleAminoAcidTokenizer()
        # Sized so rank-16 LoRA matches the real ~2% trainable parameter ratio while running fast on CPU.
        esm_cfg = EsmConfig(
            vocab_size=tokenizer.vocab_size,
            hidden_size=384,
            num_hidden_layers=4,
            num_attention_heads=6,
            intermediate_size=1536,
            pad_token_id=tokenizer.pad_token_id,
            max_position_embeddings=514,
            position_embedding_type="rotary",
        )
        base_backbone: Any = EsmModel(esm_cfg, add_pooling_layer=False)
        hidden_size = int(esm_cfg.hidden_size)
    else:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        base_backbone = AutoModel.from_pretrained(cfg.model_name, add_pooling_layer=False)
        hidden_size = int(base_backbone.config.hidden_size)

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        bias="none",
    )
    peft_backbone = get_peft_model(base_backbone, lora_cfg)

    model = EsmLoraDevelopabilityModel(
        backbone=peft_backbone,
        hidden_size=hidden_size,
        task_type=cfg.task_type,
        head_dropout=cfg.head_dropout,
        cls_token_id=getattr(tokenizer, "cls_token_id", None),
        eos_token_id=getattr(tokenizer, "eos_token_id", None),
        pad_token_id=getattr(tokenizer, "pad_token_id", None),
    )
    return model, tokenizer


def count_parameters(model: nn.Module) -> dict[str, float | int]:
    """Return total, trainable, and trainable fraction of model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fraction = float(trainable) / float(total) if total > 0 else 0.0
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_fraction": fraction,
        "trainable_percent": fraction * 100.0,
    }


def get_trainable_param_names(model: nn.Module) -> list[str]:
    """Return ordered parameter names for trainable (LoRA + head) tensors only."""
    return [name for name, param in model.named_parameters() if param.requires_grad]


def get_trainable_ndarrays(model: nn.Module) -> list[np.ndarray]:
    """Serialize ONLY trainable LoRA + head weights as float32 NumPy arrays.

    Frozen ESM-2 backbone weights are never extracted or transmitted across clients.
    """
    return [
        param.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
        for _, param in model.named_parameters()
        if param.requires_grad
    ]


def set_trainable_ndarrays(
    model: nn.Module,
    parameters: Sequence[np.ndarray],
) -> None:
    """Load ONLY trainable LoRA + head weights from an ordered list of NumPy arrays."""
    trainable_params = [
        (name, param) for name, param in model.named_parameters() if param.requires_grad
    ]
    if len(trainable_params) != len(parameters):
        raise ValueError(
            f"Expected {len(trainable_params)} trainable tensors, received {len(parameters)}."
        )

    with torch.no_grad():
        for (name, param), arr in zip(trainable_params, parameters):
            tensor = torch.as_tensor(arr, dtype=param.dtype, device=param.device)
            if tuple(tensor.shape) != tuple(param.shape):
                raise ValueError(
                    f"Shape mismatch for trainable parameter '{name}': "
                    f"expected {tuple(param.shape)}, got {tuple(tensor.shape)}."
                )
            param.copy_(tensor)


def save_adapter_checkpoint(
    model: EsmLoraDevelopabilityModel,
    save_dir: str | Path,
) -> Path:
    """Save PEFT LoRA adapter (adapter_model.safetensors) and head weights to disk/Drive."""
    out_path = Path(save_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Writes adapter_model.safetensors + adapter_config.json
    peft_backbone: Any = model.backbone
    peft_backbone.save_pretrained(str(out_path), safe_serialization=True)
    head_state = {
        k: v.detach().to(device="cpu", dtype=torch.float32).contiguous()
        for k, v in model.head.state_dict().items()
    }
    save_safetensors(head_state, str(out_path / "head.safetensors"))
    return out_path


def load_adapter_checkpoint(
    model: EsmLoraDevelopabilityModel,
    checkpoint_dir: str | Path,
) -> None:
    """Load saved adapter_model.safetensors and head.safetensors into an initialized model."""
    ckpt_path = Path(checkpoint_dir)
    adapter_file = ckpt_path / "adapter_model.safetensors"
    head_file = ckpt_path / "head.safetensors"

    if not adapter_file.exists():
        raise FileNotFoundError(f"Adapter checkpoint not found: {adapter_file}")
    if not head_file.exists():
        raise FileNotFoundError(f"Head checkpoint not found: {head_file}")

    from peft import set_peft_model_state_dict

    adapter_state = load_safetensors(str(adapter_file))
    set_peft_model_state_dict(model.backbone, adapter_state)

    head_state = load_safetensors(str(head_file))
    model.head.load_state_dict(head_state, strict=True)
