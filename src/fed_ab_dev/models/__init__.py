"""ESM-2 + LoRA model wrapper and shared FP16/FedProx/DP training utilities."""

from fed_ab_dev.models.esm_lora import (
    AntibodyCollator,
    EsmLoraDevelopabilityModel,
    SimpleAminoAcidTokenizer,
    build_model_and_tokenizer,
    count_parameters,
    get_trainable_ndarrays,
    get_trainable_param_names,
    load_adapter_checkpoint,
    save_adapter_checkpoint,
    set_trainable_ndarrays,
)
from fed_ab_dev.models.trainer import (
    EvalOutput,
    TrainOutput,
    evaluate_model,
    train_local_epochs,
)

__all__ = [
    "AntibodyCollator",
    "EsmLoraDevelopabilityModel",
    "EvalOutput",
    "SimpleAminoAcidTokenizer",
    "TrainOutput",
    "build_model_and_tokenizer",
    "count_parameters",
    "evaluate_model",
    "get_trainable_ndarrays",
    "get_trainable_param_names",
    "load_adapter_checkpoint",
    "save_adapter_checkpoint",
    "set_trainable_ndarrays",
    "train_local_epochs",
]
