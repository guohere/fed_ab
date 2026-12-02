"""Modern Flower ClientApp and ServerApp modules for Federated LoRA ESM-2."""

from fed_ab_dev.fl.client_app import AntibodyFlowerClient, app as client_app, client_fn
from fed_ab_dev.fl.server_app import (
    FedAbStrategy,
    app as server_app,
    run_flower_simulation,
    server_fn,
    weighted_average_metrics,
)

__all__ = [
    "AntibodyFlowerClient",
    "FedAbStrategy",
    "client_app",
    "client_fn",
    "run_flower_simulation",
    "server_app",
    "server_fn",
    "weighted_average_metrics",
]
