"""Run a config-driven Flower FedAvg simulation for provincial forecasting."""

from __future__ import annotations

import argparse
import copy
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from experiments.run_centralized import prepare_experiment
from src.evaluation.metrics import calculate_metrics
from src.models.factory import create_model
from src.utils.config import load_config
from src.utils.experiment_paths import federated_dir
from src.utils.seed import set_seed


def _loader(split, batch_size: int, shuffle: bool) -> DataLoader:
    X, y, _ = split
    # Ray may deserialize arrays as read-only. Copying makes tensors writable
    # and prevents PyTorch's undefined-behaviour warning during local training.
    return DataLoader(
        TensorDataset(torch.from_numpy(np.array(X, copy=True)), torch.from_numpy(np.array(y, copy=True))),
        batch_size=batch_size,
        shuffle=shuffle,
    )


def _device_name(config: dict[str, Any]) -> str:
    configured = str(config["training"].get("device", "auto"))
    if configured == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if configured == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("training.device is cuda but CUDA is not available")
    return configured


def _client_factories(prepared: dict[str, Any], config: dict[str, Any]):
    training, client_ids = config["training"], prepared["client_ids"]
    batch_size, device = int(training.get("batch_size", 32)), _device_name(config)
    base_seed = int(config.get("project", {}).get("seed", 42))

    def build(client_index: int) -> FederatedClient:
        set_seed(base_seed + client_index)
        local = prepared["clients"][client_ids[client_index]]
        scaled = local["scaled_splits"]
        return FederatedClient(
            model=create_model(config, input_size=local["X"].shape[-1]),
            trainloader=_loader(scaled["train"], batch_size, True),
            testloader=_loader(scaled["validation"], batch_size, False),
            scaler=local["scaler"], device=device,
            epochs=int(config["federated"].get("local_epochs", 1)),
            learning_rate=float(training.get("learning_rate", 1e-3)),
            loss=str(training.get("loss", "mse")), optimizer=str(training.get("optimizer", "adam")),
        )

    return client_ids, build


def _aggregate_evaluate_metrics(metrics: list[tuple[int, dict[str, float]]]) -> dict[str, float]:
    """Aggregate macro and pooled metrics returned in original target units."""
    positive = [(count, values) for count, values in metrics if count > 0]
    total = sum(count for count, _ in positive)
    if not total:
        return {}
    absolute = sum(values["abs_error_sum"] for _, values in positive)
    squared = sum(values["squared_error_sum"] for _, values in positive)
    return {
        "mae_micro": absolute / total,
        "rmse_micro": float(np.sqrt(squared / total)),
        "mae_macro": float(np.mean([values["mae"] for _, values in positive])),
        "rmse_macro": float(np.mean([values["rmse"] for _, values in positive])),
        "evaluated_examples": float(total),
    }


def _strategy(fl: Any, initial_parameters: list[np.ndarray], config: dict[str, Any]):
    client_count = int(config.get("centralized", {}).get("expected_clients", 5))

    class CheckpointFedAvg(fl.server.strategy.FedAvg):
        def __init__(self) -> None:
            super().__init__(
                fraction_fit=float(config["federated"].get("fraction_fit", 1.0)),
                fraction_evaluate=float(config["federated"].get("fraction_evaluate", 1.0)),
                min_fit_clients=client_count, min_evaluate_clients=client_count,
                min_available_clients=client_count,
                initial_parameters=fl.common.ndarrays_to_parameters(initial_parameters),
                on_fit_config_fn=lambda _: {"local_epochs": int(config["federated"].get("local_epochs", 1))},
                evaluate_metrics_aggregation_fn=_aggregate_evaluate_metrics,
            )
            self.best_round, self.best_validation_mae = 0, float("inf")
            self.best_parameters: list[np.ndarray] | None = None
            self.round_parameters: dict[int, list[np.ndarray]] = {}

        def aggregate_fit(self, server_round, results, failures):
            parameters, metrics = super().aggregate_fit(server_round, results, failures)
            if parameters is not None:
                self.round_parameters[server_round] = [np.array(item, copy=True) for item in fl.common.parameters_to_ndarrays(parameters)]
            return parameters, metrics

        def aggregate_evaluate(self, server_round, results, failures):
            loss, metrics = super().aggregate_evaluate(server_round, results, failures)
            current = float(metrics.get("mae_macro", float("inf"))) if metrics else float("inf")
            if current < self.best_validation_mae and server_round in self.round_parameters:
                self.best_validation_mae, self.best_round = current, server_round
                self.best_parameters = [np.array(item, copy=True) for item in self.round_parameters[server_round]]
            return loss, metrics

    return CheckpointFedAvg()


def _evaluate_test(prepared, config, parameters):
    client_ids, build_client = _client_factories(prepared, config)
    rows, frames = [], []
    batch_size = int(config["training"].get("batch_size", 32))
    for index, client_id in enumerate(client_ids):
        local, client = prepared["clients"][client_id], build_client(index)
        client.testloader = _loader(local["scaled_splits"]["test"], batch_size, False)
        _, count, metrics = client.evaluate(parameters, {"split": "test"})
        client.model.eval()
        actual, predicted = [], []
        with torch.no_grad():
            for inputs, targets in client.testloader:
                predicted.append(client.model(inputs.to(client.device)).cpu().numpy())
                actual.append(targets.numpy())
        actual_raw = local["scaler"].inverse_transform(np.concatenate(actual))
        predicted_raw = local["scaler"].inverse_transform(np.concatenate(predicted))
        province = str(local["data"][config["data"].get("group_column", "province")].iloc[0])
        rows.append({"client_id": client_id, "province": province, "n_test": count, **metrics})
        frame = local["scaled_splits"]["test"][2].copy()
        # Sequence metadata already carries the province; preserve it rather
        # than inserting a duplicate column.
        frame["province"] = province
        frame.insert(0, "client_id", client_id)
        frame["actual"], frame["predicted"] = actual_raw.reshape(-1), predicted_raw.reshape(-1)
        frames.append(frame)
    per_client, predictions = pd.DataFrame(rows), pd.concat(frames, ignore_index=True)
    pooled = calculate_metrics(predictions["actual"], predictions["predicted"])
    return per_client, predictions, {
        "client_count": len(per_client), "test_examples": int(len(predictions)),
        "mae_macro": float(per_client["mae"].mean()), "rmse_macro": float(per_client["rmse"].mean()),
        "mae_micro": pooled["mae"], "rmse_micro": pooled["rmse"],
    }


def run_experiment(config: dict[str, Any]) -> dict[str, Any]:
    """Execute one reproducible all-client FedAvg simulation with Flower."""
    try:
        import flwr as fl
    except ImportError as error:
        raise RuntimeError("Flower is required. Activate the 'torch-flwr' environment from environment.yml.") from error
    global FederatedClient
    from src.federated.client import FederatedClient
    config = copy.deepcopy(config)
    config.setdefault("project", {})["mode"] = "federated"
    config.setdefault("federated", {})["enabled"] = True
    prepared = prepare_experiment(config)
    client_ids, build_client = _client_factories(prepared, config)
    initial_parameters = build_client(0).get_parameters()
    strategy = _strategy(fl, initial_parameters, config)

    def client_fn(context):
        index = int(context.node_config.get("partition-id", context.node_id))
        return build_client(index).to_client()

    history = fl.simulation.start_simulation(
        client_fn=client_fn, num_clients=len(client_ids),
        config=fl.server.ServerConfig(num_rounds=int(config["federated"]["rounds"])), strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )
    if strategy.best_parameters is None:
        raise RuntimeError("FedAvg completed without a validation checkpoint")
    per_client, predictions, aggregate = _evaluate_test(prepared, config, strategy.best_parameters)
    output_dir = federated_dir(config); output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    np.savez(output_dir / "global_best_parameters.npz", *strategy.best_parameters)
    per_client.to_csv(output_dir / "per_client_test_metrics.csv", index=False)
    predictions.to_csv(output_dir / "global_test_predictions.csv", index=False)
    summary = {"best_round": strategy.best_round, "best_validation_mae_macro": strategy.best_validation_mae, **aggregate}
    with (output_dir / "aggregate_test_metrics.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(summary, handle, sort_keys=False)
    rounds = getattr(history, "metrics_distributed", {}).get("mae_macro", [])
    pd.DataFrame(rounds, columns=["round", "validation_mae_macro"]).to_csv(output_dir / "round_history.csv", index=False)
    return {"output_dir": output_dir, "summary": summary, "per_client": per_client}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Flower FedAvg provincial simulation")
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args()
    result = run_experiment(load_config(args.config))
    print(f"FedAvg complete. Results: {result['output_dir']}")


if __name__ == "__main__":
    main()
