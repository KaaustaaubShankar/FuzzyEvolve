"""Train an 8-input, 1-output zero-order TSK fuzzy inference system on Concrete_Data.xls.

This script builds a single-node zero-order fuzzy inference system over the eight
concrete features and attempts gradient-based training with mini-batches and vmap.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from fuzzy_tree import TSKFuzzyTree, mean_squared_error


def resolve_data_path(requested_path: str) -> Path:
    """Resolve dataset path and support common filename variants."""
    candidates = [
        Path(requested_path),
        Path("datasets/Concrete_Data.xls"),
        Path("datasets/concrete_data.xls"),
        Path("datasets/concrete-data.xls"),
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not find concrete dataset. Tried: " + ", ".join(str(p) for p in candidates)
    )


def load_concrete_data(data_path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load concrete data from XLS file."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas is required to load .xls files. Install with: pip install pandas xlrd"
        ) from exc

    try:
        df = pd.read_excel(data_path, engine="xlrd")
    except ImportError as exc:
        raise ImportError("xlrd is required for .xls files. Install with: pip install xlrd") from exc

    df = df.dropna(axis=0)
    if df.shape[1] < 2:
        raise ValueError("Dataset must have at least one feature column and one target column.")

    feature_names = list(df.columns[:-1])
    X = df.iloc[:, :-1].to_numpy(dtype=np.float32)
    y = df.iloc[:, -1].to_numpy(dtype=np.float32)
    return X, y, feature_names


def train_val_split(
    X: np.ndarray,
    y: np.ndarray,
    val_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split into train and validation subsets."""
    rng = np.random.default_rng(seed)
    idx = np.arange(X.shape[0])
    rng.shuffle(idx)

    val_size = max(1, int(X.shape[0] * val_ratio))
    val_idx = idx[:val_size]
    train_idx = idx[val_size:]

    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def standardize(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Z-score standardization with train-set statistics."""
    x_mean = X_train.mean(axis=0, keepdims=True)
    x_std = X_train.std(axis=0, keepdims=True) + 1e-6
    y_mean = np.array([y_train.mean()], dtype=np.float32)
    y_std = np.array([y_train.std() + 1e-6], dtype=np.float32)

    X_train_n = (X_train - x_mean) / x_std
    X_val_n = (X_val - x_mean) / x_std
    y_train_n = (y_train - y_mean[0]) / y_std[0]
    y_val_n = (y_val - y_mean[0]) / y_std[0]

    return X_train_n, y_train_n, X_val_n, y_val_n, {
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
    }


def build_zero_order_config(feature_names: List[str], num_mf: int = 2) -> Dict:
    """Build a single-node 8-input zero-order fuzzy inference system."""
    if len(feature_names) != 8:
        raise ValueError(f"Expected exactly 8 features, got {len(feature_names)}.")

    input_mapping = [{"source": name, "num_mf": num_mf} for name in feature_names]
    total_rules = int(num_mf ** len(feature_names))

    return {
        "tree_id": "concrete_zero_order_8in1out",
        "nodes": [
            {
                "node_id": "root_zero_order_fis",
                "layer": 0,
                "tsk_config": {"order": 0},
                "input_mapping": input_mapping,
                "rule_base_meta": {"total_rules": total_rules},
            }
        ],
    }


def to_scalar(value: jnp.ndarray) -> jnp.ndarray:
    """Convert output to a scalar for loss/eval."""
    return jnp.ravel(jnp.asarray(value))[0]


def build_batch_loss_fn(tree: TSKFuzzyTree, feature_names: List[str]):
    """Create a vmap-based mini-batch loss function."""

    def batch_loss(params: Dict, X_batch: jnp.ndarray, y_batch: jnp.ndarray) -> jnp.ndarray:
        tree.set_all_parameters(params)

        def sample_loss(x_row: jnp.ndarray, y_true: jnp.ndarray) -> jnp.ndarray:
            raw_inputs = {name: x_row[i] for i, name in enumerate(feature_names)}
            outputs = tree.forward(raw_inputs)
            pred = to_scalar(tree.get_root_output(outputs))
            return jnp.square(pred - y_true)

        losses = jax.vmap(sample_loss)(X_batch, y_batch)
        return jnp.mean(losses)

    return batch_loss


@jax.jit
def _apply_updates(params: Dict, updates: Dict) -> Dict:
    """Apply optax updates."""
    return optax.apply_updates(params, updates)


def evaluate_dataset(
    tree: TSKFuzzyTree,
    params: Dict,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
) -> Tuple[float, np.ndarray]:
    """Compute MSE and predictions using vmap."""
    tree.set_all_parameters(params)

    X_jax = jnp.asarray(X, dtype=jnp.float32)
    y_jax = jnp.asarray(y, dtype=jnp.float32)

    def predict_one(x_row: jnp.ndarray) -> jnp.ndarray:
        raw_inputs = {name: x_row[i] for i, name in enumerate(feature_names)}
        outputs = tree.forward(raw_inputs)
        return to_scalar(tree.get_root_output(outputs))

    preds = jax.vmap(predict_one)(X_jax)
    mse = jnp.mean(jnp.square(preds - y_jax))
    return float(mse), np.asarray(preds, dtype=np.float32)


def train_zero_order_fis(
    data_path: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    val_ratio: float,
    seed: int,
    num_mf: int,
) -> None:
    """Train the zero-order FIS on concrete data."""
    resolved_path = resolve_data_path(data_path)
    X, y, feature_names = load_concrete_data(resolved_path)

    X_train, y_train, X_val, y_val = train_val_split(X, y, val_ratio=val_ratio, seed=seed)
    X_train, y_train, X_val, y_val, stats = standardize(X_train, y_train, X_val, y_val)

    config = build_zero_order_config(feature_names, num_mf=num_mf)
    tree = TSKFuzzyTree(config)

    params = tree.get_all_parameters()
    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(params)
    batch_loss_fn = build_batch_loss_fn(tree, feature_names)
    value_and_grad = jax.value_and_grad(batch_loss_fn)
    rng = np.random.default_rng(seed)

    print(f"Using dataset: {resolved_path}")
    print(f"Samples: train={X_train.shape[0]}, val={X_val.shape[0]}, features={X_train.shape[1]}")
    print(f"Tree nodes: {len(config['nodes'])}")
    print(f"Rule count: {config['nodes'][0]['rule_base_meta']['total_rules']}")

    for epoch in range(1, epochs + 1):
        order = rng.permutation(X_train.shape[0])
        train_losses = []

        for start in range(0, X_train.shape[0], batch_size):
            end = min(start + batch_size, X_train.shape[0])
            batch_idx = order[start:end]
            X_batch = jnp.asarray(X_train[batch_idx], dtype=jnp.float32)
            y_batch = jnp.asarray(y_train[batch_idx], dtype=jnp.float32)

            loss, grads = value_and_grad(params, X_batch, y_batch)
            updates, opt_state = optimizer.update(grads, opt_state, params)
            params = _apply_updates(params, updates)
            train_losses.append(float(loss))

        train_mse = float(np.mean(train_losses))
        val_mse_norm, val_preds_norm = evaluate_dataset(tree, params, X_val, y_val, feature_names)

        y_val_denorm = y_val * stats["y_std"][0] + stats["y_mean"][0]
        val_preds_denorm = val_preds_norm * stats["y_std"][0] + stats["y_mean"][0]
        rmse = float(np.sqrt(np.mean((val_preds_denorm - y_val_denorm) ** 2)))
        ss_res = float(np.sum((y_val_denorm - val_preds_denorm) ** 2))
        ss_tot = float(np.sum((y_val_denorm - np.mean(y_val_denorm)) ** 2) + 1e-12)
        r2 = 1.0 - (ss_res / ss_tot)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:03d} | train_mse(norm)={train_mse:.5f} | "
                f"val_mse(norm)={val_mse_norm:.5f} | val_rmse(MPa)={rmse:.3f} | val_r2={r2:.3f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train an 8-input, 1-output zero-order TSK fuzzy inference system on Concrete_Data.xls"
    )
    parser.add_argument("--data-path", type=str, default="datasets/Concrete_Data.xls")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-mf", type=int, default=2)

    args = parser.parse_args()
    train_zero_order_fis(
        data_path=args.data_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        val_ratio=args.val_ratio,
        seed=args.seed,
        num_mf=args.num_mf,
    )
