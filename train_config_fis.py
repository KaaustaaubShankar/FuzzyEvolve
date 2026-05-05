#!/usr/bin/env python
"""
Train a fuzzy tree system from a config file for 100 epochs.

Usage:
    python train_config_fis.py --config config.json --batch-size 64 --learning-rate 0.003
"""

import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Import from fuzzy_tree library
from fuzzy_tree.tree import TSKFuzzyTree


def load_concrete_data(excel_file="datasets/Concrete_Data.xls"):
    """Load concrete compressive strength dataset."""
    df = pd.read_excel(excel_file)
    
    # Get feature names
    feature_names = list(df.columns[:-1])
    
    # Target is the last column (compressive strength in MPa)
    X = df.iloc[:, :-1].values.astype(np.float32)
    y = df.iloc[:, -1].values.astype(np.float32)
    
    # Normalize
    X_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()
    
    X_norm = X_scaler.fit_transform(X)
    y_norm = y_scaler.fit_transform(y.reshape(-1, 1)).flatten()
    
    # Train/val split (80/20)
    n_samples = len(X)
    n_train = int(0.8 * n_samples)
    
    indices = np.random.permutation(n_samples)
    train_idx, val_idx = indices[:n_train], indices[n_train:]
    
    X_train, X_val = X_norm[train_idx], X_norm[val_idx]
    y_train, y_val = y_norm[train_idx], y_norm[val_idx]
    
    return (X_train, y_train, X_val, y_val), (X_scaler, y_scaler), feature_names


def _compute_predictions_batch(tree, X_batch, feature_names):
    """Compute predictions for batch using feature name dict."""
    preds = []
    for x in X_batch:
        # Create dict with feature names as keys
        raw_inputs = {name: x[i] for i, name in enumerate(feature_names)}
        pred = tree.forward(raw_inputs)
        out_dict = tree.get_root_output(pred)
        if isinstance(out_dict, dict) and 'output' in out_dict:
            pred_val = out_dict['output']
        else:
            pred_val = out_dict
        preds.append(pred_val)
    return jnp.array(preds).flatten()


def build_batch_loss_fn(tree, X_batch, y_batch, feature_names):
    """Create a loss function for a batch."""
    preds = _compute_predictions_batch(tree, X_batch, feature_names)
    return jnp.mean((preds - y_batch) ** 2)


def evaluate_dataset(tree, X, y, feature_names, batch_size=128):
    """Evaluate entire dataset with batching."""
    losses = []
    for i in range(0, len(X), batch_size):
        x_batch = X[i:i+batch_size]
        y_batch = y[i:i+batch_size]
        loss = build_batch_loss_fn(tree, x_batch, y_batch, feature_names)
        losses.append(float(loss))
    return np.mean(losses)


def train_config_fis(
    config_file,
    epochs=100,
    batch_size=64,
    learning_rate=0.003,
    seed=42,
):
    """Train a fuzzy tree from config file for specified epochs."""
    
    # Set seed
    np.random.seed(seed)
    jax.random.PRNGKey(seed)
    
    # Load dataset
    (X_train, y_train, X_val, y_val), (X_scaler, y_scaler), feature_names = load_concrete_data()
    
    print(f"Using config: {config_file}")
    print(f"Dataset: train={len(X_train)}, val={len(X_val)}, features={X_train.shape[1]}")
    
    # Load tree from config
    tree = TSKFuzzyTree.load_from_file(config_file)
    
    # Get initial parameters
    params = tree.get_all_parameters()
    total_params = sum(p.size for p in jax.tree_util.tree_leaves(params) if hasattr(p, 'size'))
    print(f"Tree loaded: {len(tree.nodes)} nodes, {total_params} parameters")
    
    # Setup optimizer
    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(params)
    
    @jax.jit
    def _apply_updates(params, opt_state, grads):
        updates, opt_state = optimizer.update(grads, opt_state)
        params = jax.tree_util.tree_map(lambda p, u: p + u, params, updates)
        return params,opt_state
    
    # Training loop
    print(f"\nTraining for {epochs} epochs...\n")
    
    for epoch in range(1, epochs + 1):
        # Mini-batch training
        epoch_losses = []
        for i in range(0, len(X_train), batch_size):
            x_batch = X_train[i:i+batch_size]
            y_batch = y_train[i:i+batch_size]
            
            def loss_fn(p):
                tree.set_all_parameters(p)
                return build_batch_loss_fn(tree, x_batch, y_batch, feature_names)
            
            loss, grads = jax.value_and_grad(loss_fn)(params)
            epoch_losses.append(float(loss))
            params, opt_state = _apply_updates(params, opt_state, grads)
        
        train_mse = np.mean(epoch_losses)
        
        # Validation
        tree.set_all_parameters(params)
        val_mse = evaluate_dataset(tree, X_val, y_val, feature_names, batch_size=128)
        
        # Denormalize RMSE
        y_scale = float(y_scaler.data_max_[0] - y_scaler.data_min_[0]) if hasattr(y_scaler.data_max_, '__len__') else float(y_scaler.data_max_ - y_scaler.data_min_)
        val_rmse_mpa = np.sqrt(val_mse) * y_scale
        
        # Compute R²
        y_pred = []
        for x in X_val:
            pred_out = tree.forward({name: x[i] for i, name in enumerate(feature_names)})
            root_out = tree.get_root_output(pred_out)
            if isinstance(root_out, dict) and 'output' in root_out:
                pred_val = float(np.squeeze(root_out['output']))
            else:
                pred_val = float(np.squeeze(root_out))
            y_pred.append(pred_val)
        y_pred = np.array(y_pred)
        
        ss_res = np.sum((y_val - y_pred) ** 2)
        ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
        
        if epoch % max(1, epochs // 10) == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d} | train_mse(norm)={float(train_mse):.5f} | "
                f"val_mse(norm)={float(val_mse):.5f} | val_rmse(MPa)={float(val_rmse_mpa):.3f} | val_r2={float(r2):.3f}"
            )
    
    print("\nTraining complete!")
    return tree, params


def main():
    parser = argparse.ArgumentParser(
        description="Train a fuzzy tree from a config file for 100 epochs."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config file",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for training (default: 64)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.003,
        help="Learning rate (default: 0.003)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    
    args = parser.parse_args()
    
    # Verify config file exists
    if not Path(args.config).exists():
        print(f"Error: Config file '{args.config}' not found.", file=sys.stderr)
        sys.exit(1)
    
    # Train for 100 epochs
    train_config_fis(
        config_file=args.config,
        epochs=100,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
