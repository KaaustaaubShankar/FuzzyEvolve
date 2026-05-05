#!/usr/bin/env python
"""
Train a fuzzy tree system from a config file.

Usage:
    python train_config_fis.py --config config.json --epochs 100 --batch-size 64 --learning-rate 0.003
"""

import argparse
import json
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
    
    return (X_train, y_train, X_val, y_val), (X_scaler, y_scaler)


def build_batch_loss_fn(tree, X_batch, y_batch):
    """Create a vmapped loss function for a batch."""
    def sample_loss(x, y):
        pred = tree.forward(x.reshape(1, -1))
        return jnp.mean((pred - y) ** 2)
    
    # Vmap over batch dimension
    loss_fn = jax.vmap(sample_loss)
    losses = loss_fn(X_batch, y_batch)
    return jnp.mean(losses)


def evaluate_dataset(tree, X, y, batch_size=128):
    """Evaluate entire dataset with batching."""
    def batch_loss(x_batch, y_batch):
        return build_batch_loss_fn(tree, x_batch, y_batch)
    
    losses = []
    for i in range(0, len(X), batch_size):
        x_batch = X[i:i+batch_size]
        y_batch = y[i:i+batch_size]
        loss = batch_loss(x_batch, y_batch)
        losses.append(float(loss))
    
    return np.mean(losses)


def train_config_fis(
    config_file,
    epochs=100,
    batch_size=64,
    learning_rate=0.003,
    seed=42,
):
    """Train a fuzzy tree from config file."""
    
    # Set seed for reproducibility
    np.random.seed(seed)
    key = jax.random.PRNGKey(seed)
    
    # Load dataset
    (X_train, y_train, X_val, y_val), (X_scaler, y_scaler) = load_concrete_data()
    
    print(f"Using config: {config_file}")
    print(f"Dataset: train={len(X_train)}, val={len(X_val)}, features={X_train.shape[1]}")
    
    # Load tree from config
    tree = TSKFuzzyTree.load_from_file(config_file)
    
    # Get initial parameters
    params = tree.get_all_parameters()
    n_params = sum(p.size for p in params)
    print(f"Tree loaded: {len(tree.nodes)} nodes, {n_params} parameters")
    
    # Setup optimizer
    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(params)
    
    # JIT-compiled update function
    @jax.jit
    def _apply_updates(params, opt_state, grads):
        updates, opt_state = optimizer.update(grads, opt_state)
        params = jax.tree_util.tree_map(lambda p, u: p + u, params, updates)
        return params, opt_state
    
    # Training loop
    print(f"\nTraining for {epochs} epochs...\n")
    
    for epoch in range(1, epochs + 1):
        # Mini-batch training
        epoch_losses = []
        for i in range(0, len(X_train), batch_size):
            x_batch = X_train[i:i+batch_size]
            y_batch = y_train[i:i+batch_size]
            
            # Set parameters and compute gradient
            tree.set_all_parameters(params)
            
            def loss_fn(p):
                tree.set_all_parameters(p)
                return build_batch_loss_fn(tree, x_batch, y_batch)
            
            loss, grads = jax.value_and_grad(loss_fn)(params)
            epoch_losses.append(float(loss))
            
            # Update parameters
            params, opt_state = _apply_updates(params, opt_state, grads)
        
        train_mse = np.mean(epoch_losses)
        
        # Validation
        tree.set_all_parameters(params)
        val_mse = evaluate_dataset(tree, X_val, y_val, batch_size=128)
        
        # Denormalize RMSE for interpretation
        val_rmse_mpa = np.sqrt(val_mse) * (y_scaler.data_max_ - y_scaler.data_min_)
        
        # Compute R² on validation
        y_pred = np.array([float(tree.forward(x.reshape(1, -1))) for x in X_val])
        ss_res = np.sum((y_val - y_pred) ** 2)
        ss_tot = np.sum((y_val - np.mean(y_val)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
        
        if epoch % max(1, epochs // 10) == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d} | train_mse(norm)={train_mse:.5f} | "
                f"val_mse(norm)={val_mse:.5f} | val_rmse(MPa)={val_rmse_mpa:.3f} | val_r2={r2:.3f}"
            )
    
    print("\nTraining complete!")
    print(f"Final validation MSE (normalized): {val_mse:.5f}")
    print(f"Final validation RMSE (MPa): {val_rmse_mpa:.3f}")
    print(f"Final validation R²: {r2:.3f}")
    
    return tree, params


def main():
    parser = argparse.ArgumentParser(
        description="Train a fuzzy tree from a config file."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.json",
        help="Path to config file (default: config.json)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100)",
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
    
    # Train
    tree, params = train_config_fis(
        config_file=args.config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
