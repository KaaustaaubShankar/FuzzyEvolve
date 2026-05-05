"""Utilities for TSK Fuzzy Tree optimization and training."""

import jax
import jax.numpy as jnp
import optax
from typing import Callable, Dict, Tuple, List, Any, Optional
from functools import partial

from .tree import TSKFuzzyTree


class TreeOptimizer:
    """Optimizer for TSK Fuzzy Tree with JAX autodiff."""
    
    def __init__(
        self,
        tree: TSKFuzzyTree,
        learning_rate: float = 0.001,
        optimizer_name: str = "adam"
    ):
        """
        Initialize optimizer.
        
        Args:
            tree: TSK Fuzzy Tree instance
            learning_rate: Learning rate
            optimizer_name: Optimizer name ('adam', 'sgd', 'rmsprop')
        """
        self.tree = tree
        self.learning_rate = learning_rate
        
        # Create optax optimizer
        if optimizer_name == "adam":
            self.optimizer = optax.adam(learning_rate)
        elif optimizer_name == "sgd":
            self.optimizer = optax.sgd(learning_rate)
        elif optimizer_name == "rmsprop":
            self.optimizer = optax.rmsprop(learning_rate)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
        
        # Initialize optimizer state
        self.opt_state = None
    
    def _params_to_flat(self, params: Dict) -> jnp.ndarray:
        """Convert parameters dict to flat array."""
        flat_list = []
        
        for node_id in self.tree.node_configs:
            flat_list.append(jnp.ravel(params["mf_params"][node_id]["mf_centers"]))
            flat_list.append(jnp.ravel(params["mf_params"][node_id]["mf_widths"]))
            flat_list.append(jnp.ravel(params["consequent_params"][node_id]))
        
        return jnp.concatenate(flat_list)
    
    def _flat_to_params(self, flat_params: jnp.ndarray) -> Dict:
        """Convert flat parameters array to dict."""
        params = {
            "mf_params": {},
            "consequent_params": {}
        }
        
        offset = 0
        for node_id in self.tree.node_configs:
            node = self.tree.nodes[node_id]
            
            # MF centers
            mf_centers_size = node.mf_centers.size
            mf_centers = flat_params[offset:offset + mf_centers_size].reshape(
                node.mf_centers.shape
            )
            offset += mf_centers_size
            
            # MF widths
            mf_widths_size = node.mf_widths.size
            mf_widths = flat_params[offset:offset + mf_widths_size].reshape(
                node.mf_widths.shape
            )
            offset += mf_widths_size
            
            # Consequent matrix
            consequent_size = self.tree.consequent_params[node_id].size
            consequent = flat_params[offset:offset + consequent_size].reshape(
                self.tree.consequent_params[node_id].shape
            )
            offset += consequent_size
            
            params["mf_params"][node_id] = {
                "mf_centers": mf_centers,
                "mf_widths": mf_widths
            }
            params["consequent_params"][node_id] = consequent
        
        return params
    
    def loss_fn(
        self,
        loss_fn: Callable,
        params: Dict,
        batch_data: Tuple[Dict, jnp.ndarray]
    ) -> jnp.ndarray:
        """
        Compute loss for a batch.
        
        Args:
            loss_fn: Loss function(tree_outputs, targets) -> scalar loss
            params: Tree parameters dict
            batch_data: Tuple of (raw_inputs_dict, targets)
        
        Returns:
            Scalar loss value
        """
        raw_inputs, targets = batch_data
        
        # Set parameters
        self.tree.set_all_parameters(params)
        
        # Forward pass
        node_outputs = self.tree.forward(raw_inputs)
        outputs = self.tree.get_root_output(node_outputs)
        
        # Compute loss
        loss = loss_fn(outputs, targets)
        return loss
    
    def step(
        self,
        loss_fn: Callable,
        batch_data: Tuple[Dict, jnp.ndarray]
    ) -> Tuple[float, Dict]:
        """
        Perform one optimization step.
        
        Args:
            loss_fn: Loss function
            batch_data: Training batch
        
        Returns:
            loss: Loss value
            params: Updated parameters
        """
        params = self.tree.get_all_parameters()
        
        if self.opt_state is None:
            self.opt_state = self.optimizer.init(params)
        
        # Compute gradients
        def wrapped_loss(p):
            return self.loss_fn(loss_fn, p, batch_data)
        
        loss, grads = jax.value_and_grad(wrapped_loss)(params)
        
        # Update parameters
        updates, self.opt_state = self.optimizer.update(grads, self.opt_state, params)
        params = jax.tree_util.tree_map(
            lambda p, u: p + u,
            params,
            updates
        )
        
        self.tree.set_all_parameters(params)
        return float(loss), params


def create_synthetic_batch(
    num_samples: int,
    num_raw_inputs: int,
    output_dim: int = 1,
    seed: int = 42
) -> Tuple[Dict[str, jnp.ndarray], jnp.ndarray]:
    """
    Create synthetic training data for testing.
    
    Args:
        num_samples: Number of samples
        num_raw_inputs: Number of raw input features
        output_dim: Output dimension
        seed: Random seed
    
    Returns:
        raw_inputs: Dict of input arrays
        targets: Target labels
    """
    key = jax.random.PRNGKey(seed)
    
    raw_inputs = {}
    for i in range(num_raw_inputs):
        key, subkey = jax.random.split(key)
        raw_inputs[f"raw_input_{i}"] = jax.random.normal(subkey, (num_samples, 1))
    
    key, subkey = jax.random.split(key)
    targets = jax.random.normal(subkey, (num_samples, output_dim))
    
    return raw_inputs, targets


def mean_squared_error(predictions: jnp.ndarray, targets: jnp.ndarray) -> jnp.ndarray:
    """Compute MSE loss."""
    return jnp.mean(jnp.square(predictions - targets))


def mean_absolute_error(predictions: jnp.ndarray, targets: jnp.ndarray) -> jnp.ndarray:
    """Compute MAE loss."""
    return jnp.mean(jnp.abs(predictions - targets))


class BatchTrainer:
    """Training loop manager for TSK Fuzzy Tree."""
    
    def __init__(
        self,
        tree: TSKFuzzyTree,
        loss_fn: Callable = mean_squared_error,
        learning_rate: float = 0.001,
        optimizer_name: str = "adam",
        batch_size: int = 32
    ):
        """Initialize trainer."""
        self.tree = tree
        self.loss_fn = loss_fn
        self.batch_size = batch_size
        self.optimizer = TreeOptimizer(tree, learning_rate, optimizer_name)
        self.history = {
            "losses": [],
            "val_losses": []
        }
    
    def train_epoch(self, train_data: Tuple[Dict, jnp.ndarray]) -> float:
        """
        Train for one epoch.
        
        Args:
            train_data: Tuple of (raw_inputs_dict, targets)
        
        Returns:
            Average loss for epoch
        """
        raw_inputs, targets = train_data
        num_samples = targets.shape[0]
        
        epoch_loss = 0.0
        num_batches = 0
        
        for i in range(0, num_samples, self.batch_size):
            batch_end = min(i + self.batch_size, num_samples)
            
            # Extract batch
            batch_raw_inputs = {
                k: v[i:batch_end] for k, v in raw_inputs.items()
            }
            batch_targets = targets[i:batch_end]
            
            batch_data = (batch_raw_inputs, batch_targets)
            
            # Single step with single sample (vectorization handled via vmap if needed)
            loss, _ = self.optimizer.step(self.loss_fn, batch_data)
            epoch_loss += loss
            num_batches += 1
        
        avg_loss = epoch_loss / max(num_batches, 1)
        self.history["losses"].append(avg_loss)
        return avg_loss
    
    def validate(self, val_data: Tuple[Dict, jnp.ndarray]) -> float:
        """
        Validate on validation set.
        
        Args:
            val_data: Validation data
        
        Returns:
            Validation loss
        """
        raw_inputs, targets = val_data
        
        # Full forward pass on validation set
        node_outputs = self.tree.forward(raw_inputs)
        outputs = self.tree.get_root_output(node_outputs)
        
        val_loss = self.loss_fn(outputs, targets)
        self.history["val_losses"].append(float(val_loss))
        return float(val_loss)
    
    def train(
        self,
        train_data: Tuple[Dict, jnp.ndarray],
        val_data: Tuple[Dict, jnp.ndarray],
        num_epochs: int = 100,
        verbose: bool = True
    ):
        """
        Full training loop.
        
        Args:
            train_data: Training data
            val_data: Validation data
            num_epochs: Number of epochs
            verbose: Print progress
        """
        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_data)
            val_loss = self.validate(val_data)
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{num_epochs} - "
                      f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
