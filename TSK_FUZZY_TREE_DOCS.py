"""Comprehensive documentation for TSK Fuzzy Tree System."""

TSK_FUZZY_TREE_DOCUMENTATION = """
# TSK Fuzzy Tree System - JAX-Based Hierarchical Fuzzy Inference

A powerful JAX-based library for building, training, and optimizing hierarchical Takagi-Sugeno-Kang (TSK) fuzzy tree systems with gradient-based parameter optimization.

## Features

- **Hierarchical TSK Fuzzy Systems**: Build multi-layer fuzzy inference trees with arbitrary depth
- **Full Rule Base**: Automatic cartesian product rule generation (no sparse rule bases)
- **JAX Integration**: Fully differentiable forward pass for automatic gradient computation
- **Gradient Optimization**: Use JAX autodiff with any optax optimizer (Adam, SGD, RMSProp, etc.)
- **Flexible Input Mapping**: Connect raw sensor inputs or intermediate node outputs as inputs to any node
- **Serialization**: Save/load tree configurations and trained parameters to/from JSON

## Architecture Overview

### Core Components

1. **Membership Functions** (`membership.py`)
   - Gaussian MF (differentiable Gaussian membership functions)
   - Triangular MF
   - Trapezoidal MF

2. **TSK Fuzzy System** (`tsk_core.py`)
   - Single-node TSK fuzzy inference engine
   - Automatic full rule base generation (cartesian product of MFs)
   - Order-0 (constant) and Order-1 (linear) TSK models
   - Configurable membership function parameters (centers, widths)

3. **Hierarchical Tree** (`tree.py`)
   - DAG-based tree structure with multiple layers
   - Automatic topological sorting for forward pass
   - Parameter management and persistence
   - JSON serialization/deserialization

4. **Optimization** (`utils.py`)
   - JAX-based gradient computation
   - TreeOptimizer for adaptive parameter updates
   - BatchTrainer with validation loop
   - Loss functions: MSE, MAE

## Tree Configuration Format

Trees are configured using a JSON-like dictionary structure:

```python
tree_config = {
    "tree_id": "my_hierarchical_tsk",
    "nodes": [
        {
            "node_id": "node_L0_1",
            "layer": 0,
            "tsk_config": {"order": 1},  # 0 for constant, 1 for linear
            "input_mapping": [
                {"source": "raw_sensor_a", "num_mf": 3},  # 3 membership functions
                {"source": "raw_sensor_b", "num_mf": 2}   # 2 membership functions
            ],
            "rule_base_meta": {"total_rules": 6}  # Auto-computed: 3 × 2 = 6
        },
        {
            "node_id": "root",
            "layer": 1,
            "tsk_config": {"order": 0},
            "input_mapping": [
                {"source": "node_L0_1", "num_mf": 2}  # Takes output from Layer 0
            ],
            "rule_base_meta": {"total_rules": 2}
        }
    ]
}
```

### Configuration Fields

- **node_id**: Unique identifier for the node
- **layer**: Layer index (0 = raw inputs, 1+ = higher levels)
- **tsk_config**: TSK configuration
  - **order**: 0 for constant (Sugeno-style) or 1 for linear (full Takagi-Sugeno)
- **input_mapping**: List of input sources
  - **source**: Name of raw input or ID of upstream node
  - **num_mf**: Number of membership functions for this input
- **rule_base_meta**: Metadata about rule base
  - **total_rules**: Should equal ∏(num_mf for each input)

## Quick Start

### 1. Basic Usage

```python
from fuzzy_tree import TSKFuzzyTree

# Define tree structure
config = {
    "tree_id": "my_first_tree",
    "nodes": [
        {
            "node_id": "root",
            "layer": 0,
            "tsk_config": {"order": 1},
            "input_mapping": [
                {"source": "x", "num_mf": 3},
                {"source": "y", "num_mf": 2}
            ],
            "rule_base_meta": {"total_rules": 6}
        }
    ]
}

# Create tree
tree = TSKFuzzyTree(config)

# Prepare inputs
raw_inputs = {
    "x": jnp.array(0.5),
    "y": jnp.array(-0.3)
}

# Forward pass
outputs = tree.forward(raw_inputs)
root_output = tree.get_root_output(outputs)
print(f"Output: {root_output}")
```

### 2. Training with Gradients

```python
from fuzzy_tree import TSKFuzzyTree, BatchTrainer, mean_squared_error

# Create tree
tree = TSKFuzzyTree(config)

# Prepare training data
train_inputs = {"x": x_train, "y": y_train}  # Shape: (N, ...)
train_targets = y_target  # Shape: (N, output_dim)

# Create trainer
trainer = BatchTrainer(
    tree,
    loss_fn=mean_squared_error,
    learning_rate=0.01,
    optimizer_name="adam",
    batch_size=32
)

# Train for epochs
val_inputs = {"x": x_val, "y": y_val}
val_targets = y_val_target

trainer.train(
    train_data=(train_inputs, train_targets),
    val_data=(val_inputs, val_targets),
    num_epochs=100,
    verbose=True
)

print(f"Final loss: {trainer.history['losses'][-1]}")
```

### 3. Hierarchical Trees

```python
# Layer 0: Two parallel subsystems
config = {
    "tree_id": "hierarchical_tsk_v2",
    "nodes": [
        {
            "node_id": "subsystem_1",
            "layer": 0,
            "tsk_config": {"order": 1},
            "input_mapping": [
                {"source": "sensor_a", "num_mf": 3},
                {"source": "sensor_b", "num_mf": 2}
            ],
            "rule_base_meta": {"total_rules": 6}
        },
        {
            "node_id": "subsystem_2",
            "layer": 0,
            "tsk_config": {"order": 0},
            "input_mapping": [
                {"source": "sensor_c", "num_mf": 2},
                {"source": "sensor_d", "num_mf": 2}
            ],
            "rule_base_meta": {"total_rules": 4}
        },
        # Layer 1: Combine outputs
        {
            "node_id": "root",
            "layer": 1,
            "tsk_config": {"order": 1},
            "input_mapping": [
                {"source": "subsystem_1", "num_mf": 2},
                {"source": "subsystem_2", "num_mf": 2}
            ],
            "rule_base_meta": {"total_rules": 4}
        }
    ]
}

tree = TSKFuzzyTree(config)

# Forward pass
raw_inputs = {
    "sensor_a": jnp.array(0.5),
    "sensor_b": jnp.array(-0.3),
    "sensor_c": jnp.array(0.2),
    "sensor_d": jnp.array(0.8)
}

outputs = tree.forward(raw_inputs)
```

### 4. Gradient Computation

```python
import jax

# Define loss function
def custom_loss(params):
    tree.set_all_parameters(params)
    outputs = tree.forward(raw_inputs)
    predictions = tree.get_root_output(outputs)
    return jnp.mean(jnp.square(predictions - targets))

# Compute gradients
params = tree.get_all_parameters()
loss, gradients = jax.value_and_grad(custom_loss)(params)

print(f"Loss: {loss}")
for node_id in gradients["consequent_params"]:
    grad_norm = jnp.linalg.norm(gradients["consequent_params"][node_id])
    print(f"  {node_id} consequent gradient norm: {grad_norm}")
```

### 5. Save and Load

```python
# Save trained tree
tree.save_to_file("my_tree.json")

# Load tree
loaded_tree = TSKFuzzyTree.load_from_file("my_tree.json")
```

## API Reference

### TSKFuzzyTree

Main tree class for hierarchical fuzzy inference.

**Methods:**
- `__init__(config: Dict)` - Initialize from config dict
- `forward(raw_inputs: Dict[str, ndarray], node_outputs: Dict = None) -> Dict`
  - Execute forward pass through entire tree
  - Returns dict of outputs for all nodes
- `get_root_output(node_outputs: Dict) -> ndarray` - Get final root output
- `get_all_parameters() -> Dict` - Get trainable parameters
- `set_all_parameters(params: Dict)` - Set trainable parameters
- `to_dict() -> Dict` - Convert to serializable dict
- `from_dict(config: Dict) -> TSKFuzzyTree` - Create from dict (class method)
- `save_to_file(filepath: str)` - Save to JSON
- `load_from_file(filepath: str) -> TSKFuzzyTree` - Load from JSON (class method)

### TSKFuzzySystem

Single TSK fuzzy inference engine (used internally by nodes).

**Methods:**
- `__init__(input_mappings: List[Dict], order: int = 1, mf_type: str = "gaussian")`
- `forward(inputs: ndarray, consequent_matrix: ndarray) -> Tuple[ndarray, ndarray]`
  - Returns: (output, rule_firing_strengths)
- `get_parameters() -> Dict` - Get MF parameters
- `set_parameters(params: Dict)` - Set MF parameters

### BatchTrainer

Training loop manager.

**Methods:**
- `__init__(tree, loss_fn, learning_rate, optimizer_name, batch_size)`
- `train_epoch(train_data) -> float` - Train for one epoch
- `validate(val_data) -> float` - Evaluate on validation set
- `train(train_data, val_data, num_epochs, verbose)` - Full training loop

**Attributes:**
- `history: Dict` - Training history (losses, val_losses)

### TreeOptimizer

Low-level optimizer for advanced use cases.

**Methods:**
- `__init__(tree, learning_rate, optimizer_name)`
- `step(loss_fn, batch_data) -> Tuple[float, Dict]` - Single optimization step
  - Returns: (loss_value, updated_parameters)

### Membership Functions

- `GaussianMF.evaluate(x, center, width) -> ndarray`
- `GaussianMF.initialize(num_features, num_mfs_per_feature) -> Tuple[ndarray, ndarray]`
- `TriangularMF.evaluate(x, a, b, c) -> ndarray`
- `TrapezoidalMF.evaluate(x, a, b, c, d) -> ndarray`

### Loss Functions

- `mean_squared_error(predictions, targets) -> scalar`
- `mean_absolute_error(predictions, targets) -> scalar`

## Internal Details

### Forward Pass Algorithm

1. **Layer ordering**: Sort nodes by layer index
2. **For each layer**:
   - For each node in layer:
     - Gather inputs from raw_inputs or upstream nodes
     - Compute membership degrees for all input MFs
     - Generate rule firing strengths via T-norm (product)
     - Normalize strengths
     - Compute weighted consequent outputs

### Rule Base Generation

For a node with inputs mapping to N₁, N₂, ..., Nₖ membership functions:
- Total rules = N₁ × N₂ × ... × Nₖ (full cartesian product)
- Each rule corresponds to a unique combination of active MFs
- Rules evaluated using product T-norm (multiplication)

### Gradient Flow

All operations are JAX-compatible:
- MF evaluation uses differentiable operations
- Rule strength normalization is differentiable
- Parameter updates computed via `jax.value_and_grad()`

## Performance Considerations

### Computational Complexity

- **Forward pass**: O(R × D) where R = total rules, D = output dimension
- **Gradient computation**: ~5-10x cost of forward pass
- **Memory**: O(R × D) for consequent matrix per node

### Optimization Tips

1. **Reduce rule count**: Use fewer MFs per input when possible
2. **Batch processing**: Use larger batch sizes for better JAX vectorization
3. **Gradient clipping**: Use optax.clip() for numerical stability
4. **Learning rate scheduling**: Reduce learning rate over time

## Examples

See `example_tsk_tree.py` for:
- Simple tree creation and evaluation
- Training with gradient descent
- Hierarchical tree design
- Save/load operations
- Gradient computation

Run examples:
```bash
python example_tsk_tree.py
```

## Testing

Run unit tests:
```bash
pytest test_fuzzy_tree.py -v
```

Tests cover:
- Membership functions
- TSK core functionality
- Tree creation and evaluation
- Optimization and gradients
- Integration scenarios

## Dependencies

- **jax** >= 0.4.0
- **jaxlib** >= 0.4.0
- **optax** >= 0.1.0
- **numpy** >= 1.21.0

## Installation

```bash
pip install jax jaxlib optax numpy
```

## References

- Takagi, T., & Sugeno, M. (1985). "Fuzzy identification of systems and its applications to modeling and control"
- JAX: Composable transformations of Python+NumPy programs: https://github.com/google/jax
- Optax: Composable gradient transformation tools: https://github.com/deepmind/optax

## License

See LICENSE file

## Author

FuzzyEvolve Project
"""

if __name__ == "__main__":
    print(TSK_FUZZY_TREE_DOCUMENTATION)
