# TSK Fuzzy Tree System - JAX Implementation

A complete, production-ready library for **hierarchical Takagi-Sugeno-Kang (TSK) fuzzy inference trees** built on JAX with automatic differentiation support for gradient-based parameter optimization.

## Key Features

✅ **Hierarchical Architecture**: Build multi-layer fuzzy trees with arbitrary depth and connectivity  
✅ **Full Rule Bases**: Automatic cartesian product rule generation (no sparse designs)  
✅ **Differentiability**: All operations JAX-compatible for automatic differentiation  
✅ **Flexible Inputs**: Raw sensors or intermediate node outputs as inputs  
✅ **Gradient Optimization**: Use any optax optimizer (Adam, SGD, RMSProp, etc.)  
✅ **Serialization**: Save/load configurations and trained parameters  
✅ **Well-Tested**: 14+ unit tests covering all components  

## Installation

```bash
# Requirements already in place from FuzzyEvolve
pip install jax jaxlib optax numpy pytest
```

## Quick Start

### Example 1: Create and Evaluate a Tree

```python
from fuzzy_tree import TSKFuzzyTree
import jax.numpy as jnp

# Define tree structure
config = {
    "tree_id": "my_first_tree",
    "nodes": [
        {
            "node_id": "root",
            "layer": 0,
            "tsk_config": {"order": 1},  # 1 = linear TSK
            "input_mapping": [
                {"source": "sensor_a", "num_mf": 3},
                {"source": "sensor_b", "num_mf": 2}
            ],
            "rule_base_meta": {"total_rules": 6}  # 3 × 2
        }
    ]
}

# Create tree
tree = TSKFuzzyTree(config)

# Prepare inputs
raw_inputs = {
    "sensor_a": jnp.array(0.5),
    "sensor_b": jnp.array(-0.3)
}

# Forward pass
outputs = tree.forward(raw_inputs)
root_output = tree.get_root_output(outputs)
print(f"Output: {root_output}")
```

### Example 2: Hierarchical Tree (Multi-Layer)

```python
config = {
    "tree_id": "hierarchical_tsk",
    "nodes": [
        # Layer 0: Two parallel fuzzy subsystems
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

raw_inputs = {
    "sensor_a": jnp.array(0.5),
    "sensor_b": jnp.array(-0.3),
    "sensor_c": jnp.array(0.2),
    "sensor_d": jnp.array(0.8)
}

outputs = tree.forward(raw_inputs)
```

### Example 3: Compute Gradients

```python
import jax

def custom_loss(params):
    tree.set_all_parameters(params)
    outputs = tree.forward(raw_inputs)
    predictions = tree.get_root_output(outputs)
    target = jnp.array(1.5)
    return jnp.square(predictions - target)

params = tree.get_all_parameters()
loss, gradients = jax.value_and_grad(custom_loss)(params)

print(f"Loss: {loss}")
for node_id in gradients["consequent_params"]:
    grad_norm = jnp.linalg.norm(gradients["consequent_params"][node_id])
    print(f"  {node_id} consequent gradient norm: {grad_norm}")
```

## Tree Configuration Format

Trees are completely defined by a JSON-like dictionary:

```python
{
    "tree_id": "hierarchical_tsk_v2",
    "nodes": [
        {
            "node_id": "unique_node_identifier",
            "layer": 0,  # 0 for raw inputs, 1+ for higher levels
            "tsk_config": {
                "order": 1  # 0 for constant, 1 for linear
            },
            "input_mapping": [
                {
                    "source": "raw_input_or_node_id",
                    "num_mf": 3  # Number of membership functions
                },
                ...
            ],
            "rule_base_meta": {
                "total_rules": 6  # Must equal ∏(num_mf)
            }
        },
        ...
    ]
}
```

### Configuration Details

- **Layers**: Organize nodes into layers (0 = raw inputs, 1+ = intermediate/output)
- **TSK Order**:
  - Order 0: Constant consequents (faster, less expressive)
  - Order 1: Linear consequents (full Takagi-Sugeno)
- **Input Mapping**: Each node can connect to raw inputs or outputs of previous layer nodes
- **Rule Base**: Full cartesian product (no pruning or sparse designs)

## Architecture

### Components

1. **membership.py** - Gaussian, Triangular, Trapezoidal membership functions
2. **tsk_core.py** - Single TSK fuzzy system with rule evaluation
3. **tree.py** - Hierarchical tree with multi-layer support
4. **utils.py** - Optimization, training, and utility functions

### Forward Pass Algorithm

1. **Sort nodes by layer** (topological order)
2. **For each layer**:
   - Gather inputs from raw_inputs or upstream nodes
   - Evaluate membership functions for all inputs
   - Compute rule firing strengths (cartesian product with T-norm)
   - Normalize strengths
   - Compute weighted consequent outputs

## API Reference

### TSKFuzzyTree

Main class for hierarchical fuzzy inference.

```python
tree = TSKFuzzyTree(config: Dict)
outputs = tree.forward(raw_inputs: Dict[str, ndarray]) -> Dict[str, ndarray]
root_output = tree.get_root_output(node_outputs: Dict) -> ndarray
params = tree.get_all_parameters() -> Dict
tree.set_all_parameters(params: Dict)
tree.save_to_file(filepath: str)
loaded_tree = TSKFuzzyTree.load_from_file(filepath: str)
```

### TSKFuzzySystem

Single TSK node (used internally).

```python
tsk = TSKFuzzySystem(input_mappings: List[Dict], order: int = 1)
output, strengths = tsk.forward(inputs: ndarray, consequent_matrix: ndarray)
```

### TreeOptimizer

Low-level optimizer for advanced use cases.

```python
optimizer = TreeOptimizer(tree, learning_rate=0.001)
loss, params = optimizer.step(loss_fn, batch_data)
```

### Membership Functions

```python
from fuzzy_tree import GaussianMF, TriangularMF, TrapezoidalMF

GaussianMF.evaluate(x, center, width)
centers, widths = GaussianMF.initialize(num_features, num_mfs_per_feature)
```

### Loss Functions

```python
from fuzzy_tree import mean_squared_error, mean_absolute_error

mse = mean_squared_error(predictions, targets)
mae = mean_absolute_error(predictions, targets)
```

## Examples

Run the interactive examples:

```bash
python example_tsk_tree.py
```

Examples included:
1. Simple tree creation and evaluation
2. Hierarchical multi-layer trees
3. Advanced 3-layer tree
4. Gradient computation

## Testing

Run all tests:

```bash
pytest test_fuzzy_tree.py -v
```

Tests cover:
- ✅ Membership functions (Gaussian symmetry, evaluation)
- ✅ TSK system core (rule generation, forward pass)
- ✅ Tree structure (creation, hierarchies, parameters)
- ✅ Optimization (loss functions, gradient flow)
- ✅ Integration (end-to-end training steps)

## Performance Considerations

### Time Complexity
- **Forward pass**: O(R × output_dim) where R = total rules
- **Gradient computation**: ~5-10x forward pass cost
- **Parameter update**: O(R × output_dim)

### Memory Complexity
- O(R × output_dim) for consequent matrices
- O(num_inputs × max_mfs) for MF parameters per node

### Optimization Tips
1. **Reduce MF count**: Fewer MFs per input = fewer rules
2. **Share MF parameters**: Use same MFs across nodes if possible
3. **Gradient clipping**: Use optax.clip() for stability
4. **Learning rate schedule**: Decay learning rate over time

## Design Decisions

### Full Rule Base (No Pruning)
- **Decision**: Cartesian product of all MF combinations
- **Rationale**: Automatic, interpretable, no manual rule design needed
- **Trade-off**: More rules = higher computation, but simpler code

### Differentiable Operations
- **Decision**: All operations use JAX primitives
- **Rationale**: Enables automatic differentiation for gradient-based optimization
- **Consequence**: Can use with any optimizer (Adam, SGD, etc.)

### Hierarchical Processing
- **Decision**: DAG-based multi-layer structure
- **Rationale**: Enables feature extraction and complex nonlinear mappings
- **Flexibility**: Arbitrary depth, connectivity patterns possible

## Limitations & Future Work

### Current Limitations
1. Single-sample forward passes (batch processing via vmap needed)
2. No automatic rule pruning
3. Limited membership function types
4. No GPU acceleration configured (JAX supports it)

### Future Enhancements
1. Vectorized batch processing with vmap
2. Automatic rule pruning algorithms
3. More MF types (sigmoid, polynomial, RBF)
4. GPU/TPU acceleration setup
5. SHAP-based interpretability analysis

## References

- **Takagi, T., & Sugeno, M.** (1985). "Fuzzy identification of systems and its applications to modeling and control"
- **JAX**: [https://github.com/google/jax](https://github.com/google/jax)
- **Optax**: [https://github.com/deepmind/optax](https://github.com/deepmind/optax)
- **Fuzzy Systems**: Jang, Sun & Mizutani (1997). "Neuro-Fuzzy and Soft Computing"

## License

See LICENSE file

## Authors

FuzzyEvolve Project - TSK Fuzzy Tree System Implementation

---

**Status**: Production-ready for single-sample inference and gradient computation. Batch processing support coming soon.
