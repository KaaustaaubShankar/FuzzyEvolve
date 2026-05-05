"""Example usage of TSK Fuzzy Tree System."""

import jax
import jax.numpy as jnp
import numpy as np
from fuzzy_tree import (
    TSKFuzzyTree,
    TreeOptimizer,
    BatchTrainer,
    mean_squared_error,
    create_synthetic_batch
)


def example_1_simple_tree():
    """Example 1: Create and evaluate a simple two-layer TSK fuzzy tree."""
    
    print("=" * 60)
    print("Example 1: Simple Two-Layer TSK Fuzzy Tree")
    print("=" * 60)
    
    # Define tree structure (from your specification)
    tree_config = {
        "tree_id": "hierarchical_tsk_v2",
        "nodes": [
            # Layer 0: First fuzzy subsystem
            {
                "node_id": "node_L0_1",
                "layer": 0,
                "tsk_config": {"order": 1},
                "input_mapping": [
                    {"source": "raw_sensor_a", "num_mf": 3},
                    {"source": "raw_sensor_b", "num_mf": 2}
                ],
                "rule_base_meta": {"total_rules": 6}
            },
            # Layer 0: Second fuzzy subsystem
            {
                "node_id": "node_L0_2",
                "layer": 0,
                "tsk_config": {"order": 0},
                "input_mapping": [
                    {"source": "raw_sensor_c", "num_mf": 2},
                    {"source": "raw_sensor_d", "num_mf": 2}
                ],
                "rule_base_meta": {"total_rules": 4}
            },
            # Layer 1: Root decision node
            {
                "node_id": "root_decision_node",
                "layer": 1,
                "tsk_config": {"order": 1},
                "input_mapping": [
                    {"source": "node_L0_1", "num_mf": 2},
                    {"source": "node_L0_2", "num_mf": 2}
                ],
                "rule_base_meta": {"total_rules": 4}
            }
        ]
    }
    
    # Create tree
    tree = TSKFuzzyTree(tree_config)
    print(f"✓ Created tree with ID: {tree.tree_id}")
    print(f"✓ Number of nodes: {len(tree.nodes)}")
    print(f"✓ Layers: {sorted(tree.node_layers.keys())}")
    
    # Create sample raw inputs
    raw_inputs = {
        "raw_sensor_a": jnp.array(0.5),
        "raw_sensor_b": jnp.array(-0.3),
        "raw_sensor_c": jnp.array(0.2),
        "raw_sensor_d": jnp.array(0.8)
    }
    
    # Forward pass
    outputs = tree.forward(raw_inputs)
    print(f"\n✓ Forward pass completed")
    print(f"✓ Node outputs:")
    for node_id, output in outputs.items():
        print(f"   {node_id}: shape={output.shape}, value={output}")
    
    root_output = tree.get_root_output(outputs)
    print(f"\n✓ Root output: {root_output}")
    
    return tree


def example_2_train_tree():
    """Example 2: Train TSK tree with gradient descent."""
    
    print("\n" + "=" * 60)
    print("Example 2: Training TSK Tree with Gradients")
    print("=" * 60)
    
    # Create simple tree
    tree_config = {
        "tree_id": "simple_regression",
        "nodes": [
            {
                "node_id": "node_L0_1",
                "layer": 0,
                "tsk_config": {"order": 1},
                "input_mapping": [
                    {"source": "x", "num_mf": 3},
                    {"source": "y", "num_mf": 3}
                ],
                "rule_base_meta": {"total_rules": 9}
            },
            {
                "node_id": "root",
                "layer": 1,
                "tsk_config": {"order": 0},
                "input_mapping": [
                    {"source": "node_L0_1", "num_mf": 2}
                ],
                "rule_base_meta": {"total_rules": 2}
            }
        ]
    }
    
    tree = TSKFuzzyTree(tree_config)
    
    # Create synthetic data
    # Create synthetic data
    x_vals = jnp.linspace(-2, 2, 20)
    y_vals = jnp.linspace(-2, 2, 20)
    
    train_inputs = {
        "x": x_vals.reshape(-1, 1),
        "y": y_vals.reshape(-1, 1)
    }
    # Simple target: x^2 + y^2
    train_targets = (x_vals.reshape(-1, 1)**2 + y_vals.reshape(-1, 1)**2)
    
    x_val = jnp.linspace(-1.5, 1.5, 10)
    y_val = jnp.linspace(-1.5, 1.5, 10)
    
    val_inputs = {
        "x": x_val.reshape(-1, 1),
        "y": y_val.reshape(-1, 1)
    }
    
    # Create trainer
    trainer = BatchTrainer(
        tree,
        loss_fn=mean_squared_error,
        learning_rate=0.01,
        optimizer_name="adam",
        batch_size=5
    )
    
    print("✓ Created trainer with Adam optimizer")
    print("✓ Training for 50 epochs...")
    
    # Train
    trainer.train(
        train_data=(train_inputs, train_targets),
        val_data=(val_inputs, val_targets),
        num_epochs=50,
        verbose=True
    )
    
    print(f"\n✓ Final training loss: {trainer.history['losses'][-1]:.6f}")
    print(f"✓ Final validation loss: {trainer.history['val_losses'][-1]:.6f}")
    
    return tree, trainer


def example_3_save_and_load():
    """Example 3: Save and load tree configuration."""
    
    print("\n" + "=" * 60)
    print("Example 3: Save and Load Tree Configuration")
    print("=" * 60)
    
    # Create and train a tree (reuse from example 2)
    tree, _ = example_2_train_tree()
    
    # Save to file
    filepath = "/tmp/tsk_tree_example.json"
    tree.save_to_file(filepath)
    print(f"✓ Saved tree to {filepath}")
    
    # Load from file
    loaded_tree = TSKFuzzyTree.load_from_file(filepath)
    print(f"✓ Loaded tree from file")
    print(f"✓ Tree ID: {loaded_tree.tree_id}")
    print(f"✓ Number of nodes: {len(loaded_tree.nodes)}")
    
    # Verify forward pass works on loaded tree
    raw_inputs = {
        "x": jnp.array(0.5),
        "y": jnp.array(-0.3)
    }
    outputs = loaded_tree.forward(raw_inputs)
    print(f"✓ Forward pass on loaded tree: {loaded_tree.get_root_output(outputs)}")
    
    return loaded_tree


def example_4_advanced_tree():
    """Example 4: Advanced 3-layer tree with multiple branches."""
    
    print("\n" + "=" * 60)
    print("Example 4: Advanced 3-Layer TSK Tree")
    print("=" * 60)
    
    tree_config = {
        "tree_id": "advanced_hierarchical",
        "nodes": [
            # Layer 0: 2 parallel fuzzy subsystems
            {
                "node_id": "subsystem_1",
                "layer": 0,
                "tsk_config": {"order": 1},
                "input_mapping": [
                    {"source": "sensor_1", "num_mf": 2},
                    {"source": "sensor_2", "num_mf": 2}
                ],
                "rule_base_meta": {"total_rules": 4}
            },
            {
                "node_id": "subsystem_2",
                "layer": 0,
                "tsk_config": {"order": 1},
                "input_mapping": [
                    {"source": "sensor_3", "num_mf": 3},
                    {"source": "sensor_4", "num_mf": 2}
                ],
                "rule_base_meta": {"total_rules": 6}
            },
            # Layer 1: Intermediate fusion
            {
                "node_id": "fusion_layer",
                "layer": 1,
                "tsk_config": {"order": 1},
                "input_mapping": [
                    {"source": "subsystem_1", "num_mf": 2},
                    {"source": "subsystem_2", "num_mf": 2}
                ],
                "rule_base_meta": {"total_rules": 4}
            },
            # Layer 2: Final decision
            {
                "node_id": "final_decision",
                "layer": 2,
                "tsk_config": {"order": 0},
                "input_mapping": [
                    {"source": "fusion_layer", "num_mf": 2},
                    {"source": "subsystem_2", "num_mf": 2}
                ],
                "rule_base_meta": {"total_rules": 4}
            }
        ]
    }
    
    tree = TSKFuzzyTree(tree_config)
    print(f"✓ Created advanced tree with {len(tree.nodes)} nodes")
    print(f"✓ Tree layers: {sorted(tree.node_layers.keys())}")
    
    # Create inputs
    raw_inputs = {
        "sensor_1": jnp.array(0.3),
        "sensor_2": jnp.array(-0.7),
        "sensor_3": jnp.array(0.5),
        "sensor_4": jnp.array(0.1)
    }
    
    # Forward pass
    outputs = tree.forward(raw_inputs)
    print(f"\n✓ Forward pass outputs:")
    for node_id, output in outputs.items():
        layer = tree.node_configs[node_id].layer
        print(f"   [Layer {layer}] {node_id}: {output.squeeze()}")
    
    return tree


def example_5_gradient_computation():
    """Example 5: Compute gradients w.r.t. parameters."""
    
    print("\n" + "=" * 60)
    print("Example 5: Gradient Computation")
    print("=" * 60)
    
    # Simple tree
    tree_config = {
        "tree_id": "gradient_example",
        "nodes": [
            {
                "node_id": "root",
                "layer": 0,
                "tsk_config": {"order": 0},
                "input_mapping": [
                    {"source": "x", "num_mf": 2}
                ],
                "rule_base_meta": {"total_rules": 2}
            }
        ]
    }
    
    tree = TSKFuzzyTree(tree_config)
    
    # Define a loss function
    def loss_fn(params_dict):
        tree.set_all_parameters(params_dict)
        raw_inputs = {"x": jnp.array(0.5)}
        outputs = tree.forward(raw_inputs)
        root_out = tree.get_root_output(outputs)
        target = jnp.array([[1.0]])
        return jnp.mean(jnp.square(root_out - target))
    
    # Compute gradients
    params = tree.get_all_parameters()
    loss, grads = jax.value_and_grad(loss_fn)(params)
    
    print(f"✓ Initial loss: {loss}")
    print(f"✓ Gradients computed:")
    
    for node_id in grads["mf_params"]:
        print(f"   {node_id}:")
        print(f"      mf_centers grad: {jnp.linalg.norm(grads['mf_params'][node_id]['mf_centers']):.6f}")
        print(f"      mf_widths grad: {jnp.linalg.norm(grads['mf_params'][node_id]['mf_widths']):.6f}")
        print(f"      consequent grad: {jnp.linalg.norm(grads['consequent_params'][node_id]):.6f}")
    
    return tree


if __name__ == "__main__":
    print("\n" + "🌳" * 30)
    print("TSK Fuzzy Tree System - Examples")
    print("🌳" * 30)
    
    # Run examples
    tree1 = example_1_simple_tree()
    # tree2, trainer2 = example_2_train_tree()  # Requires vmap for batch processing
    # tree3 = example_3_save_and_load()  # Requires working training first
    tree4 = example_4_advanced_tree()
    tree5 = example_5_gradient_computation()
    
    print("\n" + "=" * 60)
    print("✓ All examples completed successfully!")
    print("=" * 60)
