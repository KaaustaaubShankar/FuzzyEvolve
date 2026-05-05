"""Unit tests for TSK Fuzzy Tree System."""

import pytest
import jax
import jax.numpy as jnp
import numpy as np
from fuzzy_tree import (
    TSKFuzzyTree,
    TSKFuzzySystem,
    GaussianMF,
    generate_full_rule_base,
    TreeOptimizer,
    mean_squared_error,
    mean_absolute_error
)


class TestMembershipFunctions:
    """Test membership functions."""
    
    def test_gaussian_mf_evaluate(self):
        """Test Gaussian MF evaluation."""
        x = jnp.array(0.0)
        center = jnp.array(0.0)
        width = jnp.array(1.0)
        
        result = GaussianMF.evaluate(x, center, width)
        assert jnp.allclose(result, 1.0), "Gaussian MF at center should be 1.0"
    
    def test_gaussian_mf_symmetry(self):
        """Test Gaussian MF symmetry."""
        center = jnp.array(0.0)
        width = jnp.array(1.0)
        
        result_pos = GaussianMF.evaluate(jnp.array(1.0), center, width)
        result_neg = GaussianMF.evaluate(jnp.array(-1.0), center, width)
        
        assert jnp.allclose(result_pos, result_neg), "Gaussian should be symmetric"
    
    def test_gaussian_mf_initialize(self):
        """Test Gaussian MF initialization."""
        centers, widths = GaussianMF.initialize(3, 2)
        
        assert centers.shape == (3, 2), f"Expected shape (3, 2), got {centers.shape}"
        assert widths.shape == (3, 2), f"Expected shape (3, 2), got {widths.shape}"


class TestTSKFuzzySystem:
    """Test TSK Fuzzy System core."""
    
    def test_tsk_system_creation(self):
        """Test TSK system creation."""
        input_mappings = [
            {"source": "x", "num_mf": 2},
            {"source": "y", "num_mf": 3}
        ]
        
        tsk = TSKFuzzySystem(input_mappings, order=1)
        
        assert tsk.num_inputs == 2
        assert tsk.num_mfs_per_input == [2, 3]
        assert tsk.num_rules == 6, "Full rule base should have 2*3=6 rules"
    
    def test_rule_firing_strengths(self):
        """Test rule firing strength computation."""
        input_mappings = [
            {"source": "x", "num_mf": 2},
            {"source": "y", "num_mf": 2}
        ]
        
        tsk = TSKFuzzySystem(input_mappings, order=1)
        inputs = jnp.array([0.0, 0.0])
        
        strengths = tsk._compute_rule_firing_strengths(inputs)
        
        assert strengths.shape == (4,), f"Expected 4 rules, got {strengths.shape}"
        assert jnp.all(strengths >= 0), "Firing strengths should be non-negative"
    
    def test_forward_pass(self):
        """Test forward pass through TSK system."""
        input_mappings = [
            {"source": "x", "num_mf": 2}
        ]
        
        tsk = TSKFuzzySystem(input_mappings, order=0)
        inputs = jnp.array([0.5])
        consequent_matrix = jnp.ones((2, 1))
        
        output, strengths = tsk.forward(inputs, consequent_matrix)
        
        assert output.shape == (1,), f"Expected output shape (1,), got {output.shape}"
        assert strengths.shape == (2,), f"Expected 2 rule strengths, got {strengths.shape}"


class TestTSKFuzzyTree:
    """Test TSK Fuzzy Tree."""
    
    def test_tree_creation(self):
        """Test tree creation from config."""
        config = {
            "tree_id": "test_tree",
            "nodes": [
                {
                    "node_id": "node_1",
                    "layer": 0,
                    "tsk_config": {"order": 0},
                    "input_mapping": [{"source": "x", "num_mf": 2}],
                    "rule_base_meta": {"total_rules": 2}
                }
            ]
        }
        
        tree = TSKFuzzyTree(config)
        
        assert tree.tree_id == "test_tree"
        assert len(tree.nodes) == 1
        assert "node_1" in tree.nodes
    
    def test_hierarchical_tree(self):
        """Test hierarchical tree with multiple layers."""
        config = {
            "tree_id": "hierarchical",
            "nodes": [
                {
                    "node_id": "layer0_node1",
                    "layer": 0,
                    "tsk_config": {"order": 1},
                    "input_mapping": [
                        {"source": "x", "num_mf": 2},
                        {"source": "y", "num_mf": 2}
                    ],
                    "rule_base_meta": {"total_rules": 4}
                },
                {
                    "node_id": "layer1_root",
                    "layer": 1,
                    "tsk_config": {"order": 0},
                    "input_mapping": [{"source": "layer0_node1", "num_mf": 2}],
                    "rule_base_meta": {"total_rules": 2}
                }
            ]
        }
        
        tree = TSKFuzzyTree(config)
        
        # Test forward pass
        raw_inputs = {"x": jnp.array(0.3), "y": jnp.array(-0.5)}
        outputs = tree.forward(raw_inputs)
        
        assert "layer0_node1" in outputs
        assert "layer1_root" in outputs
        
        root_output = tree.get_root_output(outputs)
        assert root_output is not None
    
    def test_parameter_persistence(self):
        """Test that parameters can be saved and loaded."""
        config = {
            "tree_id": "param_test",
            "nodes": [
                {
                    "node_id": "node_1",
                    "layer": 0,
                    "tsk_config": {"order": 0},
                    "input_mapping": [{"source": "x", "num_mf": 2}],
                    "rule_base_meta": {"total_rules": 2}
                }
            ]
        }
        
        tree = TSKFuzzyTree(config)
        
        # Get parameters
        params = tree.get_all_parameters()
        
        # Modify tree
        tree.consequent_params["node_1"] = tree.consequent_params["node_1"] * 2
        
        # Restore parameters
        tree.set_all_parameters(params)
        
        # Check restoration
        params2 = tree.get_all_parameters()
        assert jnp.allclose(
            params["consequent_params"]["node_1"],
            params2["consequent_params"]["node_1"]
        )


class TestOptimization:
    """Test optimization utilities."""
    
    def test_mse_loss(self):
        """Test MSE loss computation."""
        pred = jnp.array([[1.0], [2.0], [3.0]])
        target = jnp.array([[1.0], [2.0], [3.0]])
        
        loss = mean_squared_error(pred, target)
        assert jnp.allclose(loss, 0.0), "MSE should be 0 for perfect predictions"
    
    def test_mae_loss(self):
        """Test MAE loss computation."""
        pred = jnp.array([[1.0], [2.0], [3.0]])
        target = jnp.array([[2.0], [3.0], [4.0]])
        
        loss = mean_absolute_error(pred, target)
        expected = jnp.mean(jnp.array([1.0, 1.0, 1.0]))
        assert jnp.allclose(loss, expected)
    
    def test_tree_optimizer_creation(self):
        """Test TreeOptimizer creation."""
        config = {
            "tree_id": "opt_test",
            "nodes": [
                {
                    "node_id": "node_1",
                    "layer": 0,
                    "tsk_config": {"order": 0},
                    "input_mapping": [{"source": "x", "num_mf": 2}],
                    "rule_base_meta": {"total_rules": 2}
                }
            ]
        }
        
        tree = TSKFuzzyTree(config)
        optimizer = TreeOptimizer(tree, learning_rate=0.001)
        
        assert optimizer.learning_rate == 0.001
        assert optimizer.tree is tree


class TestGradients:
    """Test gradient computation."""
    
    def test_gradient_flow(self):
        """Test that gradients flow through the tree."""
        config = {
            "tree_id": "grad_test",
            "nodes": [
                {
                    "node_id": "node_1",
                    "layer": 0,
                    "tsk_config": {"order": 0},
                    "input_mapping": [{"source": "x", "num_mf": 2}],
                    "rule_base_meta": {"total_rules": 2}
                }
            ]
        }
        
        tree = TSKFuzzyTree(config)
        
        def loss_fn(params):
            tree.set_all_parameters(params)
            outputs = tree.forward({"x": jnp.array(0.5)})
            root_out = tree.get_root_output(outputs)
            target = jnp.array([[1.0]])
            return jnp.mean(jnp.square(root_out - target))
        
        params = tree.get_all_parameters()
        loss, grads = jax.value_and_grad(loss_fn)(params)
        
        # Check that gradients exist
        assert grads is not None
        assert "mf_params" in grads
        assert "consequent_params" in grads
        
        # Check that at least some gradients are non-zero
        has_nonzero_grad = False
        for node_id in grads["consequent_params"]:
            if jnp.any(grads["consequent_params"][node_id] != 0):
                has_nonzero_grad = True
        
        assert has_nonzero_grad, "Some gradients should be non-zero"


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_training_step(self):
        """Test a complete training step."""
        config = {
            "tree_id": "e2e_test",
            "nodes": [
                {
                    "node_id": "root",
                    "layer": 0,
                    "tsk_config": {"order": 0},
                    "input_mapping": [{"source": "x", "num_mf": 2}],
                    "rule_base_meta": {"total_rules": 2}
                }
            ]
        }
        
        tree = TSKFuzzyTree(config)
        optimizer = TreeOptimizer(tree, learning_rate=0.01)
        
        # Create a simple batch
        raw_inputs = {"x": jnp.array([[0.5]]), "x2": jnp.array([[0.3]])}
        targets = jnp.array([[1.0]])
        
        # We only use x, so adjust batch
        raw_inputs = {"x": jnp.array([[0.5]])}
        batch = (raw_inputs, targets)
        
        # Get initial loss
        params = tree.get_all_parameters()
        initial_loss = optimizer.loss_fn(mean_squared_error, params, batch)
        
        # Take optimization step
        loss, updated_params = optimizer.step(mean_squared_error, batch)
        
        assert isinstance(loss, float), "Loss should be scalar"
        assert updated_params is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
