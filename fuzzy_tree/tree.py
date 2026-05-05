"""Hierarchical TSK Fuzzy Tree structure and forward pass."""

import jax
import jax.numpy as jnp
import json
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, asdict
from collections import defaultdict

from .tsk_core import TSKFuzzySystem


@dataclass
class NodeConfig:
    """Configuration for a tree node."""
    node_id: str
    layer: int
    tsk_config: Dict
    input_mapping: List[Dict]
    rule_base_meta: Dict


class TSKFuzzyTree:
    """
    Hierarchical TSK Fuzzy Tree with gradient-optimized parameters.
    
    Tree structure is represented as a DAG where:
    - Layer 0: operates on raw inputs
    - Layer 1+: operates on outputs of previous layers
    - Nodes can be organized hierarchically within and between layers
    """
    
    def __init__(self, config: Dict):
        """
        Initialize TSK Fuzzy Tree from configuration.
        
        Args:
            config: Tree configuration dict with 'tree_id' and 'nodes' list
        """
        self.tree_id = config["tree_id"]
        self.config = config
        self.nodes: Dict[str, TSKFuzzySystem] = {}
        self.node_configs: Dict[str, NodeConfig] = {}
        self.node_layers: Dict[int, List[str]] = defaultdict(list)
        self.node_inputs: Dict[str, List[str]] = {}  # Which nodes feed into each node
        
        # Trainable parameters
        self.mf_params: Dict[str, Dict] = {}  # MF centers and widths per node
        self.consequent_params: Dict[str, jnp.ndarray] = {}  # Consequent matrices per node
        
        self._build_from_config(config)
    
    def _build_from_config(self, config: Dict):
        """Build tree structure from configuration."""
        nodes_config = config["nodes"]
        
        # First pass: create all nodes and store configs
        for node_cfg in nodes_config:
            node_id = node_cfg["node_id"]
            layer = node_cfg["layer"]
            
            # Store configuration
            node_cfg_obj = NodeConfig(
                node_id=node_id,
                layer=layer,
                tsk_config=node_cfg["tsk_config"],
                input_mapping=node_cfg["input_mapping"],
                rule_base_meta=node_cfg["rule_base_meta"]
            )
            self.node_configs[node_id] = node_cfg_obj
            self.node_layers[layer].append(node_id)
            
            # Create TSKFuzzySystem
            tsk_system = TSKFuzzySystem(
                input_mappings=node_cfg["input_mapping"],
                order=node_cfg["tsk_config"].get("order", 1)
            )
            self.nodes[node_id] = tsk_system
            
            # Initialize MF parameters
            self.mf_params[node_id] = {
                "mf_centers": tsk_system.mf_centers,
                "mf_widths": tsk_system.mf_widths
            }
            
            # Initialize consequent matrix
            num_rules = int(tsk_system.num_rules)
            order = node_cfg["tsk_config"].get("order", 1)
            
            # For order-0: one weight per rule
            # For order-1: num_inputs weights + 1 bias per rule
            if order == 0:
                consequent_dim = 1
            else:  # order == 1
                # num_inputs + 1 (for bias/constant term)
                consequent_dim = tsk_system.num_inputs + 1
            
            self.consequent_params[node_id] = jnp.zeros((num_rules, consequent_dim))
            
            # Track input sources (for DAG traversal)
            input_sources = [m["source"] for m in node_cfg["input_mapping"]]
            self.node_inputs[node_id] = input_sources
    
    def forward(
        self,
        raw_inputs: Dict[str, jnp.ndarray],
        node_outputs: Optional[Dict[str, jnp.ndarray]] = None
    ) -> Dict[str, jnp.ndarray]:
        """
        Forward pass through the entire tree.
        
        Args:
            raw_inputs: Raw sensor inputs, dict mapping source names to values
            node_outputs: Cache of computed node outputs (for gradient computation)
        
        Returns:
            Dictionary of all node outputs including root node final output
        """
        if node_outputs is None:
            node_outputs = {}
        
        # Get all unique layers sorted
        layers = sorted(self.node_layers.keys())
        
        for layer in layers:
            layer_nodes = self.node_layers[layer]
            
            for node_id in layer_nodes:
                node_config = self.node_configs[node_id]
                tsk_system = self.nodes[node_id]
                input_sources = self.node_inputs[node_id]
                
                # Gather inputs for this node
                inputs_list = []
                for source in input_sources:
                    if source in raw_inputs:
                        # Raw input
                        inputs_list.append(raw_inputs[source])
                    elif source in node_outputs:
                        # Output from previous node
                        inputs_list.append(node_outputs[source])
                    else:
                        raise ValueError(f"Input source '{source}' not found for node '{node_id}'")
                
                    # Ensure inputs are all at least 1D before concatenation
                    if len(inputs_list) > 1:
                        inputs_list_1d = []
                        for inp in inputs_list:
                            if inp.ndim == 0:
                                inputs_list_1d.append(jnp.expand_dims(inp, 0))
                            else:
                                inputs_list_1d.append(inp)
                        inputs = jnp.concatenate(inputs_list_1d)
                    else:
                        # Single input - ensure it's at least 1D
                        if inputs_list[0].ndim == 0:
                            inputs = jnp.expand_dims(inputs_list[0], 0)
                        else:
                            inputs = inputs_list[0]
                
                    # Forward through TSK system
                output, rule_strengths = tsk_system.forward(
                    inputs,
                    self.consequent_params[node_id]
                )
                
                node_outputs[node_id] = output
        
        return node_outputs
    
    def get_root_output(self, node_outputs: Dict[str, jnp.ndarray]) -> jnp.ndarray:
        """Get output from root node (highest layer)."""
        max_layer = max(self.node_layers.keys())
        root_nodes = self.node_layers[max_layer]
        
        if len(root_nodes) != 1:
            raise ValueError(f"Expected 1 root node, got {len(root_nodes)}")
        
        return node_outputs[root_nodes[0]]
    def get_all_parameters(self) -> Dict[str, Any]:
        """Get all trainable parameters."""
        params = {
            "mf_params": self.mf_params,
            "consequent_params": self.consequent_params
        }
        return params
    
    def set_all_parameters(self, params: Dict[str, Any]):
        """Set all trainable parameters."""
        self.mf_params = params["mf_params"]
        self.consequent_params = params["consequent_params"]
        
        # Also update the TSK systems
        for node_id in self.nodes:
            if node_id in self.mf_params:
                self.nodes[node_id].set_parameters(self.mf_params[node_id])
    
    def get_parameter_pytree(self) -> Tuple[Dict, Any]:
        """
        Get parameters in PyTree format for JAX.
        
        Returns:
            params: Flat dict of arrays
            treedef: Tree structure for reconstruction
        """
        import jax.tree_util as jtu
        params = self.get_all_parameters()
        flat_params, treedef = jtu.tree_flatten(params)
        return flat_params, treedef
    
    @staticmethod
    def set_parameter_pytree(tree_obj: 'TSKFuzzyTree', flat_params: List, treedef: Any):
        """Reconstruct tree parameters from flat PyTree."""
        import jax.tree_util as jtu
        params = jtu.tree_unflatten(treedef, flat_params)
        tree_obj.set_all_parameters(params)
    
    def to_dict(self) -> Dict:
        """Convert tree to dictionary (JSON serializable form, with placeholders for weights)."""
        result = {
            "tree_id": self.tree_id,
            "nodes": []
        }
        
        for node_id in self.node_configs:
            cfg = self.node_configs[node_id]
            node_dict = {
                "node_id": cfg.node_id,
                "layer": cfg.layer,
                "tsk_config": cfg.tsk_config,
                "input_mapping": cfg.input_mapping,
                "rule_base_meta": cfg.rule_base_meta,
                "parameters": {
                    "mf_centers": {
                        "shape": list(self.mf_params[node_id]["mf_centers"].shape),
                        "values": self.mf_params[node_id]["mf_centers"].tolist()
                    },
                    "mf_widths": {
                        "shape": list(self.mf_params[node_id]["mf_widths"].shape),
                        "values": self.mf_params[node_id]["mf_widths"].tolist()
                    },
                    "consequent_matrix": {
                        "shape": list(self.consequent_params[node_id].shape),
                        "values": self.consequent_params[node_id].tolist()
                    }
                }
            }
            result["nodes"].append(node_dict)
        
        return result
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'TSKFuzzyTree':
        """Create tree from dictionary."""
        tree = cls(config_dict)
        
        # Load parameter values if present
        for node_cfg in config_dict["nodes"]:
            if "parameters" in node_cfg:
                node_id = node_cfg["node_id"]
                params = node_cfg["parameters"]
                
                if "mf_centers" in params:
                    tree.mf_params[node_id]["mf_centers"] = jnp.array(
                        params["mf_centers"]["values"]
                    )
                if "mf_widths" in params:
                    tree.mf_params[node_id]["mf_widths"] = jnp.array(
                        params["mf_widths"]["values"]
                    )
                if "consequent_matrix" in params:
                    tree.consequent_params[node_id] = jnp.array(
                        params["consequent_matrix"]["values"]
                    )
        
        return tree
    
    def save_to_file(self, filepath: str):
        """Save tree configuration and parameters to JSON file."""
        config_dict = self.to_dict()
        with open(filepath, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    @staticmethod
    def load_from_file(filepath: str) -> 'TSKFuzzyTree':
        """Load tree from JSON file."""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        return TSKFuzzyTree.from_dict(config_dict)
