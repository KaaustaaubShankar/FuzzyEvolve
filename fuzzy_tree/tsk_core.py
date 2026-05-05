"""Takagi-Sugeno-Kang (TSK) fuzzy system core."""

import jax
import jax.numpy as jnp
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
from functools import reduce
import operator

from .membership import GaussianMF


@dataclass
class InputMapping:
    """Mapping of input source to membership functions."""
    source: str
    num_mf: int
    mf_centers: jnp.ndarray = None
    mf_widths: jnp.ndarray = None


class TSKFuzzySystem:
    """
    Takagi-Sugeno-Kang fuzzy system with full rule base.
    
    Attributes:
        num_inputs: Number of inputs
        num_mfs_per_input: Number of MFs per input
        order: TSK order (0 for constant, 1 for linear)
        consequent_matrix: Consequent parameters for each rule
    """
    
    def __init__(
        self,
        input_mappings: List[Dict],
        order: int = 1,
        mf_type: str = "gaussian"
    ):
        """
        Initialize TSK fuzzy system.
        
        Args:
            input_mappings: List of dicts with 'source' and 'num_mf' keys
            order: TSK order (0 or 1)
            mf_type: Type of membership function ('gaussian', 'triangular', 'trapezoidal')
        """
        self.input_mappings = input_mappings
        self.order = order
        self.mf_type = mf_type
        self.num_inputs = len(input_mappings)
        self.num_mfs_per_input = [m["num_mf"] for m in input_mappings]
        
        # Calculate full rule base size (cartesian product)
        self.num_rules = int(np.prod(self.num_mfs_per_input))
        
        # Initialize membership function parameters
        self._init_mf_parameters()
    
    def _init_mf_parameters(self):
        """Initialize membership function parameters."""
        max_mfs_per_input = max(self.num_mfs_per_input)
        
        # Initialize centers and widths for all inputs
        mf_centers = []
        mf_widths = []
        
        for num_mf in self.num_mfs_per_input:
            centers = jnp.linspace(-1.0, 1.0, num_mf)
            # Pad to max length
            centers = jnp.pad(
                centers, 
                (0, max_mfs_per_input - num_mf),
                constant_values=-1e6  # Sentinel value for unused MFs
            )
            widths = jnp.ones(max_mfs_per_input) * 0.3
            
            mf_centers.append(centers)
            mf_widths.append(widths)
        
        self.mf_centers = jnp.array(mf_centers)  # Shape: (num_inputs, max_mfs)
        self.mf_widths = jnp.array(mf_widths)    # Shape: (num_inputs, max_mfs)
    
    def _compute_rule_firing_strengths(
        self,
        inputs: jnp.ndarray
    ) -> jnp.ndarray:
        """
        Compute firing strengths for all rules (full cartesian product).
        
        Args:
            inputs: Input values, shape (num_inputs,)
        
        Returns:
            Rule firing strengths, shape (num_rules,)
        """
        # Compute membership degrees for each input
        mf_degrees = []  # List of (num_mfs,) arrays
        
        for i in range(self.num_inputs):
            x = inputs[i]
            centers = self.mf_centers[i]
            widths = self.mf_widths[i]
            num_mf = self.num_mfs_per_input[i]
            
            # Evaluate MF only for active MFs
            degrees = GaussianMF.evaluate(x, centers, widths)
            # Mask inactive MFs
            mask = jnp.arange(centers.shape[0]) < num_mf
            degrees = jnp.where(mask, degrees, 0.0)
            
            mf_degrees.append(degrees[:num_mf])
        
        # Generate all rule combinations (cartesian product)
        rule_strengths = self._cartesian_product_mf_degrees(mf_degrees)
        
        return rule_strengths
    
    @staticmethod
    def _cartesian_product_mf_degrees(mf_degrees: List[jnp.ndarray]) -> jnp.ndarray:
        """
        Compute cartesian product of MF degrees using T-norm (product).
        
        Args:
            mf_degrees: List of MF degree arrays for each input
        
        Returns:
            Rule firing strengths (cartesian product), shape (num_rules,)
        """
        # Use outer product iteratively to build full cartesian product
        result = mf_degrees[0]
        
        for mf_deg in mf_degrees[1:]:
            # Outer product with product T-norm
            result = jnp.ravel(jnp.outer(result, mf_deg))
        
        return result
    
    def forward(
        self,
        inputs: jnp.ndarray,
        consequent_matrix: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Forward pass through TSK system.
        
        Args:
            inputs: Input values, shape (num_inputs,)
            consequent_matrix: Consequent parameters, shape (num_rules, output_dim)
                               For order-0: constant outputs
                               For order-1: linear combinations
        
        Returns:
            output: TSK output, shape (output_dim,)
            rule_strengths: Rule firing strengths, shape (num_rules,)
        """
        # Compute rule firing strengths
        rule_strengths = self._compute_rule_firing_strengths(inputs)
        
        # Normalize firing strengths (softmax-like normalization)
        normalized_strengths = rule_strengths / (jnp.sum(rule_strengths) + 1e-8)
        
        # Weighted sum of consequents
        if self.order == 0:
            # Constant TSK: direct weighted sum
            output = jnp.dot(normalized_strengths, consequent_matrix)
        else:  # order == 1
            # Linear TSK: output_i = (w_i1 * x_1 + w_i2 * x_2 + ... + b_i)
            # consequent_matrix shape: (num_rules, num_inputs + 1)
            # First num_inputs columns are weights, last column is bias
            # Compute output for each rule: sum_j(w_ij * x_j) + b_i
            weights = consequent_matrix[:, :-1]  # shape: (num_rules, num_inputs)
            biases = consequent_matrix[:, -1]     # shape: (num_rules,)
            
            # Linear outputs per rule: (w_i1 * x_1 + w_i2 * x_2 + ...)
            linear_outputs = jnp.dot(weights, inputs) + biases
            
            # Aggregate: weighted sum of rule outputs
            output = jnp.dot(normalized_strengths, linear_outputs)
        
        return output, rule_strengths
    
    def get_parameters(self) -> Dict[str, jnp.ndarray]:
        """Get MF parameters."""
        return {
            "mf_centers": self.mf_centers,
            "mf_widths": self.mf_widths
        }
    
    def set_parameters(self, params: Dict[str, jnp.ndarray]):
        """Set MF parameters."""
        if "mf_centers" in params:
            self.mf_centers = params["mf_centers"]
        if "mf_widths" in params:
            self.mf_widths = params["mf_widths"]


def generate_full_rule_base(num_mfs_per_input: List[int]) -> jnp.ndarray:
    """
    Generate full rule base rule index matrix.
    
    Args:
        num_mfs_per_input: Number of MFs for each input
    
    Returns:
        Rule indices, shape (num_rules, num_inputs)
        Each row represents which MF is active for each input in that rule
    """
    # Create all combinations of MF indices
    ranges = [list(range(n)) for n in num_mfs_per_input]
    import itertools
    rule_indices = list(itertools.product(*ranges))
    return jnp.array(rule_indices)
