"""TSK Fuzzy Tree System - JAX-based hierarchical fuzzy system with gradient optimization."""

from .membership import GaussianMF, TriangularMF, TrapezoidalMF
from .tsk_core import TSKFuzzySystem, generate_full_rule_base
from .tree import TSKFuzzyTree, NodeConfig
from .utils import (
    TreeOptimizer,
    BatchTrainer,
    mean_squared_error,
    mean_absolute_error,
    create_synthetic_batch
)

__version__ = "0.1.0"

__all__ = [
    # Membership functions
    "GaussianMF",
    "TriangularMF",
    "TrapezoidalMF",
    
    # TSK Core
    "TSKFuzzySystem",
    "generate_full_rule_base",
    
    # Tree
    "TSKFuzzyTree",
    "NodeConfig",
    
    # Optimization and training
    "TreeOptimizer",
    "BatchTrainer",
    "mean_squared_error",
    "mean_absolute_error",
    "create_synthetic_batch",
]
