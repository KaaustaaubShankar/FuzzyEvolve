"""Membership functions for fuzzy systems."""

import jax
import jax.numpy as jnp
from typing import Tuple


class GaussianMF:
    """Gaussian membership function: exp(-0.5 * ((x - center) / width)^2)"""
    
    @staticmethod
    def evaluate(x: jnp.ndarray, center: jnp.ndarray, width: jnp.ndarray) -> jnp.ndarray:
        """
        Evaluate Gaussian membership function.
        
        Args:
            x: Input value(s), shape (...,)
            center: MF center, shape (...,)
            width: MF width (standard deviation), shape (...,)
        
        Returns:
            Membership degree(s), shape (...,)
        """
        return jnp.exp(-0.5 * jnp.square((x - center) / (width + 1e-8)))
    
    @staticmethod
    def initialize(num_features: int, num_mfs_per_feature: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Initialize Gaussian MF parameters with centers and widths.
        
        Args:
            num_features: Number of input features
            num_mfs_per_feature: Number of MFs per feature (list or int)
        
        Returns:
            centers: Shape (num_features, max_mfs)
            widths: Shape (num_features, max_mfs)
        """
        if isinstance(num_mfs_per_feature, int):
            num_mfs = [num_mfs_per_feature] * num_features
        else:
            num_mfs = num_mfs_per_feature
        
        max_mfs = max(num_mfs)
        centers = jnp.zeros((num_features, max_mfs))
        widths = jnp.ones((num_features, max_mfs))
        
        # Initialize centers uniformly distributed
        for i, n_mf in enumerate(num_mfs):
            centers = centers.at[i, :n_mf].set(
                jnp.linspace(-1.0, 1.0, n_mf)
            )
        
        return centers, widths


class TriangularMF:
    """Triangular membership function."""
    
    @staticmethod
    def evaluate(x: jnp.ndarray, a: jnp.ndarray, b: jnp.ndarray, c: jnp.ndarray) -> jnp.ndarray:
        """
        Evaluate triangular membership function.
        
        Args:
            x: Input value(s)
            a: Left foot
            b: Middle (peak)
            c: Right foot
        
        Returns:
            Membership degree(s)
        """
        return jnp.maximum(
            0.0,
            jnp.minimum(
                (x - a) / (b - a + 1e-8),
                (c - x) / (c - b + 1e-8)
            )
        )


class TrapezoidalMF:
    """Trapezoidal membership function."""
    
    @staticmethod
    def evaluate(x: jnp.ndarray, a: jnp.ndarray, b: jnp.ndarray, 
                 c: jnp.ndarray, d: jnp.ndarray) -> jnp.ndarray:
        """
        Evaluate trapezoidal membership function.
        
        Args:
            x: Input value(s)
            a, b, c, d: Trapezoid parameters (a < b <= c < d)
        
        Returns:
            Membership degree(s)
        """
        return jnp.maximum(
            0.0,
            jnp.minimum(
                jnp.ones_like(x),
                jnp.minimum(
                    (x - a) / (b - a + 1e-8),
                    (d - x) / (d - c + 1e-8)
                )
            )
        )
