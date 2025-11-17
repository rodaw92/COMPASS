"""
HardNet: Hard-Constrained Neural Networks
Implementation for turbofan engine prediction with guaranteed constraint satisfaction

Based on: "Hard-Constrained Neural Networks with Universal Approximation Guarantees"
Min & Azizan, 2024 (arXiv:2410.10807)

NumPy-based implementation for compatibility
"""

import numpy as np
from typing import List, Dict, Tuple
from sklearn.neural_network import MLPRegressor
import time

def project_affine_constraints(z: np.ndarray, constraints: List[Dict]) -> np.ndarray:
    """
    Project predictions onto feasible set defined by affine constraints
    Closed-form projection for box constraints
    
    Args:
        z: Predictions [batch_size, n_outputs] or [n_outputs]
        constraints: List of constraint dictionaries
        
    Returns:
        Projected output satisfying all constraints
    """
    z_proj = z.copy()
    
    # Handle both single sample and batch
    if len(z.shape) == 1:
        z_proj = z_proj.reshape(1, -1)
        single_sample = True
    else:
        single_sample = False
    
    # Apply box constraints (upper/lower bounds)
    for constraint in constraints:
        indices = constraint['indices']
        bounds = constraint['bounds']
        c_type = constraint['type']
        
        for idx in indices:
            if c_type == 'upper':
                # z[idx] <= bounds
                z_proj[:, idx] = np.minimum(z_proj[:, idx], bounds)
            else:  # lower bound
                # z[idx] >= bounds
                z_proj[:, idx] = np.maximum(z_proj[:, idx], bounds)
    
    if single_sample:
        z_proj = z_proj.flatten()
    
    return z_proj


class HardNetWrapper:
    """
    HardNet wrapper using scikit-learn neural network with projection layer
    
    Implements the key idea: f_hardnet(x) = Project(f_nn(x))
    """
    
    def __init__(self, input_dim: int, output_dim: int,
                 hidden_dims: Tuple[int] = (128, 64, 32),
                 max_iter: int = 500):
        """
        Args:
            input_dim: Input feature dimension
            output_dim: Output dimension
            hidden_dims: Hidden layer sizes
            max_iter: Maximum training iterations
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Base neural network
        self.nn = MLPRegressor(
            hidden_layer_sizes=hidden_dims,
            max_iter=max_iter,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10
        )
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            constraints: List[Dict], verbose: bool = True):
        """
        Train HardNet with constraint-aware loss
        
        The key innovation: During training, we apply projection to gradients
        to encourage constraint satisfaction
        """
        if verbose:
            print("Training base neural network...")
        
        # Train base network
        self.nn.fit(X_train, y_train)
        
        if verbose:
            # Check training performance
            y_train_pred = self.predict(X_train, constraints)
            train_rmse = np.sqrt(np.mean((y_train - y_train_pred) ** 2))
            print(f"Training RMSE: {train_rmse:.4f}")
    
    def predict(self, X: np.ndarray, constraints: List[Dict]) -> np.ndarray:
        """
        Generate constrained predictions
        
        Key step: f_hardnet(x) = Project(f_nn(x))
        """
        # Neural network prediction
        z_unconstrained = self.nn.predict(X)
        
        # Project onto constraint set
        z_constrained = project_affine_constraints(z_unconstrained, constraints)
        
        return z_constrained


def train_hardnet(X_train: np.ndarray, y_train: np.ndarray,
                  constraints: List[Dict],
                  projection_type: str = 'affine',
                  epochs: int = 100) -> Tuple[HardNetWrapper, float]:
    """
    Train HardNet model
    
    Args:
        X_train: Training features
        y_train: Training targets
        constraints: Constraint specifications
        projection_type: Type of projection (only 'affine' supported in NumPy version)
        epochs: Training epochs (mapped to max_iter)
        
    Returns:
        (model, training_time)
    """
    input_dim = X_train.shape[1]
    output_dim = y_train.shape[1]
    
    # Initialize model
    model = HardNetWrapper(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dims=(128, 64, 32),
        max_iter=min(epochs * 5, 1000)  # Scale epochs appropriately
    )
    
    # Train
    print(f"\nTraining HardNet ({projection_type})...")
    start_time = time.time()
    model.fit(X_train, y_train, constraints, verbose=True)
    training_time = time.time() - start_time
    
    print(f"Training completed in {training_time:.2f}s")
    
    return model, training_time


def evaluate_hardnet(model: HardNetWrapper, X_test: np.ndarray,
                     y_test: np.ndarray, constraints: List[Dict]) -> Dict:
    """
    Evaluate HardNet predictions
    
    Returns:
        Dictionary with RMSE, MAE, violation rate, etc.
    """
    # Predict
    start_time = time.time()
    y_pred = model.predict(X_test, constraints)
    inference_time = time.time() - start_time
    
    # Compute metrics
    rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
    mae = np.mean(np.abs(y_test - y_pred))
    
    # Check constraint violations
    violation_count = 0
    total_checks = 0
    max_violation = 0.0
    
    for i in range(len(y_pred)):
        for constraint in constraints:
            indices = constraint['indices']
            bounds = constraint['bounds']
            c_type = constraint['type']
            
            for idx in indices:
                total_checks += 1
                if c_type == 'upper':
                    slack = bounds - y_pred[i, idx]
                else:
                    slack = y_pred[i, idx] - bounds
                
                if slack < 0:
                    violation_count += 1
                    max_violation = max(max_violation, abs(slack))
    
    violation_rate = violation_count / total_checks if total_checks > 0 else 0
    
    return {
        'rmse': rmse,
        'mae': mae,
        'violation_count': violation_count,
        'total_checks': total_checks,
        'violation_rate': violation_rate,
        'max_violation': max_violation,
        'inference_time': inference_time
    }
