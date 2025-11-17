"""
COMPASS: Constraint-Guided Neurosymbolic Learning for Spatiotemporal Systems
Implementation of the three-phase pipeline for turbofan engine prediction
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, List
import time


class ConstraintPotentialDiffusion:
    """Phase I: Identify constraint-critical components via diffusion"""
    
    def __init__(self, alpha: float = 0.5, n_iterations: int = 3, epsilon_pot: float = 1e-6):
        self.alpha = alpha
        self.n_iterations = n_iterations
        self.epsilon_pot = epsilon_pot
        
    def compute_local_potentials(self, x: np.ndarray, constraints: List[Dict]) -> np.ndarray:
        """
        Compute local violation potentials Φ_i(x) for each component
        
        Args:
            x: Current state vector [n_components]
            constraints: List of constraint dictionaries with keys: 'indices', 'bounds', 'type'
        
        Returns:
            Local potential vector Φ(x)
        """
        n_components = len(x)
        phi = np.zeros(n_components)
        
        for constraint in constraints:
            indices = constraint['indices']
            bounds = constraint['bounds']
            c_type = constraint['type']
            
            for idx in indices:
                if c_type == 'upper':
                    slack = bounds - x[idx]
                else:  # lower bound
                    slack = x[idx] - bounds
                
                # Add potential if constraint is violated (slack < 0)
                if slack < 0:
                    phi[idx] += 1.0 / (self.epsilon_pot - slack)
        
        return phi
    
    def diffuse(self, x: np.ndarray, adjacency: np.ndarray, constraints: List[Dict]) -> np.ndarray:
        """
        Propagate constraint potentials through coupling graph
        
        Args:
            x: State vector
            adjacency: Adjacency matrix of coupling graph
            constraints: Constraint specifications
            
        Returns:
            Converged potential vector Λ(x)
        """
        # Compute normalized adjacency matrix W = D^{-1/2} A D^{-1/2}
        degrees = np.sum(adjacency, axis=1) + 1e-10  # Avoid division by zero
        D_inv_sqrt = np.diag(1.0 / np.sqrt(degrees))
        W = D_inv_sqrt @ adjacency @ D_inv_sqrt
        
        # Initialize with local potentials
        phi = self.compute_local_potentials(x, constraints)
        lambda_t = phi.copy()
        
        # Iterative diffusion
        for t in range(self.n_iterations):
            lambda_t = (1 - self.alpha) * phi + self.alpha * (W.T @ lambda_t)
        
        return lambda_t
    
    def partition_components(self, lambda_scores: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Partition components into critical and stable sets
        
        Args:
            lambda_scores: Constraint potential scores
            k: Number of critical components to select
            
        Returns:
            (critical_indices, stable_indices)
        """
        # Select top-k components by score
        critical_indices = np.argsort(lambda_scores)[-k:]
        stable_indices = np.setdiff1d(np.arange(len(lambda_scores)), critical_indices)
        
        return critical_indices, stable_indices


class DualPredictionFusion:
    """Phase II: Generate predictions with selective fusion"""
    
    def __init__(self, n_ensemble: int = 5):
        self.n_ensemble = n_ensemble
        self.base_predictor = None
        self.neural_ensemble = []
        self.symbolic_model = None
        self.scaler = StandardScaler()
        
    def train_baseline_predictor(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train lightweight neural network for stable components"""
        self.base_predictor = MLPRegressor(
            hidden_layer_sizes=(32,),
            max_iter=500,
            random_state=42,
            early_stopping=True
        )
        self.base_predictor.fit(X_train, y_train)
        
    def train_neural_ensemble(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train ensemble of neural networks for critical components"""
        self.neural_ensemble = []
        for i in range(self.n_ensemble):
            model = MLPRegressor(
                hidden_layer_sizes=(128, 64, 32),
                max_iter=500,
                random_state=42 + i,
                early_stopping=True
            )
            model.fit(X_train, y_train)
            self.neural_ensemble.append(model)
    
    def train_symbolic_predictor(self, X_train: np.ndarray, y_train: np.ndarray, 
                                coupling_structure: Dict):
        """
        Train physics-based symbolic predictor
        Uses Random Forest as proxy for physics-based models that encode coupling
        """
        # In practice, this would be thermodynamic equations
        # Here we use RF with coupling-aware features
        self.symbolic_model = RandomForestRegressor(
            n_estimators=50,
            max_depth=10,
            random_state=42
        )
        
        # Add coupling-based features
        X_coupled = self._add_coupling_features(X_train, coupling_structure)
        self.symbolic_model.fit(X_coupled, y_train)
    
    def _add_coupling_features(self, X: np.ndarray, coupling_structure: Dict) -> np.ndarray:
        """Add features encoding serial coupling relationships"""
        # Simple example: add upstream component values
        X_coupled = X.copy()
        # In real implementation, would use actual thermodynamic relationships
        return X_coupled
    
    def predict_baseline(self, X: np.ndarray) -> np.ndarray:
        """Generate baseline predictions for stable components"""
        return self.base_predictor.predict(X)
    
    def predict_neural(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Generate neural predictions with uncertainty"""
        predictions = np.array([model.predict(X) for model in self.neural_ensemble])
        f_n = np.mean(predictions, axis=0)
        sigma_n2 = np.var(predictions, axis=0) + 1e-6  # Ensemble variance
        return f_n, sigma_n2
    
    def predict_symbolic(self, X: np.ndarray, coupling_structure: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """Generate symbolic predictions with uncertainty"""
        X_coupled = self._add_coupling_features(X, coupling_structure)
        f_s = self.symbolic_model.predict(X_coupled)
        
        # Estimate symbolic uncertainty from model complexity
        sigma_s2 = 0.1 * np.ones_like(f_s)  # Simplified
        return f_s, sigma_s2
    
    def compute_fusion_weights(self, f_int: np.ndarray, sigma_n2: np.ndarray, 
                              sigma_s2: np.ndarray, constraints: List[Dict],
                              tau: float = 1.0) -> np.ndarray:
        """
        Compute adaptive fusion weights based on constraint proximity
        
        Ω(v) = (σ_s^2 / (σ_n^2 + σ_s^2)) * σ(d_constraint / τ)
        """
        n = len(f_int)
        omega = np.zeros(n)
        
        for i in range(n):
            # Compute minimum constraint slack
            d_constraint = self._compute_constraint_distance(f_int[i], constraints)
            
            # Fusion weight
            base_weight = sigma_s2[i] / (sigma_n2[i] + sigma_s2[i])
            proximity_factor = 1.0 / (1.0 + np.exp(-d_constraint / tau))  # sigmoid
            
            omega[i] = base_weight * proximity_factor
        
        return omega
    
    def _compute_constraint_distance(self, value: float, constraints: List[Dict]) -> float:
        """Compute minimum slack to constraints"""
        min_slack = np.inf
        
        for constraint in constraints:
            bounds = constraint['bounds']
            c_type = constraint['type']
            
            if c_type == 'upper':
                slack = bounds - value
            else:
                slack = value - bounds
            
            min_slack = min(min_slack, slack)
        
        return min_slack
    
    def fuse_predictions(self, f_n: np.ndarray, f_s: np.ndarray, 
                        f_base: np.ndarray, omega: np.ndarray,
                        critical_indices: np.ndarray, 
                        stable_indices: np.ndarray) -> np.ndarray:
        """
        Combine predictions according to Eq. 8
        
        f_int(v) = Ω(v)·f_n(v) + (1-Ω(v))·f_s(v)  for critical
                 = f_base(v)                      for stable
        """
        n_components = len(critical_indices) + len(stable_indices)
        f_int = np.zeros(n_components)
        
        # Fused predictions for critical components
        f_int[critical_indices] = (omega[critical_indices] * f_n + 
                                   (1 - omega[critical_indices]) * f_s)
        
        # Baseline for stable components
        f_int[stable_indices] = f_base
        
        return f_int


class StructureExploitingProjection:
    """Phase III: Project onto feasible set with serial coupling"""
    
    def __init__(self, max_iterations: int = 100, tolerance: float = 1e-4):
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        
    def build_constraint_matrix(self, constraints: List[Dict], 
                               coupling_graph: np.ndarray,
                               n_components: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build constraint matrix A and bounds b such that Af ≤ b
        Encodes serial coupling through off-diagonal elements
        """
        n_constraints = len(constraints)
        A = np.zeros((n_constraints, n_components))
        b = np.zeros(n_constraints)
        
        for i, constraint in enumerate(constraints):
            indices = constraint['indices']
            bounds = constraint['bounds']
            c_type = constraint['type']
            
            # Direct constraint
            for idx in indices:
                A[i, idx] = 1.0 if c_type == 'upper' else -1.0
            
            # Add coupling effects (serial dependency)
            # For each constrained component, add influence from coupled upstream components
            for idx in indices:
                coupled_components = np.where(coupling_graph[:, idx] > 0)[0]
                for coupled_idx in coupled_components:
                    coupling_strength = coupling_graph[coupled_idx, idx]
                    A[i, coupled_idx] = coupling_strength * A[i, idx]
            
            b[i] = bounds if c_type == 'upper' else -bounds
        
        return A, b
    
    def project_douglas_rachford(self, f_int: np.ndarray, A: np.ndarray, 
                                 b: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """
        Douglas-Rachford projection (Algorithm 1)
        
        Solves: min_{f ∈ C} Σ_v w(v)||f(v) - f_int(v)||^2
        where C = {f : Af ≤ b}
        """
        f = f_int.copy()
        eta = 0.5  # Step size
        
        for k in range(self.max_iterations):
            f_prev = f.copy()
            
            # Proximal operator for weighted squared loss
            f_tilde = self._prox_weighted_loss(f, f_int, weights, eta)
            
            # Over-relaxation
            f_hat = 2 * f_tilde - f
            
            # Projection onto constraint set
            f_bar = self._project_constraint_set(f_hat, A, b)
            
            # Update
            f = f + eta * (f_bar - f_tilde)
            
            # Check convergence
            if np.linalg.norm(f - f_prev) < self.tolerance:
                print(f"Projection converged in {k+1} iterations")
                break
        
        return f
    
    def _prox_weighted_loss(self, f: np.ndarray, f_int: np.ndarray, 
                           weights: np.ndarray, eta: float) -> np.ndarray:
        """Proximal operator for weighted loss"""
        return (f + eta * weights * f_int) / (1 + eta * weights)
    
    def _project_constraint_set(self, f: np.ndarray, A: np.ndarray, 
                                b: np.ndarray) -> np.ndarray:
        """Project onto constraint set C = {f : Af ≤ b}"""
        violations = A @ f - b
        
        if np.all(violations <= 0):
            return f  # Already feasible
        
        # Simple projection: adjust violated components
        f_proj = f.copy()
        for i in np.where(violations > 0)[0]:
            # Find components involved in constraint i
            involved = np.where(np.abs(A[i]) > 1e-10)[0]
            # Proportionally adjust to satisfy constraint
            adjustment = violations[i] / (len(involved) + 1e-10)
            for j in involved:
                f_proj[j] -= adjustment * A[i, j] / np.abs(A[i, j])
        
        return f_proj


class COMPASS:
    """Complete COMPASS Pipeline"""
    
    def __init__(self, k_critical: int = 10, alpha: float = 0.5, 
                 n_ensemble: int = 5, max_proj_iter: int = 100):
        """
        Args:
            k_critical: Number of critical components to identify
            alpha: Diffusion damping parameter
            n_ensemble: Size of neural ensemble
            max_proj_iter: Maximum projection iterations
        """
        self.k_critical = k_critical
        self.phase1 = ConstraintPotentialDiffusion(alpha=alpha)
        self.phase2 = DualPredictionFusion(n_ensemble=n_ensemble)
        self.phase3 = StructureExploitingProjection(max_iterations=max_proj_iter)
        
        self.critical_indices = None
        self.stable_indices = None
        
    def fit(self, X_train: np.ndarray, y_train: np.ndarray, 
            coupling_graph: np.ndarray, constraints: List[Dict]):
        """
        Train COMPASS on training data
        
        Args:
            X_train: Training features [n_samples, n_features]
            y_train: Training targets [n_samples, n_components]
            coupling_graph: Adjacency matrix of component coupling
            constraints: List of constraint specifications
        """
        print("Training COMPASS pipeline...")
        
        # Train all predictors
        print("  Training baseline predictor...")
        self.phase2.train_baseline_predictor(X_train, y_train)
        
        print("  Training neural ensemble...")
        self.phase2.train_neural_ensemble(X_train, y_train)
        
        print("  Training symbolic predictor...")
        self.phase2.train_symbolic_predictor(X_train, y_train, 
                                            {'coupling': coupling_graph})
        
        print("Training complete!")
        
    def predict(self, X: np.ndarray, x_state: np.ndarray, 
                coupling_graph: np.ndarray, constraints: List[Dict]) -> np.ndarray:
        """
        Generate constraint-respecting predictions
        
        Args:
            X: Input features [n_samples, n_features]
            x_state: Current system state [n_components]
            coupling_graph: Coupling graph adjacency matrix
            constraints: Constraint specifications
            
        Returns:
            Constraint-satisfying predictions [n_samples, n_components]
        """
        n_samples = X.shape[0]
        n_components = len(x_state)
        predictions = []
        
        for i in range(n_samples):
            # Phase I: Identify critical components
            lambda_scores = self.phase1.diffuse(x_state, coupling_graph, constraints)
            critical_idx, stable_idx = self.phase1.partition_components(
                lambda_scores, self.k_critical
            )
            
            # Phase II: Generate predictions
            X_sample = X[i:i+1]
            
            # Generate full predictions from all models
            f_full_base = self.phase2.predict_baseline(X_sample).flatten()
            f_n_full, sigma_n2_full = self.phase2.predict_neural(X_sample)
            f_s_full, sigma_s2_full = self.phase2.predict_symbolic(X_sample, 
                                                         {'coupling': coupling_graph})
            
            # Flatten if needed
            f_n_full = f_n_full.flatten() if len(f_n_full.shape) > 1 else f_n_full
            f_s_full = f_s_full.flatten() if len(f_s_full.shape) > 1 else f_s_full
            sigma_n2_full = sigma_n2_full.flatten() if len(sigma_n2_full.shape) > 1 else sigma_n2_full
            sigma_s2_full = sigma_s2_full.flatten() if len(sigma_s2_full.shape) > 1 else sigma_s2_full
            
            # Build intermediate prediction vector
            f_int = np.zeros(n_components)
            
            # For critical components: fuse neural and symbolic
            for idx in critical_idx:
                # Get predictions for this component
                f_n_i = f_n_full[idx]
                f_s_i = f_s_full[idx]
                sigma_n2_i = sigma_n2_full[idx]
                sigma_s2_i = sigma_s2_full[idx]
                
                # Compute constraint distance
                d_constraint = self.phase2._compute_constraint_distance(
                    (f_n_i + f_s_i) / 2, constraints
                )
                
                # Fusion weight Ω(v)
                tau = 1.0
                base_weight = sigma_s2_i / (sigma_n2_i + sigma_s2_i)
                proximity_factor = 1.0 / (1.0 + np.exp(-d_constraint / tau))
                omega = base_weight * proximity_factor
                
                # Fused prediction
                f_int[idx] = omega * f_n_i + (1 - omega) * f_s_i
            
            # For stable components: use baseline
            for idx in stable_idx:
                f_int[idx] = f_full_base[idx]
            
            # Phase III: Project onto feasible set
            A, b = self.phase3.build_constraint_matrix(constraints, coupling_graph, 
                                                       n_components)
            weights = np.ones(n_components)
            f_proj = self.phase3.project_douglas_rachford(f_int, A, b, weights)
            
            predictions.append(f_proj)
            
            # Update state for next prediction
            x_state = f_proj
        
        return np.array(predictions)
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray, 
                constraints: List[Dict]) -> Dict:
        """
        Evaluate prediction performance
        
        Returns:
            Dictionary with RMSE, MAE, and constraint violation metrics
        """
        # Prediction accuracy
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        mae = np.mean(np.abs(y_true - y_pred))
        
        # Constraint satisfaction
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
            'violation_rate': violation_rate,
            'max_violation': max_violation,
            'total_constraint_checks': total_checks
        }
