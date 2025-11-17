"""
COMPASS+: Enhanced COMPASS with Perfect Constraint Satisfaction
"""

import numpy as np
from typing import List, Dict
import sys
sys.path.insert(0, '/home/claude')

from compass_implementation import COMPASS, StructureExploitingProjection

def hardnet_projection(z: np.ndarray, constraints: List[Dict]) -> np.ndarray:
    """Apply HardNet-style closed-form projection for guaranteed feasibility"""
    z_proj = z.copy()
    
    if len(z.shape) == 1:
        z_proj = z_proj.reshape(1, -1)
        single_sample = True
    else:
        single_sample = False
    
    safety_margin = 1e-8
    
    for constraint in constraints:
        indices = constraint['indices']
        bounds = constraint['bounds']
        c_type = constraint['type']
        
        for idx in indices:
            if c_type == 'upper':
                z_proj[:, idx] = np.minimum(z_proj[:, idx], bounds - safety_margin)
            else:
                z_proj[:, idx] = np.maximum(z_proj[:, idx], bounds + safety_margin)
    
    if single_sample:
        z_proj = z_proj.flatten()
    
    return z_proj


class COMPASSPlus(COMPASS):
    """COMPASS+ with HardNet projection for perfect constraint satisfaction"""
    
    def predict(self, X: np.ndarray, x_state: np.ndarray, 
                coupling_graph: np.ndarray, constraints: List[Dict]) -> np.ndarray:
        """Enhanced prediction with HardNet projection"""
        
        # Get COMPASS predictions
        predictions_compass = super().predict(X, x_state, coupling_graph, constraints)
        
        # Apply HardNet projection to each prediction
        predictions_final = np.zeros_like(predictions_compass)
        for i in range(len(predictions_compass)):
            predictions_final[i] = hardnet_projection(predictions_compass[i], constraints)
        
        return predictions_final
