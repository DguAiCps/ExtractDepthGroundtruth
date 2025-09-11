import torch
import numpy as np
from typing import Dict
import math


class MotionInterpreter:
    """Interprets SE(3) lie algebra vectors into human-readable motion descriptions."""
    
    def __init__(self, translation_threshold: float = 0.01, rotation_threshold: float = 0.05):
        """
        Initialize motion interpreter.
        
        Args:
            translation_threshold: Minimum translation magnitude to consider significant (meters)
            rotation_threshold: Minimum rotation magnitude to consider significant (radians)
        """
        self.translation_threshold = translation_threshold
        self.rotation_threshold = rotation_threshold
    
    def interpret_se3_vector(self, se3_vec: torch.Tensor) -> Dict[str, any]:
        """
        Interpret a 6D SE(3) lie algebra vector.
        
        Args:
            se3_vec: 6D vector [ρ₁, ρ₂, ρ₃, φ₁, φ₂, φ₃] (translation + rotation)
        
        Returns:
            Dictionary with motion interpretation
        """
        if len(se3_vec.shape) > 1:
            se3_vec = se3_vec.squeeze()
        
        se3_np = se3_vec.cpu().numpy() if isinstance(se3_vec, torch.Tensor) else se3_vec
        
        # Split into translation (ρ) and rotation (φ) parts
        translation = se3_np[:3]  # [ρ₁, ρ₂, ρ₃] - [x, y, z] translation
        rotation = se3_np[3:]     # [φ₁, φ₂, φ₃] - [roll, pitch, yaw] rotation
        
        # Compute magnitudes
        trans_magnitude = np.linalg.norm(translation)
        rot_magnitude = np.linalg.norm(rotation)
        
        return {
            'translation': {
                'vector': translation,
                'magnitude': trans_magnitude,
                'significant': trans_magnitude > self.translation_threshold,
                'description': self._describe_translation(translation, trans_magnitude)
            },
            'rotation': {
                'vector': rotation,
                'magnitude': rot_magnitude,
                'significant': rot_magnitude > self.rotation_threshold,
                'description': self._describe_rotation(rotation, rot_magnitude)
            },
            'combined_description': self._describe_combined_motion(translation, rotation, trans_magnitude, rot_magnitude)
        }
    
    def _describe_translation(self, translation: np.ndarray, magnitude: float) -> str:
        """Generate description for translation component."""
        if magnitude < self.translation_threshold:
            return "No significant translation"
        
        x, y, z = translation
        descriptions = []
        
        # Forward/backward motion (Z-axis in camera coordinates)
        if abs(z) > self.translation_threshold:
            if z > 0:
                descriptions.append(f"moved forward {abs(z):.3f}m")
            else:
                descriptions.append(f"moved backward {abs(z):.3f}m")
        
        # Left/right motion (X-axis in camera coordinates)
        if abs(x) > self.translation_threshold:
            if x > 0:
                descriptions.append(f"moved right {abs(x):.3f}m")
            else:
                descriptions.append(f"moved left {abs(x):.3f}m")
        
        # Up/down motion (Y-axis in camera coordinates)
        if abs(y) > self.translation_threshold:
            if y > 0:
                descriptions.append(f"moved down {abs(y):.3f}m")  # Positive Y is down in image coordinates
            else:
                descriptions.append(f"moved up {abs(y):.3f}m")
        
        if not descriptions:
            return f"minimal translation ({magnitude:.3f}m)"
        
        return ", ".join(descriptions)
    
    def _describe_rotation(self, rotation: np.ndarray, magnitude: float) -> str:
        """Generate description for rotation component."""
        if magnitude < self.rotation_threshold:
            return "No significant rotation"
        
        roll, pitch, yaw = rotation
        descriptions = []
        
        # Convert radians to degrees for readability
        roll_deg = math.degrees(roll)
        pitch_deg = math.degrees(pitch)
        yaw_deg = math.degrees(yaw)
        
        # Roll rotation (around X-axis) - banking left/right
        if abs(roll) > self.rotation_threshold:
            if roll > 0:
                descriptions.append(f"rolled right {abs(roll_deg):.1f}°")
            else:
                descriptions.append(f"rolled left {abs(roll_deg):.1f}°")
        
        # Pitch rotation (around Y-axis) - looking up/down
        if abs(pitch) > self.rotation_threshold:
            if pitch > 0:
                descriptions.append(f"pitched down {abs(pitch_deg):.1f}°")
            else:
                descriptions.append(f"pitched up {abs(pitch_deg):.1f}°")
        
        # Yaw rotation (around Z-axis) - turning left/right
        if abs(yaw) > self.rotation_threshold:
            if yaw > 0:
                descriptions.append(f"turned right {abs(yaw_deg):.1f}°")
            else:
                descriptions.append(f"turned left {abs(yaw_deg):.1f}°")
        
        if not descriptions:
            return f"minimal rotation ({math.degrees(magnitude):.1f}°)"
        
        return ", ".join(descriptions)
    
    def _describe_combined_motion(self, translation: np.ndarray, rotation: np.ndarray, 
                                trans_mag: float, rot_mag: float) -> str:
        """Generate combined motion description."""
        trans_significant = trans_mag > self.translation_threshold
        rot_significant = rot_mag > self.rotation_threshold
        
        if not trans_significant and not rot_significant:
            return "Camera remained nearly stationary"
        
        parts = []
        
        if trans_significant:
            trans_desc = self._describe_translation(translation, trans_mag)
            parts.append(f"Camera {trans_desc}")
        
        if rot_significant:
            rot_desc = self._describe_rotation(rotation, rot_mag)
            if parts:
                parts.append(f"while {rot_desc}")
            else:
                parts.append(f"Camera {rot_desc}")
        
        return " ".join(parts)
    
    def classify_motion_type(self, se3_vec: torch.Tensor) -> str:
        """
        Classify the dominant type of motion.
        
        Args:
            se3_vec: 6D SE(3) lie algebra vector
        
        Returns:
            Motion type classification
        """
        interpretation = self.interpret_se3_vector(se3_vec)
        
        trans_significant = interpretation['translation']['significant']
        rot_significant = interpretation['rotation']['significant']
        trans_mag = interpretation['translation']['magnitude']
        rot_mag = interpretation['rotation']['magnitude']
        
        if not trans_significant and not rot_significant:
            return "stationary"
        elif trans_significant and not rot_significant:
            return "pure_translation"
        elif not trans_significant and rot_significant:
            return "pure_rotation"
        else:
            # Both significant - determine which is dominant
            if trans_mag > rot_mag * 2:  # Translation dominates
                return "translation_dominant"
            elif rot_mag > trans_mag * 2:  # Rotation dominates
                return "rotation_dominant"
            else:
                return "mixed_motion"
    
    def analyze_motion_sequence(self, se3_vectors: torch.Tensor) -> Dict[str, any]:
        """
        Analyze a sequence of SE(3) vectors.
        
        Args:
            se3_vectors: Tensor of shape (N, 6) containing N SE(3) vectors
        
        Returns:
            Dictionary with sequence analysis
        """
        if len(se3_vectors.shape) == 1:
            se3_vectors = se3_vectors.unsqueeze(0)
        
        N = se3_vectors.shape[0]
        interpretations = []
        motion_types = []
        
        for i in range(N):
            interp = self.interpret_se3_vector(se3_vectors[i])
            motion_type = self.classify_motion_type(se3_vectors[i])
            interpretations.append(interp)
            motion_types.append(motion_type)
        
        # Compute statistics
        translations = se3_vectors[:, :3].cpu().numpy()
        rotations = se3_vectors[:, 3:].cpu().numpy()
        
        trans_magnitudes = np.linalg.norm(translations, axis=1)
        rot_magnitudes = np.linalg.norm(rotations, axis=1)
        
        return {
            'sequence_length': N,
            'interpretations': interpretations,
            'motion_types': motion_types,
            'statistics': {
                'avg_translation_magnitude': float(np.mean(trans_magnitudes)),
                'avg_rotation_magnitude': float(np.mean(rot_magnitudes)),
                'max_translation_magnitude': float(np.max(trans_magnitudes)),
                'max_rotation_magnitude': float(np.max(rot_magnitudes)),
                'total_translation_distance': float(np.sum(trans_magnitudes)),
                'motion_type_counts': {mtype: motion_types.count(mtype) for mtype in set(motion_types)}
            }
        }
    
    def print_motion_summary(self, se3_vec: torch.Tensor, frame_idx: int = None) -> None:
        """
        Print a human-readable summary of the motion.
        
        Args:
            se3_vec: 6D SE(3) lie algebra vector
            frame_idx: Optional frame index for context
        """
        interpretation = self.interpret_se3_vector(se3_vec)
        motion_type = self.classify_motion_type(se3_vec)
        
        header = f"Frame {frame_idx} Motion:" if frame_idx is not None else "Motion Analysis:"
        print(f"\n{header}")
        print("=" * len(header))
        
        print(f"Motion Type: {motion_type.replace('_', ' ').title()}")
        print(f"Description: {interpretation['combined_description']}")
        
        if interpretation['translation']['significant']:
            print(f"Translation: {interpretation['translation']['description']}")
        
        if interpretation['rotation']['significant']:
            print(f"Rotation: {interpretation['rotation']['description']}")
        
        # Raw values for reference
        trans_vec = interpretation['translation']['vector']
        rot_vec = interpretation['rotation']['vector']
        print(f"\nRaw values:")
        print(f"  Translation [x,y,z]: [{trans_vec[0]:.4f}, {trans_vec[1]:.4f}, {trans_vec[2]:.4f}]")
        print(f"  Rotation [r,p,y]:    [{rot_vec[0]:.4f}, {rot_vec[1]:.4f}, {rot_vec[2]:.4f}]")


def demo_motion_interpretation():
    """Demonstrate motion interpretation with example vectors."""
    interpreter = MotionInterpreter()
    
    # Example motions
    examples = [
        torch.tensor([0.1, 0.0, 0.5, 0.0, 0.0, 0.0]),    # Forward motion
        torch.tensor([-0.2, 0.0, 0.0, 0.0, 0.0, 0.0]),   # Left motion  
        torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.3]),    # Turn right
        torch.tensor([0.1, -0.05, 0.3, 0.1, -0.2, 0.15]), # Complex motion
        torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),    # No motion
    ]
    
    for i, se3_vec in enumerate(examples):
        interpreter.print_motion_summary(se3_vec, frame_idx=i)


if __name__ == "__main__":
    demo_motion_interpretation()