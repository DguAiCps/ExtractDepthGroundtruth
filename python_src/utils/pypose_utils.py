import torch
import pypose as pp
import numpy as np
from typing import Union


class PyPoseUtils:
    """Utility functions for PyPose operations and conversions."""
    
    @staticmethod
    def create_se3_from_components(
        translation: Union[torch.Tensor, np.ndarray, list], 
        quaternion: Union[torch.Tensor, np.ndarray, list],
        device: str = 'cpu',
        dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """
        Create SE(3) tensor from translation and quaternion components.
        
        Args:
            translation: Translation vector [tx, ty, tz]
            quaternion: Quaternion [qx, qy, qz, qw]
            device: PyTorch device
            dtype: Data type
            
        Returns:
            SE(3) tensor in PyPose format
        """
        if not isinstance(translation, torch.Tensor):
            translation = torch.tensor(translation, device=device, dtype=dtype)
        if not isinstance(quaternion, torch.Tensor):
            quaternion = torch.tensor(quaternion, device=device, dtype=dtype)
        
        # Ensure proper device and dtype
        translation = translation.to(device=device, dtype=dtype)
        quaternion = quaternion.to(device=device, dtype=dtype)
        
        # Combine translation and quaternion
        se3_data = torch.cat([translation, quaternion])
        
        return pp.SE3(se3_data)
    
    @staticmethod
    def batch_se3_from_arrays(
        translations: Union[torch.Tensor, np.ndarray],
        quaternions: Union[torch.Tensor, np.ndarray],
        device: str = 'cpu',
        dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """
        Create batch of SE(3) tensors from arrays.
        
        Args:
            translations: Array of translations (N, 3)
            quaternions: Array of quaternions (N, 4)
            device: PyTorch device
            dtype: Data type
            
        Returns:
            Batch of SE(3) tensors
        """
        if not isinstance(translations, torch.Tensor):
            translations = torch.tensor(translations, device=device, dtype=dtype)
        if not isinstance(quaternions, torch.Tensor):
            quaternions = torch.tensor(quaternions, device=device, dtype=dtype)
        
        translations = translations.to(device=device, dtype=dtype)
        quaternions = quaternions.to(device=device, dtype=dtype)
        
        # Combine translations and quaternions
        batch_se3_data = torch.cat([translations, quaternions], dim=1)  # (N, 7)
        
        return pp.SE3(batch_se3_data)
    
    @staticmethod
    def se3_to_matrix(se3_tensor: torch.Tensor) -> torch.Tensor:
        """
        Convert SE(3) tensor to 4x4 transformation matrix.
        
        Args:
            se3_tensor: SE(3) tensor from PyPose
            
        Returns:
            4x4 transformation matrix
        """
        return se3_tensor.matrix()
    
    @staticmethod
    def matrix_to_se3(matrix: torch.Tensor, device: str = 'cpu') -> torch.Tensor:
        """
        Convert 4x4 transformation matrix to SE(3) tensor.
        
        Args:
            matrix: 4x4 transformation matrix
            device: PyTorch device
            
        Returns:
            SE(3) tensor
        """
        matrix = matrix.to(device)
        return pp.matrix_to_SE3(matrix)
    
    @staticmethod
    def interpolate_se3(
        se3_start: torch.Tensor, 
        se3_end: torch.Tensor, 
        alpha: float
    ) -> torch.Tensor:
        """
        Interpolate between two SE(3) poses using SLERP.
        
        Args:
            se3_start: Starting SE(3) pose
            se3_end: Ending SE(3) pose
            alpha: Interpolation parameter [0, 1]
            
        Returns:
            Interpolated SE(3) pose
        """
        # Convert to lie algebra
        start_lie = se3_start.Log()
        end_lie = se3_end.Log()
        
        # Linear interpolation in lie algebra
        interp_lie = (1 - alpha) * start_lie + alpha * end_lie
        
        # Convert back to SE(3)
        return interp_lie.Exp()
    
    @staticmethod
    def compute_pose_distance(se3_1: torch.Tensor, se3_2: torch.Tensor) -> dict:
        """
        Compute distance metrics between two SE(3) poses.
        
        Args:
            se3_1: First SE(3) pose
            se3_2: Second SE(3) pose
            
        Returns:
            Dictionary with distance metrics
        """
        # Relative transformation
        relative = se3_1.Inv() @ se3_2
        lie_vec = relative.Log()
        
        # Split translation and rotation components
        translation_part = lie_vec[:3]
        rotation_part = lie_vec[3:]
        
        return {
            'translation_distance': torch.norm(translation_part).item(),
            'rotation_distance': torch.norm(rotation_part).item(),
            'total_distance': torch.norm(lie_vec).item()
        }
    
    @staticmethod
    def verify_se3_properties(se3_tensor: torch.Tensor, tolerance: float = 1e-6) -> dict:
        """
        Verify SE(3) tensor properties and constraints.
        
        Args:
            se3_tensor: SE(3) tensor to verify
            tolerance: Numerical tolerance for checks
            
        Returns:
            Dictionary with verification results
        """
        matrix = se3_tensor.matrix()
        
        # Extract rotation part (top-left 3x3)
        R = matrix[:3, :3]
        
        # Check if rotation matrix is orthogonal
        should_be_identity = R @ R.T
        identity = torch.eye(3, device=matrix.device, dtype=matrix.dtype)
        orthogonal_error = torch.norm(should_be_identity - identity).item()
        
        # Check determinant is 1
        det_error = abs(torch.det(R).item() - 1.0)
        
        # Check bottom row is [0, 0, 0, 1]
        bottom_row = matrix[3, :]
        expected_bottom = torch.tensor([0., 0., 0., 1.], device=matrix.device)
        bottom_row_error = torch.norm(bottom_row - expected_bottom).item()
        
        return {
            'is_valid_se3': (
                orthogonal_error < tolerance and 
                det_error < tolerance and 
                bottom_row_error < tolerance
            ),
            'orthogonal_error': orthogonal_error,
            'determinant_error': det_error,
            'bottom_row_error': bottom_row_error,
            'tolerance': tolerance
        }
    
    @staticmethod
    def se3_to_pose_components(se3_tensor: torch.Tensor) -> dict:
        """
        Extract pose components from SE(3) tensor.
        
        Args:
            se3_tensor: SE(3) tensor
            
        Returns:
            Dictionary with translation and quaternion components
        """
        # SE(3) tensor format: [tx, ty, tz, qx, qy, qz, qw]
        tensor_data = se3_tensor.tensor
        
        translation = tensor_data[:3]
        quaternion = tensor_data[3:7]
        
        return {
            'translation': translation.cpu().numpy(),
            'quaternion': quaternion.cpu().numpy(),
            'tx': translation[0].item(),
            'ty': translation[1].item(), 
            'tz': translation[2].item(),
            'qx': quaternion[0].item(),
            'qy': quaternion[1].item(),
            'qz': quaternion[2].item(),
            'qw': quaternion[3].item()
        }