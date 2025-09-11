import torch
import pypose as pp
from dataclasses import dataclass


@dataclass
class PoseData:
    """Container for pose data with translation and quaternion components."""
    tx: float
    ty: float
    tz: float
    qx: float
    qy: float
    qz: float
    qw: float


class PoseConverter:
    """Converts pose data to SE(3) representations using PyPose."""
    
    def __init__(self, device: str = 'cpu', dtype: torch.dtype = torch.float32):
        """
        Initialize PoseConverter.
        
        Args:
            device: PyTorch device for tensor operations (keep as 'cpu' to avoid multiprocessing issues)
            dtype: Data type for tensors
        """
        # Always use CPU for pose conversion to avoid multiprocessing issues
        # Device transfer will be handled by the trainer
        self.device = 'cpu'
        self.dtype = dtype
    
    def pose_to_se3_tensor(self, pose: PoseData) -> torch.Tensor:
        """
        Convert PoseData to SE(3) tensor.
        
        Args:
            pose: PoseData containing translation and quaternion
            
        Returns:
            SE(3) tensor in PyPose format [tx, ty, tz, qx, qy, qz, qw]
        """
        se3_data = torch.tensor([
            pose.tx, pose.ty, pose.tz,  # translation
            pose.qx, pose.qy, pose.qz, pose.qw  # quaternion
        ], device=self.device, dtype=self.dtype)
        
        return pp.SE3(se3_data)
    
    def se3_to_lie_algebra(self, se3_tensor: torch.Tensor) -> torch.Tensor:
        """
        Convert SE(3) tensor to 6D lie algebra vector.
        
        Args:
            se3_tensor: SE(3) tensor from PyPose
            
        Returns:
            6D vector [ρ₁, ρ₂, ρ₃, φ₁, φ₂, φ₃] (translation + rotation)
        """
        return se3_tensor.Log()
    
    def pose_to_lie_algebra(self, pose: PoseData) -> torch.Tensor:
        """
        Direct conversion from PoseData to 6D lie algebra vector.
        
        Args:
            pose: PoseData containing translation and quaternion
            
        Returns:
            6D lie algebra vector
        """
        se3_tensor = self.pose_to_se3_tensor(pose)
        return self.se3_to_lie_algebra(se3_tensor)
    
    def compute_relative_pose(self, pose1: PoseData, pose2: PoseData) -> torch.Tensor:
        """
        Compute relative transformation between two poses.
        
        Args:
            pose1: First pose (typically frame t)
            pose2: Second pose (typically frame t+1)
            
        Returns:
            6D relative transformation in lie algebra
        """
        se3_1 = self.pose_to_se3_tensor(pose1)
        se3_2 = self.pose_to_se3_tensor(pose2)
        
        # Compute relative transformation: T_rel = T_1^(-1) * T_2
        relative_se3 = se3_1.Inv() @ se3_2
        
        return self.se3_to_lie_algebra(relative_se3)
    
    def batch_poses_to_lie_algebra(self, poses: list[PoseData]) -> torch.Tensor:
        """
        Convert batch of poses to lie algebra vectors.
        
        Args:
            poses: List of PoseData objects
            
        Returns:
            Batch tensor of shape (N, 6) where N is number of poses
        """
        lie_vectors = []
        for pose in poses:
            lie_vec = self.pose_to_lie_algebra(pose)
            lie_vectors.append(lie_vec)
        
        return torch.stack(lie_vectors)
    
    def batch_relative_poses(self, poses: list[PoseData]) -> torch.Tensor:
        """
        Compute relative transformations for consecutive poses.
        
        Args:
            poses: List of PoseData objects (length N)
            
        Returns:
            Batch tensor of shape (N-1, 6) with relative transformations
        """
        if len(poses) < 2:
            raise ValueError("Need at least 2 poses to compute relative transformations")
        
        relative_transforms = []
        for i in range(len(poses) - 1):
            rel_transform = self.compute_relative_pose(poses[i], poses[i + 1])
            relative_transforms.append(rel_transform)
        
        return torch.stack(relative_transforms)