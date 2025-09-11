import torch
from torch.utils.data import Dataset
from typing import Tuple, Optional
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from dataloader.dataloader import DataLoader, FrameData
from .pose_converter import PoseConverter, PoseData
from .frame_processor import FrameProcessor


class MotionDataset(Dataset):
    """
    PyTorch Dataset for motion estimation from frame differences and poses.
    
    Returns pairs of:
    - Input (x): Grayscale frame difference tensor (1, H, W)  
    - Output (y): 6D SE(3) lie algebra vector
    """
    
    def __init__(
        self,
        associations_file: str,
        dataset_root: str = "",
        device: str = 'cpu',
        normalize_frames: bool = True,
        use_relative_poses: bool = True,
        transform: Optional[callable] = None
    ):
        """
        Initialize MotionDataset.
        
        Args:
            associations_file: Path to TUM associations.txt file
            dataset_root: Root path for dataset images
            device: PyTorch device for tensors
            normalize_frames: Whether to normalize frame differences
            use_relative_poses: If True, use relative pose between consecutive frames.
                              If False, use absolute poses.
            transform: Optional transform to apply to frame differences
        """
        self.device = device
        self.use_relative_poses = use_relative_poses
        self.transform = transform
        
        # Initialize components
        self.data_loader = DataLoader(associations_file, dataset_root)
        self.pose_converter = PoseConverter(device=device)
        self.frame_processor = FrameProcessor(normalize=normalize_frames, device=device)
        
        # Load frame data
        if not self.data_loader.load_associations():
            raise ValueError(f"Failed to load associations from {associations_file}")
        
        # Validate frame consistency
        rgb_paths = [self.data_loader.get_rgb_path(i) for i in range(min(5, len(self.data_loader.frames)))]
        if not self.frame_processor.validate_frame_consistency(rgb_paths):
            raise ValueError("Inconsistent frame dimensions detected")
        
        print(f"Loaded {len(self.data_loader.frames)} frames")
        
        # For relative poses, we have N-1 pairs from N frames
        if use_relative_poses and len(self.data_loader.frames) < 2:
            raise ValueError("Need at least 2 frames for relative pose computation")
    
    def __len__(self) -> int:
        """Return dataset length."""
        if self.use_relative_poses:
            return len(self.data_loader.frames) - 1
        else:
            return len(self.data_loader.frames) - 1  # Still need pairs for frame differences
    
    def _frame_to_pose_data(self, frame: FrameData) -> PoseData:
        """Convert FrameData to PoseData."""
        return PoseData(
            tx=frame.tx, ty=frame.ty, tz=frame.tz,
            qx=frame.qx, qy=frame.qy, qz=frame.qz, qw=frame.qw
        )
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get dataset item.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Tuple of (frame_difference, pose_vector)
            - frame_difference: (1, H, W) grayscale difference tensor
            - pose_vector: (6,) SE(3) lie algebra vector
        """
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of range for dataset of length {len(self)}")
        
        # Get consecutive frames
        frame1 = self.data_loader.get_frame(idx)
        frame2 = self.data_loader.get_frame(idx + 1)
        
        # Compute frame difference
        rgb_path1 = self.data_loader.get_rgb_path(idx)
        rgb_path2 = self.data_loader.get_rgb_path(idx + 1)
        frame_diff = self.frame_processor.process_frame_pair(rgb_path1, rgb_path2)
        
        # Apply transform if provided
        if self.transform:
            frame_diff = self.transform(frame_diff)
        
        # Compute pose vector
        if self.use_relative_poses:
            # Relative transformation between consecutive poses
            pose1 = self._frame_to_pose_data(frame1)
            pose2 = self._frame_to_pose_data(frame2)
            pose_vector = self.pose_converter.compute_relative_pose(pose1, pose2)
        else:
            # Absolute pose of second frame
            pose2 = self._frame_to_pose_data(frame2)
            pose_vector = self.pose_converter.pose_to_lie_algebra(pose2)
        
        # Move tensors to device (this will be handled by DataLoader/trainer)
        # Keep on CPU for now to avoid multiprocessing issues
        return frame_diff, pose_vector
    
    def get_batch(self, indices: list[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get batch of samples by indices.
        
        Args:
            indices: List of sample indices
            
        Returns:
            Tuple of batched (frame_differences, pose_vectors)
        """
        frame_diffs = []
        pose_vectors = []
        
        for idx in indices:
            frame_diff, pose_vec = self[idx]
            frame_diffs.append(frame_diff)
            pose_vectors.append(pose_vec)
        
        batch_frames = torch.stack(frame_diffs)  # (N, 1, H, W)
        batch_poses = torch.stack(pose_vectors)   # (N, 6)
        
        return batch_frames, batch_poses
    
    def get_frame_info(self, idx: int = 0) -> dict:
        """
        Get information about frame dimensions.
        
        Args:
            idx: Frame index to check
            
        Returns:
            Dictionary with frame information
        """
        rgb_path = self.data_loader.get_rgb_path(idx)
        return self.frame_processor.get_frame_info(rgb_path)
    
    def print_sample_info(self, idx: int = 0) -> None:
        """
        Print information about a sample.
        
        Args:
            idx: Sample index
        """
        if idx >= len(self):
            print(f"Index {idx} out of range")
            return
        
        frame_diff, pose_vec = self[idx]
        
        print(f"Sample {idx}:")
        print(f"  Frame difference shape: {frame_diff.shape}")
        print(f"  Frame difference range: [{frame_diff.min():.3f}, {frame_diff.max():.3f}]")
        print(f"  Pose vector shape: {pose_vec.shape}")
        print(f"  Pose vector: {pose_vec.cpu().numpy()}")
        
        # Print corresponding frame info
        frame1 = self.data_loader.get_frame(idx)
        frame2 = self.data_loader.get_frame(idx + 1)
        print(f"  Frame {idx} timestamp: {frame1.timestamp_rgb}")
        print(f"  Frame {idx+1} timestamp: {frame2.timestamp_rgb}")
        print(f"  Time difference: {frame2.timestamp_rgb - frame1.timestamp_rgb:.6f}s")
    
    def get_dataset_stats(self) -> dict:
        """
        Compute dataset statistics.
        
        Returns:
            Dictionary with dataset statistics
        """
        if len(self) == 0:
            return {}
        
        # Sample a few items to get statistics
        sample_size = min(100, len(self))
        indices = torch.randperm(len(self))[:sample_size].tolist()
        
        batch_frames, batch_poses = self.get_batch(indices)
        
        return {
            'dataset_length': len(self),
            'frame_shape': batch_frames.shape[1:],  # (1, H, W)
            'pose_shape': batch_poses.shape[1:],    # (6,)
            'frame_mean': batch_frames.mean().item(),
            'frame_std': batch_frames.std().item(),
            'pose_mean': batch_poses.mean(dim=0).cpu().numpy(),
            'pose_std': batch_poses.std(dim=0).cpu().numpy(),
        }