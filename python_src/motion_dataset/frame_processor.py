import cv2
import torch
import numpy as np
from typing import Tuple
from pathlib import Path


class FrameProcessor:
    """Processes RGB frames for motion estimation by computing grayscale differences."""
    
    def __init__(self, normalize: bool = True, device: str = 'cpu'):
        """
        Initialize FrameProcessor.
        
        Args:
            normalize: Whether to normalize frame differences to [-1, 1]
            device: PyTorch device for tensor operations
        """
        self.normalize = normalize
        self.device = device
    
    def load_rgb_image(self, image_path: str) -> np.ndarray:
        """
        Load RGB image from file path.
        
        Args:
            image_path: Path to RGB image file
            
        Returns:
            RGB image as numpy array (H, W, 3)
            
        Raises:
            FileNotFoundError: If image file doesn't exist
            ValueError: If image loading fails
        """
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        # Load image in RGB format (OpenCV loads as BGR by default)
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image_rgb
    
    def rgb_to_grayscale(self, rgb_image: np.ndarray) -> np.ndarray:
        """
        Convert RGB image to grayscale.
        
        Args:
            rgb_image: RGB image array (H, W, 3)
            
        Returns:
            Grayscale image array (H, W)
        """
        if len(rgb_image.shape) != 3 or rgb_image.shape[2] != 3:
            raise ValueError(f"Expected RGB image with shape (H, W, 3), got {rgb_image.shape}")
        
        gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        return gray_image
    
    def compute_frame_difference(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """
        Compute difference between two grayscale frames.
        
        Args:
            frame1: First grayscale frame (H, W)
            frame2: Second grayscale frame (H, W)
            
        Returns:
            Frame difference (H, W)
        """
        if frame1.shape != frame2.shape:
            raise ValueError(f"Frame shapes must match: {frame1.shape} vs {frame2.shape}")
        
        # Convert to float to avoid overflow issues
        diff = frame2.astype(np.float32) - frame1.astype(np.float32)
        
        if self.normalize:
            # Normalize to [-1, 1] range
            diff = diff / 255.0
        
        return diff
    
    def process_frame_pair(self, path1: str, path2: str) -> torch.Tensor:
        """
        Process a pair of RGB images to compute grayscale difference.
        
        Args:
            path1: Path to first RGB image
            path2: Path to second RGB image
            
        Returns:
            Frame difference as PyTorch tensor (1, H, W)
        """
        # Load RGB images
        rgb1 = self.load_rgb_image(path1)
        rgb2 = self.load_rgb_image(path2)
        
        # Convert to grayscale
        gray1 = self.rgb_to_grayscale(rgb1)
        gray2 = self.rgb_to_grayscale(rgb2)
        
        # Compute difference
        diff = self.compute_frame_difference(gray1, gray2)
        
        # Convert to tensor and add channel dimension
        tensor_diff = torch.from_numpy(diff).unsqueeze(0)  # (1, H, W)
        # Note: Don't move to device here to avoid CUDA multiprocessing issues
        # The dataset/dataloader will handle device placement
        
        return tensor_diff
    
    def batch_process_frames(self, frame_paths: list[Tuple[str, str]]) -> torch.Tensor:
        """
        Process multiple frame pairs in batch.
        
        Args:
            frame_paths: List of (path1, path2) tuples
            
        Returns:
            Batch tensor of frame differences (N, 1, H, W)
        """
        if not frame_paths:
            raise ValueError("Empty frame paths list")
        
        batch_diffs = []
        for path1, path2 in frame_paths:
            diff = self.process_frame_pair(path1, path2)
            batch_diffs.append(diff)
        
        return torch.stack(batch_diffs)
    
    def get_frame_info(self, image_path: str) -> dict:
        """
        Get information about a frame image.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary with image information (height, width, channels)
        """
        image = self.load_rgb_image(image_path)
        return {
            'height': image.shape[0],
            'width': image.shape[1],
            'channels': image.shape[2],
            'dtype': str(image.dtype)
        }
    
    def validate_frame_consistency(self, frame_paths: list[str]) -> bool:
        """
        Validate that all frames have consistent dimensions.
        
        Args:
            frame_paths: List of image file paths
            
        Returns:
            True if all frames have same dimensions, False otherwise
        """
        if not frame_paths:
            return True
        
        reference_info = self.get_frame_info(frame_paths[0])
        reference_shape = (reference_info['height'], reference_info['width'])
        
        for path in frame_paths[1:]:
            info = self.get_frame_info(path)
            current_shape = (info['height'], info['width'])
            
            if current_shape != reference_shape:
                return False
        
        return True