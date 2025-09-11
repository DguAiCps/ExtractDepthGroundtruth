import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class SE3Loss(nn.Module):
    """
    Loss function designed for SE(3) lie algebra regression.
    
    Combines translation and rotation losses with appropriate weighting
    to account for different scales and units.
    """
    
    def __init__(
        self, 
        translation_weight: float = 1.0, 
        rotation_weight: float = 1.0,
        reduction: str = 'mean'
    ):
        """
        Initialize SE3Loss.
        
        Args:
            translation_weight: Weight for translation loss (meters)
            rotation_weight: Weight for rotation loss (radians)
            reduction: Loss reduction ('mean', 'sum', 'none')
        """
        super(SE3Loss, self).__init__()
        
        self.translation_weight = translation_weight
        self.rotation_weight = rotation_weight
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute SE(3) loss.
        
        Args:
            pred: Predicted SE(3) vectors (B, 6) [tx, ty, tz, rx, ry, rz]
            target: Ground truth SE(3) vectors (B, 6)
            
        Returns:
            Combined loss scalar
        """
        # Split into translation and rotation components
        pred_trans = pred[:, :3]    # (B, 3)
        pred_rot = pred[:, 3:]      # (B, 3)
        target_trans = target[:, :3]
        target_rot = target[:, 3:]
        
        # Translation loss (L2 norm)
        trans_loss = F.mse_loss(pred_trans, target_trans, reduction='none')
        trans_loss = trans_loss.sum(dim=1)  # (B,)
        
        # Rotation loss (L2 norm, accounting for angular nature)
        rot_loss = F.mse_loss(pred_rot, target_rot, reduction='none')
        rot_loss = rot_loss.sum(dim=1)  # (B,)
        
        # Combine losses
        total_loss = self.translation_weight * trans_loss + self.rotation_weight * rot_loss
        
        # Apply reduction
        if self.reduction == 'mean':
            return total_loss.mean()
        elif self.reduction == 'sum':
            return total_loss.sum()
        else:
            return total_loss


class WeightedSE3Loss(nn.Module):
    """
    SE(3) loss with adaptive weighting based on motion magnitude.
    
    Applies higher weights to larger motions to improve learning
    of significant transformations.
    """
    
    def __init__(
        self, 
        base_translation_weight: float = 1.0,
        base_rotation_weight: float = 1.0,
        magnitude_scale: float = 1.0,
        reduction: str = 'mean'
    ):
        super(WeightedSE3Loss, self).__init__()
        
        self.base_translation_weight = base_translation_weight
        self.base_rotation_weight = base_rotation_weight
        self.magnitude_scale = magnitude_scale
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_trans = pred[:, :3]
        pred_rot = pred[:, 3:]
        target_trans = target[:, :3]
        target_rot = target[:, 3:]
        
        # Compute motion magnitudes for weighting
        target_trans_mag = torch.norm(target_trans, dim=1, keepdim=True)  # (B, 1)
        target_rot_mag = torch.norm(target_rot, dim=1, keepdim=True)      # (B, 1)
        
        # Adaptive weights based on target magnitude
        trans_weights = self.base_translation_weight * (1 + self.magnitude_scale * target_trans_mag)
        rot_weights = self.base_rotation_weight * (1 + self.magnitude_scale * target_rot_mag)
        
        # Weighted losses
        trans_loss = F.mse_loss(pred_trans, target_trans, reduction='none')
        trans_loss = (trans_loss * trans_weights).sum(dim=1)
        
        rot_loss = F.mse_loss(pred_rot, target_rot, reduction='none')
        rot_loss = (rot_loss * rot_weights).sum(dim=1)
        
        total_loss = trans_loss + rot_loss
        
        if self.reduction == 'mean':
            return total_loss.mean()
        elif self.reduction == 'sum':
            return total_loss.sum()
        else:
            return total_loss


class HuberSE3Loss(nn.Module):
    """
    SE(3) loss using Huber loss for robustness to outliers.
    
    Huber loss is less sensitive to outliers than MSE loss,
    which can be beneficial for motion estimation with noisy data.
    """
    
    def __init__(
        self, 
        delta: float = 1.0,
        translation_weight: float = 1.0,
        rotation_weight: float = 1.0,
        reduction: str = 'mean'
    ):
        super(HuberSE3Loss, self).__init__()
        
        self.delta = delta
        self.translation_weight = translation_weight
        self.rotation_weight = rotation_weight
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_trans = pred[:, :3]
        pred_rot = pred[:, 3:]
        target_trans = target[:, :3]
        target_rot = target[:, 3:]
        
        # Huber loss for translation
        trans_loss = F.huber_loss(pred_trans, target_trans, delta=self.delta, reduction='none')
        trans_loss = trans_loss.sum(dim=1)
        
        # Huber loss for rotation
        rot_loss = F.huber_loss(pred_rot, target_rot, delta=self.delta, reduction='none')
        rot_loss = rot_loss.sum(dim=1)
        
        total_loss = self.translation_weight * trans_loss + self.rotation_weight * rot_loss
        
        if self.reduction == 'mean':
            return total_loss.mean()
        elif self.reduction == 'sum':
            return total_loss.sum()
        else:
            return total_loss


class GeometricSE3Loss(nn.Module):
    """
    Geometrically-aware SE(3) loss that considers the manifold structure.
    
    This loss attempts to respect the fact that SE(3) is a manifold
    by computing distances in a more geometrically meaningful way.
    """
    
    def __init__(
        self, 
        translation_weight: float = 1.0,
        rotation_weight: float = 1.0,
        reduction: str = 'mean'
    ):
        super(GeometricSE3Loss, self).__init__()
        
        self.translation_weight = translation_weight
        self.rotation_weight = rotation_weight
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_trans = pred[:, :3]
        pred_rot = pred[:, 3:]
        target_trans = target[:, :3]
        target_rot = target[:, 3:]
        
        # Translation loss (Euclidean distance)
        trans_loss = torch.norm(pred_trans - target_trans, dim=1) ** 2
        
        # Rotation loss (considering angular distance)
        # For small angles, |θ|² ≈ |log(R)|² where log(R) is the lie algebra
        rot_diff = pred_rot - target_rot
        rot_loss = torch.norm(rot_diff, dim=1) ** 2
        
        # For very small rotations, we could use a more sophisticated metric,
        # but for lie algebra vectors, L2 norm is reasonable
        
        total_loss = self.translation_weight * trans_loss + self.rotation_weight * rot_loss
        
        if self.reduction == 'mean':
            return total_loss.mean()
        elif self.reduction == 'sum':
            return total_loss.sum()
        else:
            return total_loss


class CompositeSE3Loss(nn.Module):
    """
    Composite loss combining multiple SE(3) loss functions.
    
    Allows combining different loss formulations for better training dynamics.
    """
    
    def __init__(
        self, 
        loss_functions: list,
        loss_weights: list,
        reduction: str = 'mean'
    ):
        """
        Initialize composite loss.
        
        Args:
            loss_functions: List of loss function instances
            loss_weights: List of weights for each loss function
            reduction: Final reduction method
        """
        super(CompositeSE3Loss, self).__init__()
        
        assert len(loss_functions) == len(loss_weights), "Must have equal number of losses and weights"
        
        self.loss_functions = nn.ModuleList(loss_functions)
        self.loss_weights = loss_weights
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total_loss = 0
        
        for loss_fn, weight in zip(self.loss_functions, self.loss_weights):
            loss_val = loss_fn(pred, target)
            total_loss += weight * loss_val
        
        return total_loss


class MotionMagnitudeRegularizer(nn.Module):
    """
    Regularizer that penalizes overly large predicted motions.
    
    Helps prevent the network from predicting unrealistically large motions.
    """
    
    def __init__(
        self, 
        max_translation: float = 1.0,
        max_rotation: float = np.pi,
        penalty_weight: float = 0.1
    ):
        super(MotionMagnitudeRegularizer, self).__init__()
        
        self.max_translation = max_translation
        self.max_rotation = max_rotation
        self.penalty_weight = penalty_weight
    
    def forward(self, pred: torch.Tensor) -> torch.Tensor:
        pred_trans = pred[:, :3]
        pred_rot = pred[:, 3:]
        
        # Translation magnitude penalty
        trans_mag = torch.norm(pred_trans, dim=1)
        trans_penalty = F.relu(trans_mag - self.max_translation) ** 2
        
        # Rotation magnitude penalty
        rot_mag = torch.norm(pred_rot, dim=1)
        rot_penalty = F.relu(rot_mag - self.max_rotation) ** 2
        
        total_penalty = self.penalty_weight * (trans_penalty.mean() + rot_penalty.mean())
        
        return total_penalty


def create_loss_function(loss_type: str = 'se3', **kwargs) -> nn.Module:
    """
    Factory function to create loss functions.
    
    Args:
        loss_type: Type of loss ('se3', 'weighted', 'huber', 'geometric', 'composite')
        **kwargs: Additional arguments for the loss function
        
    Returns:
        Loss function instance
    """
    if loss_type == 'se3':
        return SE3Loss(**kwargs)
    elif loss_type == 'weighted':
        return WeightedSE3Loss(**kwargs)
    elif loss_type == 'huber':
        return HuberSE3Loss(**kwargs)
    elif loss_type == 'geometric':
        return GeometricSE3Loss(**kwargs)
    elif loss_type == 'composite':
        return CompositeSE3Loss(**kwargs)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def compute_motion_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """
    Compute evaluation metrics for motion prediction.
    
    Args:
        pred: Predicted SE(3) vectors (B, 6)
        target: Ground truth SE(3) vectors (B, 6)
        
    Returns:
        Dictionary with computed metrics
    """
    with torch.no_grad():
        pred_trans = pred[:, :3]
        pred_rot = pred[:, 3:]
        target_trans = target[:, :3]
        target_rot = target[:, 3:]
        
        # Translation metrics
        trans_error = torch.norm(pred_trans - target_trans, dim=1)
        trans_mae = trans_error.mean()
        trans_rmse = torch.sqrt((trans_error ** 2).mean())
        
        # Rotation metrics (in degrees for interpretability)
        rot_error = torch.norm(pred_rot - target_rot, dim=1)
        rot_mae_deg = torch.rad2deg(rot_error.mean())
        rot_rmse_deg = torch.rad2deg(torch.sqrt((rot_error ** 2).mean()))
        
        # Combined metrics
        combined_error = trans_error + rot_error
        combined_mae = combined_error.mean()
        
        return {
            'translation_mae': trans_mae.item(),
            'translation_rmse': trans_rmse.item(),
            'rotation_mae_deg': rot_mae_deg.item(),
            'rotation_rmse_deg': rot_rmse_deg.item(),
            'combined_mae': combined_mae.item(),
        }