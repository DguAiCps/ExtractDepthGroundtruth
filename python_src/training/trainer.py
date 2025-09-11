import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from typing import Dict, Optional, Tuple
import time
import os
import sys
from pathlib import Path
import logging
import json

# Add parent directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models.motion_net import MotionNet, LightMotionNet, ResMotionNet
from models.losses import create_loss_function, compute_motion_metrics, MotionMagnitudeRegularizer
from motion_dataset.dataset import MotionDataset
from utils.motion_interpreter import MotionInterpreter


class MotionTrainer:
    """
    Trainer class for motion estimation networks.
    
    Handles training, validation, checkpointing, and logging.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        checkpoint_dir: str = 'checkpoints',
        log_dir: str = 'logs'
    ):
        """
        Initialize trainer.
        
        Args:
            model: Neural network model
            device: Device for training ('cuda' or 'cpu')
            checkpoint_dir: Directory for saving checkpoints
            log_dir: Directory for logs
        """
        self.model = model.to(device)
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir = Path(log_dir)
        
        # Create directories
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.log_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.optimizer = None
        self.scheduler = None
        self.loss_fn = None
        self.regularizer = None
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        self.metrics_history = []
        
        # Motion interpreter for analysis
        self.motion_interpreter = MotionInterpreter()
        
        # Setup logging
        self._setup_logging()
    
    def _setup_logging(self):
        """Setup logging configuration."""
        log_file = self.log_dir / f'training_{int(time.time())}.log'
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger(__name__)
    
    def setup_training(
        self,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        optimizer_type: str = 'adam',
        loss_type: str = 'se3',
        loss_kwargs: dict = None,
        use_scheduler: bool = True,
        use_regularizer: bool = True
    ):
        """
        Setup training components.
        
        Args:
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for regularization
            optimizer_type: Type of optimizer ('adam', 'sgd', 'adamw')
            loss_type: Type of loss function
            loss_kwargs: Additional arguments for loss function
            use_scheduler: Whether to use learning rate scheduler
            use_regularizer: Whether to use motion magnitude regularizer
        """
        # Setup optimizer
        if optimizer_type == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(), 
                lr=learning_rate, 
                weight_decay=weight_decay
            )
        elif optimizer_type == 'adamw':
            self.optimizer = optim.AdamW(
                self.model.parameters(), 
                lr=learning_rate, 
                weight_decay=weight_decay
            )
        elif optimizer_type == 'sgd':
            self.optimizer = optim.SGD(
                self.model.parameters(), 
                lr=learning_rate, 
                momentum=0.9,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer type: {optimizer_type}")
        
        # Setup loss function
        loss_kwargs = loss_kwargs or {}
        self.loss_fn = create_loss_function(loss_type, **loss_kwargs)
        
        # Setup learning rate scheduler
        if use_scheduler:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, 
                mode='min', 
                factor=0.5, 
                patience=10
            )
        
        # Setup regularizer
        if use_regularizer:
            self.regularizer = MotionMagnitudeRegularizer()
        
        self.logger.info(f"Training setup complete:")
        self.logger.info(f"  Model: {self.model.__class__.__name__}")
        self.logger.info(f"  Parameters: {self.model.get_num_parameters():,}")
        self.logger.info(f"  Optimizer: {optimizer_type}")
        self.logger.info(f"  Learning rate: {learning_rate}")
        self.logger.info(f"  Loss function: {loss_type}")
        self.logger.info(f"  Device: {self.device}")
    
    def create_data_loaders(
        self,
        dataset: MotionDataset,
        batch_size: int = 32,
        validation_split: float = 0.2,
        num_workers: int = 4,
        shuffle: bool = True
    ) -> Tuple[DataLoader, DataLoader]:
        """
        Create training and validation data loaders.
        
        Args:
            dataset: Motion dataset
            batch_size: Batch size for training
            validation_split: Fraction of data for validation
            num_workers: Number of worker processes
            shuffle: Whether to shuffle training data
            
        Returns:
            Tuple of (train_loader, val_loader)
        """
        # Split dataset
        val_size = int(len(dataset) * validation_split)
        train_size = len(dataset) - val_size
        
        train_dataset, val_dataset = random_split(
            dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        # Adjust num_workers for CUDA to avoid multiprocessing issues
        actual_num_workers = 0 if self.device == 'cuda' else num_workers
        
        # Create data loaders
        # Disable pin_memory to avoid issues with PyPose tensors
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=actual_num_workers,
            pin_memory=False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=actual_num_workers,
            pin_memory=False
        )
        
        self.logger.info(f"Data loaders created:")
        self.logger.info(f"  Train samples: {train_size}")
        self.logger.info(f"  Validation samples: {val_size}")
        self.logger.info(f"  Batch size: {batch_size}")
        
        return train_loader, val_loader
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        total_loss = 0.0
        total_reg_loss = 0.0
        num_batches = len(train_loader)
        
        all_preds = []
        all_targets = []
        
        for batch_idx, (frame_diffs, poses) in enumerate(train_loader):
            # Move to device
            frame_diffs = frame_diffs.to(self.device)
            poses = poses.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(frame_diffs)
            
            # Compute loss
            main_loss = self.loss_fn(predictions, poses)
            
            # Add regularization if enabled
            reg_loss = 0.0
            if self.regularizer is not None:
                reg_loss = self.regularizer(predictions)
            
            total_loss_batch = main_loss + reg_loss
            
            # Backward pass
            total_loss_batch.backward()
            
            # Gradient clipping (optional)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Accumulate losses
            total_loss += main_loss.item()
            total_reg_loss += reg_loss if isinstance(reg_loss, float) else reg_loss.item()
            
            # Store predictions and targets for metrics
            all_preds.append(predictions.detach().cpu())
            all_targets.append(poses.detach().cpu())
            
            # Log progress
            if batch_idx % 50 == 0:
                self.logger.info(
                    f"  Batch {batch_idx}/{num_batches}, "
                    f"Loss: {main_loss.item():.6f}, "
                    f"Reg: {reg_loss if isinstance(reg_loss, float) else reg_loss.item():.6f}"
                )
        
        # Compute epoch metrics
        avg_loss = total_loss / num_batches
        avg_reg_loss = total_reg_loss / num_batches
        
        # Compute motion metrics
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        metrics = compute_motion_metrics(all_preds, all_targets)
        
        return {
            'loss': avg_loss,
            'reg_loss': avg_reg_loss,
            'total_loss': avg_loss + avg_reg_loss,
            **metrics
        }
    
    def validate_epoch(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Validate for one epoch.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = len(val_loader)
        
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for frame_diffs, poses in val_loader:
                frame_diffs = frame_diffs.to(self.device)
                poses = poses.to(self.device)
                
                predictions = self.model(frame_diffs)
                loss = self.loss_fn(predictions, poses)
                
                total_loss += loss.item()
                
                all_preds.append(predictions.cpu())
                all_targets.append(poses.cpu())
        
        avg_loss = total_loss / num_batches
        
        # Compute metrics
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        metrics = compute_motion_metrics(all_preds, all_targets)
        
        return {
            'loss': avg_loss,
            **metrics
        }
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 100,
        save_every: int = 10,
        early_stopping_patience: int = 20
    ):
        """
        Main training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs to train
            save_every: Save checkpoint every N epochs
            early_stopping_patience: Early stopping patience
        """
        self.logger.info(f"Starting training for {num_epochs} epochs...")
        
        start_time = time.time()
        best_epoch = 0
        patience_counter = 0
        
        for epoch in range(self.current_epoch, num_epochs):
            epoch_start_time = time.time()
            
            self.logger.info(f"Epoch {epoch+1}/{num_epochs}")
            self.logger.info(f"Learning rate: {self.optimizer.param_groups[0]['lr']:.8f}")
            
            # Training
            train_metrics = self.train_epoch(train_loader)
            self.train_losses.append(train_metrics['loss'])
            
            # Validation
            val_metrics = self.validate_epoch(val_loader)
            self.val_losses.append(val_metrics['loss'])
            
            # Update learning rate scheduler
            if self.scheduler is not None:
                self.scheduler.step(val_metrics['loss'])
            
            # Log metrics
            epoch_time = time.time() - epoch_start_time
            self.logger.info(f"Epoch {epoch+1} completed in {epoch_time:.2f}s")
            self.logger.info(f"  Train Loss: {train_metrics['loss']:.6f}")
            self.logger.info(f"  Val Loss: {val_metrics['loss']:.6f}")
            self.logger.info(f"  Val Trans MAE: {val_metrics['translation_mae']:.6f}m")
            self.logger.info(f"  Val Rot MAE: {val_metrics['rotation_mae_deg']:.2f}°")
            
            # Save checkpoint
            self.current_epoch = epoch + 1
            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch+1}.pth')
            
            # Check for best model
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                best_epoch = epoch + 1
                patience_counter = 0
                self.save_checkpoint('best_model.pth')
                self.logger.info(f"  New best model saved!")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                self.logger.info(f"Early stopping at epoch {epoch+1}")
                break
            
            # Store metrics history
            self.metrics_history.append({
                'epoch': epoch + 1,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'lr': self.optimizer.param_groups[0]['lr']
            })
        
        total_time = time.time() - start_time
        self.logger.info(f"Training completed in {total_time:.2f}s")
        self.logger.info(f"Best model at epoch {best_epoch} with val loss {self.best_val_loss:.6f}")
        
        # Save final metrics
        self.save_metrics()
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'metrics_history': self.metrics_history
        }
        
        checkpoint_path = self.checkpoint_dir / filename
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, filename: str):
        """Load model checkpoint."""
        checkpoint_path = self.checkpoint_dir / filename
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.metrics_history = checkpoint.get('metrics_history', [])
        
        self.logger.info(f"Checkpoint loaded: {checkpoint_path}")
        self.logger.info(f"Resuming from epoch {self.current_epoch}")
    
    def save_metrics(self):
        """Save training metrics to JSON file."""
        metrics_file = self.log_dir / f'metrics_{int(time.time())}.json'
        
        metrics_data = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'metrics_history': self.metrics_history,
            'best_val_loss': self.best_val_loss,
            'model_params': self.model.get_num_parameters(),
            'device': self.device
        }
        
        with open(metrics_file, 'w') as f:
            json.dump(metrics_data, f, indent=2)
        
        self.logger.info(f"Metrics saved: {metrics_file}")
    
    def analyze_predictions(self, val_loader: DataLoader, num_samples: int = 10):
        """
        Analyze model predictions with human-readable interpretations.
        
        Args:
            val_loader: Validation data loader
            num_samples: Number of samples to analyze
        """
        self.model.eval()
        
        with torch.no_grad():
            for batch_idx, (frame_diffs, poses) in enumerate(val_loader):
                frame_diffs = frame_diffs.to(self.device)
                poses = poses.to(self.device)
                
                predictions = self.model(frame_diffs)
                
                # Analyze first few samples from batch
                batch_size = min(num_samples, frame_diffs.size(0))
                
                for i in range(batch_size):
                    pred_pose = predictions[i].cpu()
                    true_pose = poses[i].cpu()
                    
                    print(f"\n--- Sample {batch_idx * val_loader.batch_size + i + 1} ---")
                    
                    # Predicted motion
                    print("PREDICTED MOTION:")
                    self.motion_interpreter.print_motion_summary(pred_pose)
                    
                    # Ground truth motion
                    print("\nGROUND TRUTH MOTION:")
                    self.motion_interpreter.print_motion_summary(true_pose)
                    
                    # Error analysis
                    error = torch.abs(pred_pose - true_pose)
                    print(f"\nERROR ANALYSIS:")
                    print(f"  Translation error: [{error[0]:.4f}, {error[1]:.4f}, {error[2]:.4f}]")
                    print(f"  Rotation error: [{error[3]:.4f}, {error[4]:.4f}, {error[5]:.4f}]")
                
                if batch_idx * val_loader.batch_size >= num_samples:
                    break