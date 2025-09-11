#!/usr/bin/env python3
"""
Main training script for motion estimation networks.

This script trains a neural network to predict SE(3) motion from frame differences.
"""

import argparse
import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models.motion_net import MotionNet, LightMotionNet, ResMotionNet
from motion_dataset.dataset import MotionDataset
from training.trainer import MotionTrainer
from utils.motion_interpreter import MotionInterpreter


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train motion estimation network')
    
    # Dataset arguments
    parser.add_argument(
        '--dataset-path', 
        type=str, 
        default='datasets/TUM/rgbd_dataset_freiburg1_xyz',
        help='Path to dataset directory'
    )
    parser.add_argument(
        '--associations-file', 
        type=str, 
        default='',
        help='Path to associations.txt file (if empty, will look in dataset-path)'
    )
    
    # Model arguments
    parser.add_argument(
        '--model', 
        type=str, 
        choices=['motion', 'light', 'resnet'], 
        default='motion',
        help='Model architecture to use'
    )
    parser.add_argument(
        '--input-size', 
        type=int, 
        nargs=2, 
        default=[480, 640],
        help='Input image size (height width)'
    )
    parser.add_argument(
        '--dropout', 
        type=float, 
        default=0.1,
        help='Dropout probability'
    )
    
    # Training arguments
    parser.add_argument(
        '--batch-size', 
        type=int, 
        default=32,
        help='Batch size for training'
    )
    parser.add_argument(
        '--epochs', 
        type=int, 
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--learning-rate', 
        type=float, 
        default=1e-3,
        help='Learning rate'
    )
    parser.add_argument(
        '--weight-decay', 
        type=float, 
        default=1e-4,
        help='Weight decay for regularization'
    )
    parser.add_argument(
        '--optimizer', 
        type=str, 
        choices=['adam', 'adamw', 'sgd'], 
        default='adam',
        help='Optimizer type'
    )
    parser.add_argument(
        '--validation-split', 
        type=float, 
        default=0.2,
        help='Fraction of data for validation'
    )
    
    # Loss function arguments
    parser.add_argument(
        '--loss-type', 
        type=str, 
        choices=['se3', 'weighted', 'huber', 'geometric'], 
        default='se3',
        help='Loss function type'
    )
    parser.add_argument(
        '--translation-weight', 
        type=float, 
        default=1.0,
        help='Weight for translation loss component'
    )
    parser.add_argument(
        '--rotation-weight', 
        type=float, 
        default=1.0,
        help='Weight for rotation loss component'
    )
    
    # Training configuration
    parser.add_argument(
        '--device', 
        type=str, 
        default='auto',
        help='Device for training (auto, cuda, cpu)'
    )
    parser.add_argument(
        '--num-workers', 
        type=int, 
        default=4,
        help='Number of data loader workers'
    )
    parser.add_argument(
        '--checkpoint-dir', 
        type=str, 
        default='checkpoints',
        help='Directory for saving checkpoints'
    )
    parser.add_argument(
        '--log-dir', 
        type=str, 
        default='logs',
        help='Directory for logs'
    )
    parser.add_argument(
        '--resume', 
        type=str, 
        default='',
        help='Path to checkpoint to resume from'
    )
    
    # Evaluation arguments
    parser.add_argument(
        '--evaluate-only', 
        action='store_true',
        help='Only evaluate model without training'
    )
    parser.add_argument(
        '--analyze-predictions', 
        action='store_true',
        help='Analyze model predictions with interpretations'
    )
    
    return parser.parse_args()


def create_model(args) -> torch.nn.Module:
    """Create model based on arguments."""
    input_size = tuple(args.input_size)
    
    if args.model == 'motion':
        return MotionNet(input_size=input_size, dropout=args.dropout)
    elif args.model == 'light':
        return LightMotionNet(input_size=input_size, dropout=args.dropout)
    elif args.model == 'resnet':
        return ResMotionNet(input_size=input_size, dropout=args.dropout)
    else:
        raise ValueError(f"Unknown model type: {args.model}")


def create_dataset(args) -> MotionDataset:
    """Create dataset based on arguments."""
    # Determine associations file path
    if args.associations_file:
        associations_file = args.associations_file
    else:
        associations_file = os.path.join(args.dataset_path, 'final_associations.txt')
    
    if not os.path.exists(associations_file):
        raise FileNotFoundError(f"Associations file not found: {associations_file}")
    
    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    # Create dataset
    dataset = MotionDataset(
        associations_file=associations_file,
        dataset_root=args.dataset_path,
        device=device,
        normalize_frames=True,
        use_relative_poses=True
    )
    
    return dataset


def main():
    """Main training function."""
    args = parse_arguments()
    
    print("Motion Estimation Training")
    print("=" * 50)
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Create model
    print(f"Creating model: {args.model}")
    model = create_model(args)
    print(f"Model parameters: {model.get_num_parameters():,}")
    
    # Create dataset
    print(f"Loading dataset from: {args.dataset_path}")
    try:
        dataset = create_dataset(args)
        print(f"Dataset size: {len(dataset)} samples")
        
        # Print dataset statistics
        stats = dataset.get_dataset_stats()
        print(f"Frame shape: {stats['frame_shape']}")
        print(f"Frame stats: mean={stats['frame_mean']:.4f}, std={stats['frame_std']:.4f}")
        print(f"Pose stats: mean={stats['pose_mean']}, std={stats['pose_std']}")
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
    
    # Create trainer
    trainer = MotionTrainer(
        model=model,
        device=device,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir
    )
    
    # Setup training
    loss_kwargs = {
        'translation_weight': args.translation_weight,
        'rotation_weight': args.rotation_weight
    }
    
    trainer.setup_training(
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        optimizer_type=args.optimizer,
        loss_type=args.loss_type,
        loss_kwargs=loss_kwargs,
        use_scheduler=True,
        use_regularizer=True
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Create data loaders
    train_loader, val_loader = trainer.create_data_loaders(
        dataset=dataset,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        num_workers=args.num_workers
    )
    
    if args.evaluate_only:
        print("Evaluation mode")
        val_metrics = trainer.validate_epoch(val_loader)
        print(f"Validation Loss: {val_metrics['loss']:.6f}")
        print(f"Translation MAE: {val_metrics['translation_mae']:.6f}m")
        print(f"Rotation MAE: {val_metrics['rotation_mae_deg']:.2f}°")
        
        if args.analyze_predictions:
            print("\nAnalyzing predictions...")
            trainer.analyze_predictions(val_loader, num_samples=5)
        
        return
    
    # Train the model
    print("\nStarting training...")
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        save_every=10,
        early_stopping_patience=20
    )
    
    print("Training completed!")
    
    # Final evaluation
    print("\nFinal evaluation...")
    val_metrics = trainer.validate_epoch(val_loader)
    print(f"Final Validation Loss: {val_metrics['loss']:.6f}")
    print(f"Final Translation MAE: {val_metrics['translation_mae']:.6f}m")
    print(f"Final Rotation MAE: {val_metrics['rotation_mae_deg']:.2f}°")
    
    # Analyze predictions if requested
    if args.analyze_predictions:
        print("\nAnalyzing final predictions...")
        trainer.analyze_predictions(val_loader, num_samples=5)


if __name__ == '__main__':
    main()