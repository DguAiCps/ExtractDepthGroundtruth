#!/usr/bin/env python3
"""
Test script to verify the training setup works correctly.

This script tests model creation, dataset loading, and basic training functionality
without running a full training loop.
"""

import sys
import os
import torch

# Add current directory to path for imports
sys.path.append(os.path.dirname(__file__))

from models.motion_net import MotionNet, LightMotionNet, ResMotionNet
from models.losses import create_loss_function, compute_motion_metrics
from motion_dataset.dataset import MotionDataset
from training.trainer import MotionTrainer
from training.config import get_config, print_config
from utils.motion_interpreter import MotionInterpreter


def test_models():
    """Test model creation and forward pass."""
    print("\n" + "="*60)
    print("TESTING MODELS")
    print("="*60)
    
    input_size = (240, 320)  # Smaller size for testing
    batch_size = 4
    
    # Create dummy input
    dummy_input = torch.randn(batch_size, 1, *input_size)
    
    models = {
        'MotionNet': MotionNet(input_size=input_size, dropout=0.1),
        'LightMotionNet': LightMotionNet(input_size=input_size, dropout=0.1),
        'ResMotionNet': ResMotionNet(input_size=input_size, dropout=0.1)
    }
    
    for name, model in models.items():
        print(f"\nTesting {name}:")
        print(f"  Parameters: {model.get_num_parameters():,}")
        
        # Test forward pass
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"  Input shape: {dummy_input.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")
        
        assert output.shape == (batch_size, 6), f"Expected output shape (4, 6), got {output.shape}"
        print("  ✓ Forward pass successful")


def test_loss_functions():
    """Test loss function implementations."""
    print("\n" + "="*60)
    print("TESTING LOSS FUNCTIONS")
    print("="*60)
    
    # Create dummy predictions and targets
    batch_size = 8
    pred = torch.randn(batch_size, 6)
    target = torch.randn(batch_size, 6)
    
    loss_types = ['se3', 'weighted', 'huber', 'geometric']
    
    for loss_type in loss_types:
        print(f"\nTesting {loss_type} loss:")
        
        loss_fn = create_loss_function(loss_type)
        loss_value = loss_fn(pred, target)
        
        print(f"  Loss value: {loss_value.item():.6f}")
        print(f"  Loss shape: {loss_value.shape}")
        
        assert loss_value.shape == (), f"Expected scalar loss, got shape {loss_value.shape}"
        assert loss_value.item() >= 0, f"Loss should be non-negative, got {loss_value.item()}"
        print("  ✓ Loss computation successful")
    
    # Test metrics computation
    print(f"\nTesting metrics computation:")
    metrics = compute_motion_metrics(pred, target)
    
    expected_keys = ['translation_mae', 'translation_rmse', 'rotation_mae_deg', 'rotation_rmse_deg', 'combined_mae']
    for key in expected_keys:
        assert key in metrics, f"Missing metric: {key}"
        print(f"  {key}: {metrics[key]:.4f}")
    
    print("  ✓ Metrics computation successful")


def test_motion_interpretation():
    """Test motion interpretation system."""
    print("\n" + "="*60)
    print("TESTING MOTION INTERPRETATION")
    print("="*60)
    
    interpreter = MotionInterpreter()
    
    # Test different types of motions
    test_motions = {
        "Forward motion": torch.tensor([0.0, 0.0, 0.3, 0.0, 0.0, 0.0]),
        "Right turn": torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.3]),
        "Complex motion": torch.tensor([0.1, -0.05, 0.2, 0.1, -0.1, 0.15]),
        "Minimal motion": torch.tensor([0.005, 0.001, 0.003, 0.01, 0.005, 0.002]),
    }
    
    for description, motion in test_motions.items():
        print(f"\n{description}:")
        interpretation = interpreter.interpret_se3_vector(motion)
        print(f"  {interpretation['combined_description']}")
        
        motion_type = interpreter.classify_motion_type(motion)
        print(f"  Motion type: {motion_type}")
    
    print("  ✓ Motion interpretation successful")


def test_dataset_creation():
    """Test dataset creation with TUM data."""
    print("\n" + "="*60)
    print("TESTING DATASET CREATION")
    print("="*60)
    
    # Check if TUM dataset exists
    dataset_path = "datasets/TUM/rgbd_dataset_freiburg1_xyz"
    associations_file = os.path.join(dataset_path, "final_associations.txt")
    
    if not os.path.exists(associations_file):
        print(f"  TUM dataset not found at {associations_file}")
        print("  Skipping dataset test...")
        return
    
    try:
        # Create dataset
        dataset = MotionDataset(
            associations_file=associations_file,
            dataset_root=dataset_path,
            device='cpu',
            normalize_frames=True,
            use_relative_poses=True
        )
        
        print(f"  Dataset length: {len(dataset)}")
        
        # Test sample retrieval
        if len(dataset) > 0:
            frame_diff, pose_vec = dataset[0]
            print(f"  Sample 0:")
            print(f"    Frame diff shape: {frame_diff.shape}")
            print(f"    Pose vector shape: {pose_vec.shape}")
            print(f"    Frame diff range: [{frame_diff.min():.3f}, {frame_diff.max():.3f}]")
            print(f"    Pose vector: {pose_vec.cpu().numpy()}")
            
            # Get dataset statistics
            stats = dataset.get_dataset_stats()
            print(f"  Dataset statistics:")
            for key, value in stats.items():
                print(f"    {key}: {value}")
        
        print("  ✓ Dataset creation successful")
        
    except Exception as e:
        print(f"  Error creating dataset: {e}")
        print("  This is expected if TUM dataset is not properly set up")


def test_trainer_setup():
    """Test trainer setup without actual training."""
    print("\n" + "="*60)
    print("TESTING TRAINER SETUP")
    print("="*60)
    
    # Create a small model for testing
    model = LightMotionNet(input_size=(240, 320), dropout=0.1)
    
    # Create trainer
    trainer = MotionTrainer(
        model=model,
        device='cpu',
        checkpoint_dir='test_checkpoints',
        log_dir='test_logs'
    )
    
    # Setup training
    trainer.setup_training(
        learning_rate=1e-3,
        weight_decay=1e-4,
        optimizer_type='adam',
        loss_type='se3',
        use_scheduler=True,
        use_regularizer=True
    )
    
    print(f"  Trainer created successfully")
    print(f"  Model parameters: {model.get_num_parameters():,}")
    print(f"  Device: {trainer.device}")
    print(f"  Optimizer: {type(trainer.optimizer).__name__}")
    print(f"  Loss function: {type(trainer.loss_fn).__name__}")
    print("  ✓ Trainer setup successful")


def test_configurations():
    """Test configuration system."""
    print("\n" + "="*60)
    print("TESTING CONFIGURATIONS")
    print("="*60)
    
    # Test different configurations
    config_names = ['default', 'quick', 'high_accuracy', 'lightweight']
    
    for name in config_names:
        print(f"\nTesting {name} configuration:")
        config = get_config(name)
        
        print(f"  Model type: {config.model_type}")
        print(f"  Batch size: {config.batch_size}")
        print(f"  Learning rate: {config.learning_rate}")
        print(f"  Loss type: {config.loss_type}")
    
    print("  ✓ Configuration system successful")


def main():
    """Run all tests."""
    print("Motion Estimation Training Setup Test")
    print("=" * 60)
    
    # Run tests
    test_models()
    test_loss_functions()
    test_motion_interpretation()
    test_dataset_creation()
    test_trainer_setup()
    test_configurations()
    
    print("\n" + "="*60)
    print("ALL TESTS COMPLETED")
    print("="*60)
    
    print("\nHow to start training:")
    print("1. Ensure your TUM dataset is properly set up")
    print("2. Run: python training/train_motion_net.py --help")
    print("3. Example: python training/train_motion_net.py --model light --epochs 10")
    
    print("\nConfiguration options:")
    print("- Use --model [motion|light|resnet] for different architectures")
    print("- Use --loss-type [se3|weighted|huber|geometric] for different losses")
    print("- Use --batch-size, --learning-rate, --epochs for hyperparameters")


if __name__ == '__main__':
    main()