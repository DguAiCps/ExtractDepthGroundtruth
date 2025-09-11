"""
Configuration management for motion estimation training.

Provides default configurations and utilities for managing training parameters.
"""

import json
import os
from typing import Dict, Any
from dataclasses import dataclass, asdict


@dataclass
class TrainingConfig:
    """Training configuration parameters."""
    
    # Dataset parameters
    dataset_path: str = 'datasets/TUM/rgbd_dataset_freiburg1_xyz'
    associations_file: str = ''
    
    # Model parameters
    model_type: str = 'motion'  # 'motion', 'light', 'resnet'
    input_height: int = 480
    input_width: int = 640
    dropout: float = 0.1
    
    # Training parameters
    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = 'adam'
    validation_split: float = 0.2
    
    # Loss function parameters
    loss_type: str = 'se3'
    translation_weight: float = 1.0
    rotation_weight: float = 1.0
    
    # Training configuration
    device: str = 'auto'
    num_workers: int = 4
    checkpoint_dir: str = 'checkpoints'
    log_dir: str = 'logs'
    
    # Scheduler parameters
    use_scheduler: bool = True
    scheduler_patience: int = 10
    scheduler_factor: float = 0.5
    
    # Early stopping
    early_stopping_patience: int = 20
    
    # Regularization
    use_regularizer: bool = True
    max_translation: float = 1.0
    max_rotation: float = 3.14159  # π radians
    
    def save(self, filepath: str):
        """Save configuration to JSON file."""
        config_dict = asdict(self)
        with open(filepath, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'TrainingConfig':
        """Load configuration from JSON file."""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        return cls(**config_dict)
    
    def update(self, **kwargs):
        """Update configuration parameters."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown configuration parameter: {key}")


# Predefined configurations for different scenarios
DEFAULT_CONFIG = TrainingConfig()

QUICK_TEST_CONFIG = TrainingConfig(
    model_type='light',
    batch_size=16,
    epochs=10,
    learning_rate=1e-2,
    validation_split=0.3,
    early_stopping_patience=5
)

HIGH_ACCURACY_CONFIG = TrainingConfig(
    model_type='resnet',
    batch_size=16,  # Smaller batch for ResNet
    epochs=200,
    learning_rate=5e-4,
    weight_decay=1e-3,
    optimizer='adamw',
    loss_type='huber',
    scheduler_patience=15,
    early_stopping_patience=30
)

LIGHTWEIGHT_CONFIG = TrainingConfig(
    model_type='light',
    batch_size=64,
    epochs=150,
    learning_rate=2e-3,
    dropout=0.05,
    loss_type='weighted'
)


def get_config(config_name: str = 'default') -> TrainingConfig:
    """
    Get predefined configuration by name.
    
    Args:
        config_name: Name of configuration ('default', 'quick', 'high_accuracy', 'lightweight')
        
    Returns:
        TrainingConfig instance
    """
    configs = {
        'default': DEFAULT_CONFIG,
        'quick': QUICK_TEST_CONFIG,
        'high_accuracy': HIGH_ACCURACY_CONFIG,
        'lightweight': LIGHTWEIGHT_CONFIG
    }
    
    if config_name not in configs:
        raise ValueError(f"Unknown config name: {config_name}. Available: {list(configs.keys())}")
    
    return configs[config_name]


def create_experiment_config(
    base_config: str = 'default',
    experiment_name: str = 'experiment',
    **overrides
) -> TrainingConfig:
    """
    Create experiment configuration with overrides.
    
    Args:
        base_config: Base configuration name
        experiment_name: Name of the experiment
        **overrides: Parameter overrides
        
    Returns:
        Modified TrainingConfig
    """
    config = get_config(base_config)
    
    # Add experiment-specific paths
    config.checkpoint_dir = f'experiments/{experiment_name}/checkpoints'
    config.log_dir = f'experiments/{experiment_name}/logs'
    
    # Apply overrides
    config.update(**overrides)
    
    return config


def save_experiment_config(config: TrainingConfig, experiment_dir: str):
    """Save experiment configuration to directory."""
    os.makedirs(experiment_dir, exist_ok=True)
    config_path = os.path.join(experiment_dir, 'config.json')
    config.save(config_path)
    print(f"Experiment config saved to: {config_path}")


# Configuration validation
def validate_config(config: TrainingConfig) -> bool:
    """
    Validate configuration parameters.
    
    Args:
        config: Configuration to validate
        
    Returns:
        True if valid, raises ValueError if invalid
    """
    if config.batch_size <= 0:
        raise ValueError("Batch size must be positive")
    
    if config.epochs <= 0:
        raise ValueError("Number of epochs must be positive")
    
    if config.learning_rate <= 0:
        raise ValueError("Learning rate must be positive")
    
    if not 0 <= config.validation_split <= 1:
        raise ValueError("Validation split must be between 0 and 1")
    
    if not 0 <= config.dropout <= 1:
        raise ValueError("Dropout must be between 0 and 1")
    
    valid_models = ['motion', 'light', 'resnet']
    if config.model_type not in valid_models:
        raise ValueError(f"Model type must be one of: {valid_models}")
    
    valid_optimizers = ['adam', 'adamw', 'sgd']
    if config.optimizer not in valid_optimizers:
        raise ValueError(f"Optimizer must be one of: {valid_optimizers}")
    
    valid_losses = ['se3', 'weighted', 'huber', 'geometric']
    if config.loss_type not in valid_losses:
        raise ValueError(f"Loss type must be one of: {valid_losses}")
    
    return True


# Utility functions for configuration management
def print_config(config: TrainingConfig):
    """Print configuration in a readable format."""
    print("Training Configuration:")
    print("=" * 50)
    
    print(f"Dataset:")
    print(f"  Path: {config.dataset_path}")
    print(f"  Associations: {config.associations_file if config.associations_file else 'auto'}")
    
    print(f"\nModel:")
    print(f"  Type: {config.model_type}")
    print(f"  Input size: {config.input_height}x{config.input_width}")
    print(f"  Dropout: {config.dropout}")
    
    print(f"\nTraining:")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Epochs: {config.epochs}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Weight decay: {config.weight_decay}")
    print(f"  Optimizer: {config.optimizer}")
    print(f"  Validation split: {config.validation_split}")
    
    print(f"\nLoss:")
    print(f"  Type: {config.loss_type}")
    print(f"  Translation weight: {config.translation_weight}")
    print(f"  Rotation weight: {config.rotation_weight}")
    
    print(f"\nOther:")
    print(f"  Device: {config.device}")
    print(f"  Workers: {config.num_workers}")
    print(f"  Checkpoint dir: {config.checkpoint_dir}")
    print(f"  Log dir: {config.log_dir}")


def compare_configs(config1: TrainingConfig, config2: TrainingConfig):
    """Compare two configurations and show differences."""
    dict1 = asdict(config1)
    dict2 = asdict(config2)
    
    differences = []
    
    for key in dict1:
        if dict1[key] != dict2[key]:
            differences.append((key, dict1[key], dict2[key]))
    
    if differences:
        print("Configuration differences:")
        print("-" * 40)
        for key, val1, val2 in differences:
            print(f"{key}:")
            print(f"  Config 1: {val1}")
            print(f"  Config 2: {val2}")
    else:
        print("Configurations are identical")


if __name__ == '__main__':
    # Example usage
    print("Available configurations:")
    for name in ['default', 'quick', 'high_accuracy', 'lightweight']:
        print(f"\n{name.upper()}:")
        config = get_config(name)
        print_config(config)