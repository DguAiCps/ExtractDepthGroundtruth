#!/usr/bin/env python3
"""
Test script and example usage for motion interpretation system.

This script demonstrates how to use the MotionInterpreter and MotionVisualizer
to understand SE(3) lie algebra vectors from your dataset.
"""

import sys
import os
import torch
import matplotlib.pyplot as plt

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'motion_dataset'))

from utils.motion_interpreter import MotionInterpreter
from utils.motion_visualizer import MotionVisualizer
from motion_dataset.dataset import MotionDataset


def demo_basic_interpretation():
    """Demonstrate basic motion interpretation with example vectors."""
    print("\n" + "="*60)
    print("BASIC MOTION INTERPRETATION DEMO")
    print("="*60)
    
    interpreter = MotionInterpreter()
    
    # Example SE(3) vectors [translation_x, translation_y, translation_z, rotation_x, rotation_y, rotation_z]
    examples = {
        "Forward motion": torch.tensor([0.0, 0.0, 0.3, 0.0, 0.0, 0.0]),
        "Left motion": torch.tensor([-0.2, 0.0, 0.0, 0.0, 0.0, 0.0]),  
        "Right turn": torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.3]),
        "Looking up": torch.tensor([0.0, 0.0, 0.0, 0.0, -0.2, 0.0]),
        "Complex motion": torch.tensor([0.1, -0.05, 0.2, 0.1, -0.1, 0.15]),
        "Nearly stationary": torch.tensor([0.005, 0.001, 0.003, 0.01, 0.005, 0.002]),
    }
    
    for description, se3_vec in examples.items():
        print(f"\n--- {description.upper()} ---")
        interpreter.print_motion_summary(se3_vec)


def demo_dataset_interpretation(associations_file: str, dataset_root: str, num_samples: int = 5):
    """Demonstrate motion interpretation using actual dataset."""
    print("\n" + "="*60)
    print("DATASET MOTION INTERPRETATION DEMO")
    print("="*60)
    
    try:
        # Create dataset
        dataset = MotionDataset(
            associations_file=associations_file,
            dataset_root=dataset_root,
            use_relative_poses=True
        )
        
        print(f"Loaded dataset with {len(dataset)} samples")
        
        # Analyze first few samples
        interpreter = MotionInterpreter()
        
        se3_vectors = []
        for i in range(min(num_samples, len(dataset))):
            frame_diff, se3_vec = dataset[i]
            se3_vectors.append(se3_vec)
            interpreter.print_motion_summary(se3_vec, frame_idx=i)
        
        # Batch analysis
        if se3_vectors:
            se3_batch = torch.stack(se3_vectors)
            analysis = interpreter.analyze_motion_sequence(se3_batch)
            
            print("\n" + "-"*40)
            print("BATCH ANALYSIS SUMMARY")
            print("-"*40)
            print(f"Motion types: {analysis['statistics']['motion_type_counts']}")
            print(f"Average motion: {analysis['statistics']['avg_translation_magnitude']:.4f}m translation, "
                  f"{analysis['statistics']['avg_rotation_magnitude']:.4f} rad rotation")
            
        return se3_batch if se3_vectors else None
        
    except Exception as e:
        print(f"Could not load dataset: {e}")
        print("Using synthetic data instead...")
        return generate_synthetic_sequence()


def generate_synthetic_sequence(length: int = 20) -> torch.Tensor:
    """Generate synthetic motion sequence for testing."""
    print("\n" + "="*60)
    print("SYNTHETIC MOTION SEQUENCE DEMO")
    print("="*60)
    
    # Create realistic motion sequence
    se3_vectors = []
    
    for i in range(length):
        if i < 5:
            # Forward motion
            se3_vec = torch.tensor([0.0, 0.0, 0.1, 0.0, 0.0, 0.0]) + torch.randn(6) * 0.01
        elif i < 10:
            # Turn right while moving forward
            se3_vec = torch.tensor([0.05, 0.0, 0.08, 0.0, 0.0, 0.1]) + torch.randn(6) * 0.01
        elif i < 15:
            # Move left
            se3_vec = torch.tensor([-0.1, 0.0, 0.05, 0.0, 0.0, 0.0]) + torch.randn(6) * 0.01
        else:
            # Complex motion with rotation
            se3_vec = torch.tensor([0.02, -0.03, 0.06, 0.05, -0.03, 0.08]) + torch.randn(6) * 0.01
        
        se3_vectors.append(se3_vec)
    
    return torch.stack(se3_vectors)


def demo_visualization(se3_vectors: torch.Tensor):
    """Demonstrate motion visualization."""
    print("\n" + "="*60)
    print("MOTION VISUALIZATION DEMO")
    print("="*60)
    
    visualizer = MotionVisualizer()
    
    # Create plots
    print("Creating motion analysis plots...")
    
    # 1. Component plot
    fig1 = visualizer.plot_se3_components(se3_vectors, "Motion Components Analysis")
    
    # 2. Magnitude plot
    fig2 = visualizer.plot_motion_magnitudes(se3_vectors, "Motion Magnitudes")
    
    # 3. Trajectory plot
    fig3 = visualizer.plot_trajectory_2d(se3_vectors, "Camera Trajectory")
    
    # 4. Summary plot
    fig4 = visualizer.create_motion_summary_plot(se3_vectors)
    
    # 5. Detailed analysis
    visualizer.print_detailed_analysis(se3_vectors, max_frames=5)
    
    # Show plots (comment out if running in headless environment)
    plt.show()
    
    return fig1, fig2, fig3, fig4


def test_coordinate_system():
    """Test understanding of coordinate system conventions."""
    print("\n" + "="*60) 
    print("COORDINATE SYSTEM TEST")
    print("="*60)
    
    interpreter = MotionInterpreter()
    
    coordinate_tests = {
        "Move right (+X)": torch.tensor([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "Move left (-X)": torch.tensor([-0.1, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "Move down (+Y)": torch.tensor([0.0, 0.1, 0.0, 0.0, 0.0, 0.0]),
        "Move up (-Y)": torch.tensor([0.0, -0.1, 0.0, 0.0, 0.0, 0.0]),
        "Move forward (+Z)": torch.tensor([0.0, 0.0, 0.1, 0.0, 0.0, 0.0]),
        "Move backward (-Z)": torch.tensor([0.0, 0.0, -0.1, 0.0, 0.0, 0.0]),
        "Roll right (+Roll)": torch.tensor([0.0, 0.0, 0.0, 0.1, 0.0, 0.0]),
        "Roll left (-Roll)": torch.tensor([0.0, 0.0, 0.0, -0.1, 0.0, 0.0]),
        "Pitch down (+Pitch)": torch.tensor([0.0, 0.0, 0.0, 0.0, 0.1, 0.0]),
        "Pitch up (-Pitch)": torch.tensor([0.0, 0.0, 0.0, 0.0, -0.1, 0.0]),
        "Yaw right (+Yaw)": torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.1]),
        "Yaw left (-Yaw)": torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, -0.1]),
    }
    
    for test_name, se3_vec in coordinate_tests.items():
        print(f"\n{test_name}:")
        interpretation = interpreter.interpret_se3_vector(se3_vec)
        print(f"  {interpretation['combined_description']}")


def main():
    """Main function to run all demos."""
    print("Motion Interpretation System Demo")
    print("This script demonstrates how to interpret SE(3) lie algebra vectors")
    print("from your motion dataset into human-readable descriptions.\n")
    
    # 1. Basic interpretation demo
    demo_basic_interpretation()
    
    # 2. Coordinate system test
    test_coordinate_system()
    
    # 3. Try to load actual dataset or use synthetic data
    dataset_path = "datasets/TUM/rgbd_dataset_freiburg1_xyz"
    associations_file = os.path.join(dataset_path, "final_associations.txt")
    
    se3_vectors = demo_dataset_interpretation(associations_file, dataset_path, num_samples=10)
    
    if se3_vectors is None:
        se3_vectors = generate_synthetic_sequence()
    
    # 4. Visualization demo
    try:
        demo_visualization(se3_vectors)
    except Exception as e:
        print(f"Visualization failed (likely no display): {e}")
        print("Skipping visualization demo...")
    
    print("\n" + "="*60)
    print("DEMO COMPLETE!")
    print("="*60)
    print("\nHow to use in your code:")
    print("""
from utils.motion_interpreter import MotionInterpreter
from motion_dataset.dataset import MotionDataset

# Create dataset and interpreter
dataset = MotionDataset('path/to/associations.txt', 'path/to/dataset/')
interpreter = MotionInterpreter()

# Get and interpret a sample
frame_diff, se3_vec = dataset[0]
interpreter.print_motion_summary(se3_vec, frame_idx=0)

# Or get interpretation dict for programmatic use
interpretation = interpreter.interpret_se3_vector(se3_vec)
print(interpretation['combined_description'])
""")


if __name__ == "__main__":
    main()