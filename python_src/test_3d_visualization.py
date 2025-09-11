#!/usr/bin/env python3
"""
Test script for 3D motion visualization.

This script demonstrates the 3D visualization capabilities of the motion visualizer.
"""

import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

# Add current directory to path for imports
sys.path.append(os.path.dirname(__file__))

from utils.motion_visualizer import MotionVisualizer
from motion_dataset.dataset import MotionDataset


def demo_3d_visualizations():
    """Demonstrate various 3D visualization options."""
    print("3D Motion Visualization Demo")
    print("=" * 60)
    
    visualizer = MotionVisualizer()
    
    # Create synthetic motion data for demonstration
    print("\nGenerating synthetic motion sequence...")
    se3_vectors = generate_demo_trajectory()
    
    print(f"Generated {len(se3_vectors)} motion vectors")
    
    # 1. Basic 3D trajectory
    print("\n1. Creating 3D trajectory plot...")
    fig1 = visualizer.plot_3d_trajectory(se3_vectors, "Demo 3D Camera Trajectory")
    
    # 2. Motion vectors in 3D
    print("2. Creating 3D motion vectors plot...")
    fig2 = visualizer.plot_3d_motion_vectors(se3_vectors, "Demo Motion Vectors")
    
    # 3. Pose cloud colored by motion type
    print("3. Creating 3D pose cloud plot...")
    fig3 = visualizer.plot_3d_pose_cloud(se3_vectors, "Demo SE(3) Pose Cloud")
    
    # 4. Comprehensive 3D analysis
    print("4. Creating comprehensive 3D motion analysis...")
    fig4 = visualizer.create_3d_motion_analysis(se3_vectors)
    
    # 5. Interactive 3D (if plotly available)
    print("5. Creating interactive 3D trajectory...")
    try:
        visualizer.plot_interactive_3d_trajectory(se3_vectors, save_html=True, filename="demo_trajectory.html")
        print("   Interactive plot saved as demo_trajectory.html")
    except Exception as e:
        print(f"   Interactive plot failed: {e}")
    
    # Show all matplotlib plots
    plt.show()
    
    return fig1, fig2, fig3, fig4


def demo_real_dataset_3d():
    """Demonstrate 3D visualization with real dataset."""
    print("\n" + "=" * 60)
    print("REAL DATASET 3D VISUALIZATION")
    print("=" * 60)
    
    # Try to load real dataset
    dataset_path = "datasets/TUM/rgbd_dataset_freiburg2_pioneer_360"
    associations_file = os.path.join(dataset_path, "final_associations.txt")
    
    if not os.path.exists(associations_file):
        print(f"Real dataset not found at {associations_file}")
        print("Skipping real dataset visualization...")
        return None
    
    try:
        # Create dataset
        dataset = MotionDataset(
            associations_file=associations_file,
            dataset_root=dataset_path,
            device='cpu',
            use_relative_poses=True
        )
        
        print(f"Loaded dataset with {len(dataset)} samples")
        
        # Get first N samples
        num_samples = min(50, len(dataset))  # Don't visualize too many points
        se3_vectors = []
        
        print(f"Extracting {num_samples} motion vectors...")
        for i in range(num_samples):
            _, se3_vec = dataset[i]
            se3_vectors.append(se3_vec)
        
        se3_batch = torch.stack(se3_vectors)
        
        # Create visualizations
        visualizer = MotionVisualizer()
        
        print("Creating 3D trajectory from real data...")
        fig1 = visualizer.plot_3d_trajectory(se3_batch, "Real TUM Dataset 3D Trajectory")
        
        print("Creating comprehensive 3D analysis...")
        fig2 = visualizer.create_3d_motion_analysis(se3_batch)
        
        print("Creating interactive 3D trajectory...")
        try:
            visualizer.plot_interactive_3d_trajectory(se3_batch, save_html=True, filename="real_trajectory.html")
            print("Interactive plot saved as real_trajectory.html")
        except Exception as e:
            print(f"Interactive plot failed: {e}")
        
        plt.show()
        return fig1, fig2
        
    except Exception as e:
        print(f"Error loading real dataset: {e}")
        return None


def generate_demo_trajectory() -> torch.Tensor:
    """Generate a realistic demo trajectory for visualization."""
    
    # Create a sequence that simulates camera movement
    se3_vectors = []
    
    # Phase 1: Move forward while turning slightly right
    for i in range(20):
        t = i / 20.0
        se3_vec = torch.tensor([
            0.02 * t,              # slight right drift
            0.01 * (t - 0.5)**2,   # slight up-down motion
            0.1,                   # forward motion
            0.02 * np.sin(t * 3.14),  # roll oscillation
            0.01 * np.sin(t * 6.28),  # pitch oscillation  
            0.05                   # slight right turn
        ])
        se3_vectors.append(se3_vec)
    
    # Phase 2: Turn left while moving
    for i in range(15):
        t = i / 15.0
        se3_vec = torch.tensor([
            -0.03,                 # move left
            0.005,                 # slight down
            0.08,                  # slower forward
            0.0,                   # no roll
            0.0,                   # no pitch
            -0.08                  # turn left
        ])
        se3_vectors.append(se3_vec)
    
    # Phase 3: Complex motion with all 6 DOF
    for i in range(25):
        t = i / 25.0
        se3_vec = torch.tensor([
            0.05 * np.sin(t * 6.28),      # oscillating left-right
            0.03 * np.cos(t * 4.0),       # oscillating up-down
            0.06 + 0.02 * np.sin(t * 2),  # varying forward speed
            0.04 * np.sin(t * 8),         # roll motion
            0.03 * np.cos(t * 6),         # pitch motion
            0.02 * np.sin(t * 4)          # yaw motion
        ])
        se3_vectors.append(se3_vec)
    
    # Phase 4: Spiral motion
    for i in range(30):
        t = i / 30.0 * 2 * 3.14159  # full circle
        radius = 0.05
        se3_vec = torch.tensor([
            radius * np.cos(t),    # circular X motion
            radius * np.sin(t),    # circular Y motion  
            0.04,                  # forward motion
            0.01 * np.sin(t * 2),  # roll
            0.01 * np.cos(t * 2),  # pitch
            0.03                   # constant turn
        ])
        se3_vectors.append(se3_vec)
    
    return torch.stack(se3_vectors)


def visualize_trained_model_predictions():
    """Load and visualize predictions from a trained model."""
    print("\n" + "=" * 60)
    print("TRAINED MODEL PREDICTIONS VISUALIZATION")
    print("=" * 60)
    
    # This would load your trained model and make predictions
    # For now, we'll simulate some realistic predictions
    
    print("Generating simulated model predictions...")
    
    # Simulate model predictions (with some noise to make it realistic)
    true_motions = generate_demo_trajectory()
    
    # Add some prediction noise
    noise_scale = 0.01
    predicted_motions = true_motions + torch.randn_like(true_motions) * noise_scale
    
    visualizer = MotionVisualizer()
    
    # Compare true vs predicted trajectories
    fig = plt.figure(figsize=(18, 8))
    
    # True trajectory
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    true_pos = torch.cumsum(true_motions[:, :3], dim=0).numpy()
    ax1.plot(true_pos[:, 0], true_pos[:, 1], true_pos[:, 2], 
             'b-', linewidth=3, label='Ground Truth', alpha=0.8)
    ax1.scatter(0, 0, 0, color='green', s=100, marker='o', label='Start')
    ax1.scatter(true_pos[-1, 0], true_pos[-1, 1], true_pos[-1, 2], 
               color='red', s=100, marker='x', label='End')
    ax1.set_title('Ground Truth Trajectory')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.legend()
    
    # Predicted trajectory
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    pred_pos = torch.cumsum(predicted_motions[:, :3], dim=0).numpy()
    ax2.plot(pred_pos[:, 0], pred_pos[:, 1], pred_pos[:, 2], 
             'r--', linewidth=3, label='Predicted', alpha=0.8)
    ax2.plot(true_pos[:, 0], true_pos[:, 1], true_pos[:, 2], 
             'b-', linewidth=2, label='Ground Truth', alpha=0.5)
    ax2.scatter(0, 0, 0, color='green', s=100, marker='o', label='Start')
    ax2.set_title('Prediction vs Ground Truth')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_zlabel('Z (m)')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()
    
    # Compute and display error statistics
    errors = torch.abs(predicted_motions - true_motions)
    trans_errors = errors[:, :3]
    rot_errors = errors[:, 3:]
    
    print(f"\nPrediction Error Analysis:")
    print(f"  Translation MAE: {trans_errors.mean():.4f}m")
    print(f"  Rotation MAE: {torch.rad2deg(rot_errors.mean()):.2f}°")
    print(f"  Max translation error: {trans_errors.max():.4f}m")
    print(f"  Max rotation error: {torch.rad2deg(rot_errors.max()):.2f}°")
    
    return fig


def main():
    # """Main function to run all 3D visualization demos."""
    
    # print("3D Motion Visualization Test Suite")
    # print("This demonstrates various 3D visualization capabilities")
    # print("for motion estimation and camera trajectory analysis.\n")
    
    # Demo synthetic data visualizations
    # demo_3d_visualizations()
    
    # Try real dataset visualization
    demo_real_dataset_3d()
    
#     # Simulate model prediction visualization
#     # visualize_trained_model_predictions()
    
#     print("\n" + "=" * 60)
#     print("3D VISUALIZATION DEMO COMPLETE!")
#     print("=" * 60)
    
#     print("\nAvailable 3D visualization methods:")
#     print("1. plot_3d_trajectory() - Basic 3D trajectory with orientations")
#     print("2. plot_3d_motion_vectors() - Individual motion vectors from origin")
#     print("3. plot_3d_pose_cloud() - Points colored by motion type")
#     print("4. create_3d_motion_analysis() - Comprehensive 4-panel analysis")
#     print("5. plot_interactive_3d_trajectory() - Interactive with plotly")
    
#     print("\nTo use in your code:")
#     print("""
# from utils.motion_visualizer import MotionVisualizer

# # Load your SE(3) vectors (N, 6 tensor)
# se3_vectors = your_model_predictions  # or dataset motions

# # Create visualizer
# visualizer = MotionVisualizer()

# # Create 3D plots
# fig1 = visualizer.plot_3d_trajectory(se3_vectors)
# fig2 = visualizer.create_3d_motion_analysis(se3_vectors) 

# # Interactive (requires plotly: pip install plotly)
# visualizer.plot_interactive_3d_trajectory(se3_vectors, save_html=True)

# plt.show()
# """)


if __name__ == '__main__':
    main()