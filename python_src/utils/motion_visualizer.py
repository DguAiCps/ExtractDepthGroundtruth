import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Dict, Optional, Tuple
from .motion_interpreter import MotionInterpreter


class MotionVisualizer:
    """Visualizes SE(3) motion data and interpretations."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize motion visualizer.
        
        Args:
            figsize: Default figure size for plots
        """
        self.figsize = figsize
        self.interpreter = MotionInterpreter()
    
    def plot_se3_components(self, se3_vectors: torch.Tensor, title: str = "SE(3) Motion Components") -> plt.Figure:
        """
        Plot translation and rotation components over time.
        
        Args:
            se3_vectors: Tensor of shape (N, 6) containing N SE(3) vectors
            title: Plot title
        
        Returns:
            Matplotlib figure
        """
        if len(se3_vectors.shape) == 1:
            se3_vectors = se3_vectors.unsqueeze(0)
        
        N = se3_vectors.shape[0]
        se3_np = se3_vectors.cpu().numpy()
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=self.figsize, sharex=True)
        
        # Translation components
        ax1.plot(range(N), se3_np[:, 0], 'r-', label='X (right+)', linewidth=2)
        ax1.plot(range(N), se3_np[:, 1], 'g-', label='Y (down+)', linewidth=2)
        ax1.plot(range(N), se3_np[:, 2], 'b-', label='Z (forward+)', linewidth=2)
        ax1.set_ylabel('Translation (m)')
        ax1.set_title(f'{title} - Translation Components')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Rotation components (convert to degrees)
        rotation_deg = np.degrees(se3_np[:, 3:])
        ax2.plot(range(N), rotation_deg[:, 0], 'r--', label='Roll (right+)', linewidth=2)
        ax2.plot(range(N), rotation_deg[:, 1], 'g--', label='Pitch (down+)', linewidth=2)
        ax2.plot(range(N), rotation_deg[:, 2], 'b--', label='Yaw (right+)', linewidth=2)
        ax2.set_ylabel('Rotation (degrees)')
        ax2.set_xlabel('Frame Index')
        ax2.set_title('Rotation Components')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_motion_magnitudes(self, se3_vectors: torch.Tensor, title: str = "Motion Magnitudes") -> plt.Figure:
        """
        Plot translation and rotation magnitudes over time.
        
        Args:
            se3_vectors: Tensor of shape (N, 6) containing N SE(3) vectors
            title: Plot title
        
        Returns:
            Matplotlib figure
        """
        if len(se3_vectors.shape) == 1:
            se3_vectors = se3_vectors.unsqueeze(0)
        
        N = se3_vectors.shape[0]
        se3_np = se3_vectors.cpu().numpy()
        
        # Compute magnitudes
        trans_magnitudes = np.linalg.norm(se3_np[:, :3], axis=1)
        rot_magnitudes = np.linalg.norm(se3_np[:, 3:], axis=1)
        rot_magnitudes_deg = np.degrees(rot_magnitudes)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=self.figsize, sharex=True)
        
        # Translation magnitudes
        ax1.plot(range(N), trans_magnitudes, 'b-', linewidth=2, marker='o', markersize=4)
        ax1.axhline(y=self.interpreter.translation_threshold, color='r', linestyle='--', alpha=0.7, 
                   label=f'Significance threshold ({self.interpreter.translation_threshold}m)')
        ax1.set_ylabel('Translation Magnitude (m)')
        ax1.set_title(f'{title} - Translation')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Rotation magnitudes
        ax2.plot(range(N), rot_magnitudes_deg, 'r-', linewidth=2, marker='s', markersize=4)
        ax2.axhline(y=np.degrees(self.interpreter.rotation_threshold), color='r', linestyle='--', alpha=0.7,
                   label=f'Significance threshold ({np.degrees(self.interpreter.rotation_threshold):.1f}°)')
        ax2.set_ylabel('Rotation Magnitude (degrees)')
        ax2.set_xlabel('Frame Index')
        ax2.set_title('Rotation')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_trajectory_2d(self, se3_vectors: torch.Tensor, title: str = "Camera Trajectory (2D)") -> plt.Figure:
        """
        Plot 2D trajectory from cumulative translations.
        
        Args:
            se3_vectors: Tensor of shape (N, 6) containing N SE(3) vectors
            title: Plot title
        
        Returns:
            Matplotlib figure
        """
        if len(se3_vectors.shape) == 1:
            se3_vectors = se3_vectors.unsqueeze(0)
        
        se3_np = se3_vectors.cpu().numpy()
        translations = se3_np[:, :3]
        
        # Compute cumulative trajectory
        cumulative_pos = np.cumsum(translations, axis=0)
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=self.figsize)
        
        # XY plane (top view)
        ax1.plot(cumulative_pos[:, 0], cumulative_pos[:, 2], 'b-', linewidth=2, marker='o', markersize=3)
        ax1.scatter(0, 0, color='green', s=100, marker='o', label='Start', zorder=5)
        ax1.scatter(cumulative_pos[-1, 0], cumulative_pos[-1, 2], color='red', s=100, marker='x', label='End', zorder=5)
        ax1.set_xlabel('X (right+)')
        ax1.set_ylabel('Z (forward+)')
        ax1.set_title('XZ Plane (Top View)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.axis('equal')
        
        # XZ plane (side view)
        ax2.plot(cumulative_pos[:, 0], -cumulative_pos[:, 1], 'r-', linewidth=2, marker='s', markersize=3)
        ax2.scatter(0, 0, color='green', s=100, marker='o', label='Start', zorder=5)
        ax2.scatter(cumulative_pos[-1, 0], -cumulative_pos[-1, 1], color='red', s=100, marker='x', label='End', zorder=5)
        ax2.set_xlabel('X (right+)')
        ax2.set_ylabel('Y (up+)')
        ax2.set_title('XY Plane (Side View)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.axis('equal')
        
        # YZ plane (front view)
        ax3.plot(-cumulative_pos[:, 1], cumulative_pos[:, 2], 'g-', linewidth=2, marker='^', markersize=3)
        ax3.scatter(0, 0, color='green', s=100, marker='o', label='Start', zorder=5)
        ax3.scatter(-cumulative_pos[-1, 1], cumulative_pos[-1, 2], color='red', s=100, marker='x', label='End', zorder=5)
        ax3.set_xlabel('Y (up+)')
        ax3.set_ylabel('Z (forward+)')
        ax3.set_title('YZ Plane (Front View)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.axis('equal')
        
        # Motion type distribution
        motion_types = [self.interpreter.classify_motion_type(se3_vectors[i]) for i in range(len(se3_vectors))]
        motion_counts = {mtype: motion_types.count(mtype) for mtype in set(motion_types)}
        
        ax4.pie(motion_counts.values(), labels=motion_counts.keys(), autopct='%1.1f%%')
        ax4.set_title('Motion Type Distribution')
        
        plt.suptitle(title, fontsize=14, y=0.98)
        plt.tight_layout()
        return fig
    
    def create_motion_summary_plot(self, se3_vectors: torch.Tensor, frame_indices: Optional[List[int]] = None) -> plt.Figure:
        """
        Create comprehensive motion summary plot.
        
        Args:
            se3_vectors: Tensor of shape (N, 6) containing N SE(3) vectors
            frame_indices: Optional list of frame indices for labeling
        
        Returns:
            Matplotlib figure with multiple subplots
        """
        if len(se3_vectors.shape) == 1:
            se3_vectors = se3_vectors.unsqueeze(0)
        
        N = se3_vectors.shape[0]
        if frame_indices is None:
            frame_indices = list(range(N))
        
        fig = plt.figure(figsize=(16, 12))
        
        # Components plot
        ax1 = plt.subplot(3, 2, (1, 2))
        se3_np = se3_vectors.cpu().numpy()
        ax1.plot(frame_indices, se3_np[:, 0], 'r-', label='X', linewidth=2)
        ax1.plot(frame_indices, se3_np[:, 1], 'g-', label='Y', linewidth=2)
        ax1.plot(frame_indices, se3_np[:, 2], 'b-', label='Z', linewidth=2)
        ax1.set_ylabel('Translation (m)')
        ax1.set_title('Translation Components Over Time')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Magnitudes
        ax2 = plt.subplot(3, 2, 3)
        trans_mags = np.linalg.norm(se3_np[:, :3], axis=1)
        ax2.bar(range(N), trans_mags, alpha=0.7, color='blue')
        ax2.axhline(y=self.interpreter.translation_threshold, color='r', linestyle='--')
        ax2.set_ylabel('Translation (m)')
        ax2.set_title('Translation Magnitudes')
        ax2.grid(True, alpha=0.3)
        
        ax3 = plt.subplot(3, 2, 4)
        rot_mags = np.degrees(np.linalg.norm(se3_np[:, 3:], axis=1))
        ax3.bar(range(N), rot_mags, alpha=0.7, color='red')
        ax3.axhline(y=np.degrees(self.interpreter.rotation_threshold), color='r', linestyle='--')
        ax3.set_ylabel('Rotation (degrees)')
        ax3.set_title('Rotation Magnitudes')
        ax3.grid(True, alpha=0.3)
        
        # Trajectory
        ax4 = plt.subplot(3, 2, 5)
        cumulative = np.cumsum(se3_np[:, :3], axis=0)
        ax4.plot(cumulative[:, 0], cumulative[:, 2], 'b-', marker='o', markersize=4)
        ax4.scatter(0, 0, color='green', s=100, marker='o', label='Start')
        ax4.scatter(cumulative[-1, 0], cumulative[-1, 2], color='red', s=100, marker='x', label='End')
        ax4.set_xlabel('X (right+)')
        ax4.set_ylabel('Z (forward+)')
        ax4.set_title('2D Trajectory (Top View)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.axis('equal')
        
        # Motion types
        ax5 = plt.subplot(3, 2, 6)
        motion_types = [self.interpreter.classify_motion_type(se3_vectors[i]) for i in range(N)]
        motion_counts = {mtype: motion_types.count(mtype) for mtype in set(motion_types)}
        
        colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99', '#ff99cc', '#c2c2f0']
        ax5.pie(motion_counts.values(), labels=[t.replace('_', ' ').title() for t in motion_counts.keys()], 
               autopct='%1.1f%%', colors=colors[:len(motion_counts)])
        ax5.set_title('Motion Type Distribution')
        
        plt.suptitle('Motion Analysis Summary', fontsize=16, y=0.98)
        plt.tight_layout()
        return fig
    
    def print_detailed_analysis(self, se3_vectors: torch.Tensor, max_frames: int = 10) -> None:
        """
        Print detailed analysis of motion sequence.
        
        Args:
            se3_vectors: Tensor of shape (N, 6) containing N SE(3) vectors
            max_frames: Maximum number of individual frames to analyze
        """
        analysis = self.interpreter.analyze_motion_sequence(se3_vectors)
        
        print("\n" + "="*60)
        print("DETAILED MOTION ANALYSIS")
        print("="*60)
        
        print(f"\nSequence Statistics:")
        print(f"  Total frames: {analysis['sequence_length']}")
        print(f"  Average translation: {analysis['statistics']['avg_translation_magnitude']:.4f}m")
        print(f"  Average rotation: {np.degrees(analysis['statistics']['avg_rotation_magnitude']):.2f}°")
        print(f"  Max translation: {analysis['statistics']['max_translation_magnitude']:.4f}m")
        print(f"  Max rotation: {np.degrees(analysis['statistics']['max_rotation_magnitude']):.2f}°")
        print(f"  Total distance traveled: {analysis['statistics']['total_translation_distance']:.4f}m")
        
        print(f"\nMotion Type Distribution:")
        for motion_type, count in analysis['statistics']['motion_type_counts'].items():
            percentage = 100 * count / analysis['sequence_length']
            print(f"  {motion_type.replace('_', ' ').title()}: {count} frames ({percentage:.1f}%)")
        
        # Show detailed analysis for first few frames
        print(f"\nDetailed Frame Analysis (first {min(max_frames, len(se3_vectors))} frames):")
        print("-" * 60)
        
        for i in range(min(max_frames, len(se3_vectors))):
            self.interpreter.print_motion_summary(se3_vectors[i], frame_idx=i)
    
    def plot_3d_trajectory(self, se3_vectors: torch.Tensor, title: str = "3D Camera Trajectory") -> plt.Figure:
        """
        Plot 3D trajectory with camera orientations.
        
        Args:
            se3_vectors: Tensor of shape (N, 6) containing N SE(3) vectors
            title: Plot title
            
        Returns:
            Matplotlib figure with 3D plot
        """
        if len(se3_vectors.shape) == 1:
            se3_vectors = se3_vectors.unsqueeze(0)
        
        se3_np = se3_vectors.cpu().numpy()
        translations = se3_np[:, :3]
        rotations = se3_np[:, 3:]
        
        # Compute cumulative trajectory
        cumulative_pos = np.cumsum(translations, axis=0)
        cumulative_rot = np.cumsum(rotations, axis=0)
        
        # Create 3D plot
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot trajectory path
        ax.plot(cumulative_pos[:, 0], cumulative_pos[:, 1], cumulative_pos[:, 2], 
                'b-', linewidth=2, alpha=0.7, label='Trajectory')
        
        # Plot start and end points
        ax.scatter(0, 0, 0, color='green', s=100, marker='o', label='Start')
        ax.scatter(cumulative_pos[-1, 0], cumulative_pos[-1, 1], cumulative_pos[-1, 2], 
                  color='red', s=100, marker='x', label='End')
        
        # Plot camera orientations (every N frames to avoid clutter)
        step = max(1, len(cumulative_pos) // 10)
        for i in range(0, len(cumulative_pos), step):
            pos = cumulative_pos[i]
            rot = cumulative_rot[i]
            
            # Create camera orientation vectors (simplified)
            # Forward vector (Z-axis)
            forward = 0.05 * np.array([
                np.sin(rot[2]) * np.cos(rot[1]),  # yaw * pitch
                -np.sin(rot[1]),                  # -pitch
                np.cos(rot[2]) * np.cos(rot[1])   # yaw * pitch
            ])
            
            # Plot orientation arrow
            ax.quiver(pos[0], pos[1], pos[2], 
                     forward[0], forward[1], forward[2],
                     color='red', alpha=0.6, arrow_length_ratio=0.3)
        
        # Set labels and title
        ax.set_xlabel('X (right+)')
        ax.set_ylabel('Y (down+)')
        ax.set_zlabel('Z (forward+)')
        ax.set_title(title)
        ax.legend()
        
        # Set equal aspect ratio
        max_range = np.array([cumulative_pos[:, 0].max() - cumulative_pos[:, 0].min(),
                             cumulative_pos[:, 1].max() - cumulative_pos[:, 1].min(),
                             cumulative_pos[:, 2].max() - cumulative_pos[:, 2].min()]).max() / 2.0
        
        mid_x = (cumulative_pos[:, 0].max() + cumulative_pos[:, 0].min()) * 0.5
        mid_y = (cumulative_pos[:, 1].max() + cumulative_pos[:, 1].min()) * 0.5
        mid_z = (cumulative_pos[:, 2].max() + cumulative_pos[:, 2].min()) * 0.5
        
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        return fig
    
    def plot_3d_motion_vectors(self, se3_vectors: torch.Tensor, title: str = "3D Motion Vectors") -> plt.Figure:
        """
        Plot individual motion vectors in 3D space.
        
        Args:
            se3_vectors: Tensor of shape (N, 6) containing N SE(3) vectors
            title: Plot title
            
        Returns:
            Matplotlib figure with 3D motion vectors
        """
        if len(se3_vectors.shape) == 1:
            se3_vectors = se3_vectors.unsqueeze(0)
        
        se3_np = se3_vectors.cpu().numpy()
        translations = se3_np[:, :3]
        
        # Create 3D plot
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot motion vectors from origin
        for i, trans in enumerate(translations):
            color = plt.cm.viridis(i / len(translations))  # Color gradient
            ax.quiver(0, 0, 0, trans[0], trans[1], trans[2],
                     color=color, alpha=0.7, arrow_length_ratio=0.1)
        
        # Set labels and title
        ax.set_xlabel('Translation X (m)')
        ax.set_ylabel('Translation Y (m)')  
        ax.set_zlabel('Translation Z (m)')
        ax.set_title(title)
        
        # Add origin point
        ax.scatter(0, 0, 0, color='red', s=100, marker='o', label='Origin')
        ax.legend()
        
        return fig
    
    def plot_3d_pose_cloud(self, se3_vectors: torch.Tensor, title: str = "SE(3) Pose Cloud") -> plt.Figure:
        """
        Plot poses as points in 3D space colored by motion type.
        
        Args:
            se3_vectors: Tensor of shape (N, 6) containing N SE(3) vectors
            title: Plot title
            
        Returns:
            Matplotlib figure with 3D pose cloud
        """
        if len(se3_vectors.shape) == 1:
            se3_vectors = se3_vectors.unsqueeze(0)
        
        se3_np = se3_vectors.cpu().numpy()
        translations = se3_np[:, :3]
        
        # Classify motion types
        motion_types = [self.interpreter.classify_motion_type(se3_vectors[i]) for i in range(len(se3_vectors))]
        
        # Create color map for motion types
        unique_types = list(set(motion_types))
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_types)))
        type_to_color = {mtype: colors[i] for i, mtype in enumerate(unique_types)}
        
        # Create 3D plot
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot points colored by motion type
        for mtype in unique_types:
            mask = [mt == mtype for mt in motion_types]
            mask_trans = translations[mask]
            
            if len(mask_trans) > 0:
                ax.scatter(mask_trans[:, 0], mask_trans[:, 1], mask_trans[:, 2],
                          c=[type_to_color[mtype]], label=mtype.replace('_', ' ').title(),
                          alpha=0.7, s=50)
        
        # Set labels and title
        ax.set_xlabel('Translation X (m)')
        ax.set_ylabel('Translation Y (m)')
        ax.set_zlabel('Translation Z (m)')
        ax.set_title(title)
        ax.legend()
        
        # Add origin
        ax.scatter(0, 0, 0, color='black', s=100, marker='o', label='Origin')
        
        return fig
    
    def create_3d_motion_analysis(self, se3_vectors: torch.Tensor) -> plt.Figure:
        """
        Create comprehensive 3D motion analysis with multiple subplots.
        
        Args:
            se3_vectors: Tensor of shape (N, 6) containing N SE(3) vectors
            
        Returns:
            Matplotlib figure with multiple 3D subplots
        """
        if len(se3_vectors.shape) == 1:
            se3_vectors = se3_vectors.unsqueeze(0)
        
        se3_np = se3_vectors.cpu().numpy()
        translations = se3_np[:, :3]
        rotations = se3_np[:, 3:]
        
        # Create figure with subplots
        fig = plt.figure(figsize=(18, 12))
        
        # 1. 3D Trajectory
        ax1 = fig.add_subplot(2, 2, 1, projection='3d')
        cumulative_pos = np.cumsum(translations, axis=0)
        ax1.plot(cumulative_pos[:, 0], cumulative_pos[:, 1], cumulative_pos[:, 2], 
                'b-', linewidth=2, alpha=0.7)
        ax1.scatter(0, 0, 0, color='green', s=100, marker='o', label='Start')
        ax1.scatter(cumulative_pos[-1, 0], cumulative_pos[-1, 1], cumulative_pos[-1, 2], 
                   color='red', s=100, marker='x', label='End')
        ax1.set_title('3D Trajectory')
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.legend()
        
        # 2. Translation vectors
        ax2 = fig.add_subplot(2, 2, 2, projection='3d')
        for i, trans in enumerate(translations[::max(1, len(translations)//20)]):  # Sample to avoid clutter
            color = plt.cm.viridis(i / (len(translations)//max(1, len(translations)//20)))
            ax2.quiver(0, 0, 0, trans[0], trans[1], trans[2],
                      color=color, alpha=0.7, arrow_length_ratio=0.1)
        ax2.set_title('Translation Vectors')
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_zlabel('Z (m)')
        
        # 3. Rotation vectors
        ax3 = fig.add_subplot(2, 2, 3, projection='3d')
        for i, rot in enumerate(rotations[::max(1, len(rotations)//20)]):  # Sample to avoid clutter
            color = plt.cm.plasma(i / (len(rotations)//max(1, len(rotations)//20)))
            ax3.quiver(0, 0, 0, rot[0], rot[1], rot[2],
                      color=color, alpha=0.7, arrow_length_ratio=0.1)
        ax3.set_title('Rotation Vectors (rad)')
        ax3.set_xlabel('Roll (rad)')
        ax3.set_ylabel('Pitch (rad)')
        ax3.set_zlabel('Yaw (rad)')
        
        # 4. Motion magnitudes in 3D
        ax4 = fig.add_subplot(2, 2, 4, projection='3d')
        trans_mags = np.linalg.norm(translations, axis=1)
        rot_mags = np.linalg.norm(rotations, axis=1)
        
        # Create time indices
        time_indices = np.arange(len(se3_vectors))
        
        scatter = ax4.scatter(time_indices, trans_mags, rot_mags, 
                            c=trans_mags, cmap='coolwarm', alpha=0.7)
        ax4.set_title('Motion Magnitudes Over Time')
        ax4.set_xlabel('Frame Index')
        ax4.set_ylabel('Translation Magnitude (m)')
        ax4.set_zlabel('Rotation Magnitude (rad)')
        
        plt.colorbar(scatter, ax=ax4, shrink=0.5)
        plt.tight_layout()
        
        return fig
    
    def plot_interactive_3d_trajectory(self, se3_vectors: torch.Tensor, save_html: bool = False, filename: str = "trajectory_3d.html") -> plt.Figure:
        """
        Create an interactive 3D plot (requires plotly for full interactivity, falls back to matplotlib).
        
        Args:
            se3_vectors: Tensor of shape (N, 6) containing N SE(3) vectors
            save_html: Whether to save as interactive HTML file
            filename: HTML filename if saving
            
        Returns:
            Matplotlib figure (or displays plotly if available)
        """
        try:
            import plotly.graph_objects as go
            import plotly.express as px
            
            if len(se3_vectors.shape) == 1:
                se3_vectors = se3_vectors.unsqueeze(0)
            
            se3_np = se3_vectors.cpu().numpy()
            translations = se3_np[:, :3]
            
            # Compute cumulative trajectory
            cumulative_pos = np.cumsum(translations, axis=0)
            
            # Classify motion types for coloring
            motion_types = [self.interpreter.classify_motion_type(se3_vectors[i]) for i in range(len(se3_vectors))]
            
            # Convert motion types to numerical values for coloring
            unique_types = list(set(motion_types))
            type_to_num = {mtype: i for i, mtype in enumerate(unique_types)}
            motion_type_nums = [type_to_num[mtype] for mtype in motion_types]
            
            # Create hover text with motion type info
            hover_text = [f'Position: ({cumulative_pos[i, 0]:.3f}, {cumulative_pos[i, 1]:.3f}, {cumulative_pos[i, 2]:.3f})<br>Frame: {i}<br>Motion: {motion_types[i]}' 
                         for i in range(len(cumulative_pos))]
            
            # Create interactive 3D trajectory
            fig = go.Figure()
            
            # Add trajectory line
            fig.add_trace(go.Scatter3d(
                x=cumulative_pos[:, 0],
                y=cumulative_pos[:, 1], 
                z=cumulative_pos[:, 2],
                mode='lines+markers',
                line=dict(color='blue', width=4),
                marker=dict(size=3, color=motion_type_nums, colorscale='Viridis'),
                name='Trajectory',
                text=hover_text,
                hovertemplate='%{text}<extra></extra>'
            ))
            
            # Add start and end points
            fig.add_trace(go.Scatter3d(
                x=[0], y=[0], z=[0],
                mode='markers',
                marker=dict(size=10, color='green'),
                name='Start'
            ))
            
            fig.add_trace(go.Scatter3d(
                x=[cumulative_pos[-1, 0]], 
                y=[cumulative_pos[-1, 1]], 
                z=[cumulative_pos[-1, 2]],
                mode='markers',
                marker=dict(size=10, color='red', symbol='x'),
                name='End'
            ))
            
            # Update layout
            fig.update_layout(
                title='Interactive 3D Camera Trajectory',
                scene=dict(
                    xaxis_title='X (right+)',
                    yaxis_title='Y (down+)',
                    zaxis_title='Z (forward+)',
                    aspectmode='cube'
                ),
                width=1000,
                height=800
            )
            
            if save_html:
                fig.write_html(filename)
                print(f"Interactive 3D plot saved to {filename}")
            
            fig.show()
            return None  # Plotly handles display
            
        except ImportError:
            print("Plotly not available, falling back to matplotlib 3D")
            return self.plot_3d_trajectory(se3_vectors, "3D Camera Trajectory (matplotlib)")