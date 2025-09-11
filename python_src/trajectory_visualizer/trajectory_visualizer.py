import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation
import time
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class TrajectoryVisualizer:
    def __init__(self, window_width: int = 1024, window_height: int = 768, 
                 format_str: str = "timestamp tx ty tz qx qy qz qw"):
        """
        Initialize TrajectoryVisualizer
        
        Args:
            window_width: Window width in pixels
            window_height: Window height in pixels  
            format_str: Format string describing trajectory file columns
        """
        self.window_width = window_width
        self.window_height = window_height
        self.window_title = "Trajectory Viewer"
        self.axis_length = 0.1
        self.line_width = 2.0
        
        # Colors
        self.trajectory_color = np.array([0.0, 0.0, 0.0])  # Black
        self.axis_colors = np.array([
            [1.0, 0.0, 0.0],  # X-axis: red
            [0.0, 1.0, 0.0],  # Y-axis: green  
            [0.0, 0.0, 1.0]   # Z-axis: blue
        ])
        
        # Start/End markers
        self.show_start_end_markers = True
        self.marker_size = 0.02
        
        # Visualization state
        self.vis_initialized = False
        self.vis = None
        
        # Trajectory data
        self.poses = []  # List of 4x4 transformation matrices
        
        # Format parsing
        self.format_string = format_str
        self.format_fields = []
        self.timestamp_idx = -1
        self.tx_idx = -1
        self.ty_idx = -1 
        self.tz_idx = -1
        self.qx_idx = -1
        self.qy_idx = -1
        self.qz_idx = -1
        self.qw_idx = -1
        
        self._parse_format(format_str)
    
    def _parse_format(self, format_str: str) -> None:
        """Parse the format string to identify column indices"""
        # Initialize indices to -1 (not found)
        self.timestamp_idx = self.tx_idx = self.ty_idx = self.tz_idx = -1
        self.qx_idx = self.qy_idx = self.qz_idx = self.qw_idx = -1
        
        # Clear and parse format fields
        self.format_fields = format_str.split()
        
        used_fields = []
        skipped_fields = []
        
        for index, field in enumerate(self.format_fields):
            field_used = False
            
            # Map field names to indices
            if field in ["timestamp", "time"]:
                self.timestamp_idx = index
                field_used = True
            elif field == "tx":
                self.tx_idx = index
                field_used = True
            elif field == "ty":
                self.ty_idx = index
                field_used = True
            elif field == "tz":
                self.tz_idx = index
                field_used = True
            elif field == "qx":
                self.qx_idx = index
                field_used = True
            elif field == "qy":
                self.qy_idx = index
                field_used = True
            elif field == "qz":
                self.qz_idx = index
                field_used = True
            elif field == "qw":
                self.qw_idx = index
                field_used = True
            
            if field_used:
                used_fields.append(f"{field}(col {index})")
            else:
                skipped_fields.append(f"{field}(col {index})")
        
        # Report parsing results
        print("Format parsing results:")
        print(f"  Total fields: {len(self.format_fields)}")
        print(f"  Used for visualization: {', '.join(used_fields)}")
        
        if skipped_fields:
            print(f"  Skipped fields: {', '.join(skipped_fields)}")
        
        # Validate that all required fields are present
        if (self.tx_idx == -1 or self.ty_idx == -1 or self.tz_idx == -1 or
            self.qx_idx == -1 or self.qy_idx == -1 or self.qz_idx == -1 or self.qw_idx == -1):
            print("Error: Format string missing required pose fields!")
            print("Required: tx, ty, tz, qx, qy, qz, qw")
            print(f"Format: {format_str}")
        print()
    
    def load_trajectory_from_file(self, trajectory_file: str) -> bool:
        """Load trajectory from file"""
        try:
            with open(trajectory_file, 'r') as f:
                lines = f.readlines()
        except FileNotFoundError:
            print(f"Cannot find trajectory file at {trajectory_file}")
            return False
        
        self.poses = []
        line_count = 0
        skipped_lines = 0
        
        for line in lines:
            line_count += 1
            line = line.strip()
            if not line:
                continue
            
            tokens = line.split()
            
            # Debug: show first few lines
            if line_count <= 3:
                print(f"Line {line_count}: Found {len(tokens)} tokens, expected {len(self.format_fields)}")
            
            # Check if we have enough values
            if len(tokens) < len(self.format_fields):
                skipped_lines += 1
                continue
            
            # Convert tokens to floats, skipping non-numeric fields
            values = [0.0] * len(tokens)
            parse_error = False
            
            for i, token in enumerate(tokens):
                # Try to convert all tokens to float, but only fail on required pose fields
                try:
                    values[i] = float(token)
                except ValueError:
                    # Only consider it an error if this is a required pose field
                    if i in [self.tx_idx, self.ty_idx, self.tz_idx,
                            self.qx_idx, self.qy_idx, self.qz_idx, self.qw_idx, self.timestamp_idx]:
                        parse_error = True
                        if line_count <= 3:
                            print(f"  Parse error at token {i}: '{token}'")
                        break
                    # For non-pose fields (like image paths), just keep as 0.0
            
            if parse_error:
                skipped_lines += 1
                continue
            
            # Extract pose data according to format
            tx = values[self.tx_idx] if self.tx_idx >= 0 else 0.0
            ty = values[self.ty_idx] if self.ty_idx >= 0 else 0.0
            tz = values[self.tz_idx] if self.tz_idx >= 0 else 0.0
            qx = values[self.qx_idx] if self.qx_idx >= 0 else 0.0
            qy = values[self.qy_idx] if self.qy_idx >= 0 else 0.0
            qz = values[self.qz_idx] if self.qz_idx >= 0 else 0.0
            qw = values[self.qw_idx] if self.qw_idx >= 0 else 1.0
            
            # Create 4x4 transformation matrix
            transform = np.eye(4)
            transform[:3, 3] = [tx, ty, tz]
            
            # Convert quaternion to rotation matrix
            rotation = Rotation.from_quat([qx, qy, qz, qw])
            transform[:3, :3] = rotation.as_matrix()
            
            self.poses.append(transform)
        
        if skipped_lines > 0:
            print(f"Skipped {skipped_lines} lines due to parsing errors or insufficient fields.")
        
        print(f"Read total {len(self.poses)} pose entries using format: {self.format_string}")
        return True
    
    def add_pose(self, pose: np.ndarray) -> None:
        """Add a single pose (4x4 transformation matrix)"""
        self.poses.append(pose.copy())
    
    def add_poses(self, poses: List[np.ndarray]) -> None:
        """Add multiple poses"""
        self.poses.extend([pose.copy() for pose in poses])
    
    def clear_trajectory(self) -> None:
        """Clear all trajectory data"""
        self.poses = []
    
    def set_window_title(self, title: str) -> None:
        """Set window title"""
        self.window_title = title
    
    def set_axis_length(self, length: float) -> None:
        """Set coordinate axis length"""
        self.axis_length = length
    
    def set_line_width(self, width: float) -> None:
        """Set trajectory line width"""
        self.line_width = width
    
    def set_trajectory_color(self, r: float, g: float, b: float) -> None:
        """Set trajectory line color"""
        self.trajectory_color = np.array([r, g, b])
    
    def set_axis_colors(self, r_x: float, g_x: float, b_x: float,
                       r_y: float, g_y: float, b_y: float,
                       r_z: float, g_z: float, b_z: float) -> None:
        """Set axis colors for X, Y, Z"""
        self.axis_colors = np.array([
            [r_x, g_x, b_x],
            [r_y, g_y, b_y], 
            [r_z, g_z, b_z]
        ])
    
    def set_show_start_end_markers(self, show: bool) -> None:
        """Enable/disable start and end markers"""
        self.show_start_end_markers = show
    
    def set_marker_size(self, size: float) -> None:
        """Set marker size"""
        self.marker_size = size
    
    def _initialize_visualizer(self) -> None:
        """Initialize Open3D visualizer"""
        if self.vis_initialized:
            return
        
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(self.window_title, self.window_width, self.window_height)
        
        # Set rendering options
        render_option = self.vis.get_render_option()
        render_option.background_color = np.array([1.0, 1.0, 1.0])  # White background
        render_option.line_width = self.line_width
        
        self.vis_initialized = True
    
    def _create_coordinate_frame(self, pose: np.ndarray) -> o3d.geometry.LineSet:
        """Create coordinate frame at given pose"""
        # Origin point
        origin = pose[:3, 3]
        
        # Axis endpoints
        x_end = pose @ np.array([self.axis_length, 0, 0, 1])
        y_end = pose @ np.array([0, self.axis_length, 0, 1])
        z_end = pose @ np.array([0, 0, self.axis_length, 1])
        
        # Create line set
        points = [origin, x_end[:3], y_end[:3], z_end[:3]]
        lines = [[0, 1], [0, 2], [0, 3]]  # From origin to each axis
        colors = [self.axis_colors[0], self.axis_colors[1], self.axis_colors[2]]
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set
    
    def _create_trajectory_lines(self) -> Optional[o3d.geometry.LineSet]:
        """Create trajectory line set"""
        if len(self.poses) < 2:
            return None
        
        # Extract positions from poses
        points = [pose[:3, 3] for pose in self.poses]
        
        # Create line connections
        lines = [[i, i + 1] for i in range(len(points) - 1)]
        
        # Create line set
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        
        # Set uniform color for all lines
        colors = [self.trajectory_color for _ in range(len(lines))]
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set
    
    def _create_start_end_markers(self) -> List[o3d.geometry.TriangleMesh]:
        """Create start (sphere) and end (cube) markers"""
        if not self.show_start_end_markers or not self.poses:
            return []
        
        markers = []
        
        # Start marker (green sphere)
        start_pos = self.poses[0][:3, 3]
        start_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=self.marker_size)
        start_sphere.translate(start_pos)
        start_sphere.paint_uniform_color([0.0, 1.0, 0.0])  # Green
        markers.append(start_sphere)
        
        # End marker (red cube)
        end_pos = self.poses[-1][:3, 3]
        end_cube = o3d.geometry.TriangleMesh.create_box(
            width=2*self.marker_size, 
            height=2*self.marker_size, 
            depth=2*self.marker_size
        )
        end_cube.translate(end_pos - self.marker_size)
        end_cube.paint_uniform_color([1.0, 0.0, 0.0])  # Red
        markers.append(end_cube)
        
        return markers
    
    def draw_trajectory(self) -> None:
        """Draw the trajectory in Open3D visualizer"""
        if not self.vis_initialized:
            self._initialize_visualizer()
        
        # Clear previous geometries
        self.vis.clear_geometries()
        
        if self.poses:
            # Add coordinate frames for each pose
            for pose in self.poses:
                coord_frame = self._create_coordinate_frame(pose)
                self.vis.add_geometry(coord_frame)
            
            # Add trajectory lines
            trajectory_lines = self._create_trajectory_lines()
            if trajectory_lines:
                self.vis.add_geometry(trajectory_lines)
            
            # Add start/end markers
            markers = self._create_start_end_markers()
            for marker in markers:
                self.vis.add_geometry(marker)
        else:
            # Draw origin coordinate frame when no trajectory is loaded
            origin_frame = self._create_coordinate_frame(np.eye(4))
            origin_frame.scale(10.0, center=np.array([0, 0, 0]))  # Make larger
            self.vis.add_geometry(origin_frame)
        
        # Update visualization
        self.vis.poll_events()
        self.vis.update_renderer()
    
    def run(self) -> None:
        """Run the visualizer in a loop"""
        if not self.vis_initialized:
            self._initialize_visualizer()
        
        while True:
            self.draw_trajectory()
            
            # Check if window should close
            if not self.vis.poll_events():
                break
            
            time.sleep(0.005)  # Sleep 5ms
        
        self.vis.destroy_window()
    
    def show_static(self) -> None:
        """Show trajectory in a static window (blocking)"""
        if not self.vis_initialized:
            self._initialize_visualizer()
        
        self.draw_trajectory()
        self.vis.run()
        self.vis.destroy_window()
    
    def plot_2d_trajectory(self, plane: str = 'xy') -> None:
        """Plot 2D projection of trajectory using matplotlib"""
        if not self.poses:
            print("No trajectory data to plot")
            return
        
        # Extract positions
        positions = np.array([pose[:3, 3] for pose in self.poses])
        
        # Select plane
        if plane == 'xy':
            x, y = positions[:, 0], positions[:, 1]
            xlabel, ylabel = 'X', 'Y'
        elif plane == 'xz':
            x, y = positions[:, 0], positions[:, 2]
            xlabel, ylabel = 'X', 'Z'
        elif plane == 'yz':
            x, y = positions[:, 1], positions[:, 2]
            xlabel, ylabel = 'Y', 'Z'
        else:
            raise ValueError("Plane must be 'xy', 'xz', or 'yz'")
        
        # Create plot
        plt.figure(figsize=(10, 8))
        plt.plot(x, y, color=self.trajectory_color, linewidth=self.line_width)
        
        # Add start/end markers
        if self.show_start_end_markers:
            plt.scatter(x[0], y[0], color='green', s=100, marker='o', label='Start', zorder=5)
            plt.scatter(x[-1], y[-1], color='red', s=100, marker='s', label='End', zorder=5)
            plt.legend()
        
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(f'Trajectory - {plane.upper()} Plane')
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        plt.show()