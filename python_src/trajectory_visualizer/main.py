#!/usr/bin/env python3

import argparse
import os
import sys
from trajectory_visualizer import TrajectoryVisualizer


def main():
    parser = argparse.ArgumentParser(description='Visualize trajectory from dataset file')
    
    parser.add_argument(
        'dataset_path', 
        nargs='?',
        default='~/extract_depth_groundtruth/datasets/TUM/rgbd_dataset_freiburg2_pioneer_360/final_associations.txt',
        help='Path to trajectory dataset file (default: %(default)s)'
    )
    
    parser.add_argument(
        '--format', 
        default='depth_timestamp depth_path rgb_timestamp rgb_path pose_timestamp tx ty tz qx qy qz qw',
        help='Format string for trajectory file columns (default: %(default)s)'
    )
    
    parser.add_argument(
        '--window-width', 
        type=int, 
        default=1024,
        help='Visualization window width (default: %(default)s)'
    )
    
    parser.add_argument(
        '--window-height', 
        type=int, 
        default=768,
        help='Visualization window height (default: %(default)s)'
    )
    
    parser.add_argument(
        '--title', 
        default='Trajectory Viewer',
        help='Window title (default: %(default)s)'
    )
    
    parser.add_argument(
        '--axis-length', 
        type=float, 
        default=0.1,
        help='Length of coordinate axes (default: %(default)s)'
    )
    
    parser.add_argument(
        '--line-width', 
        type=float, 
        default=2.0,
        help='Trajectory line width (default: %(default)s)'
    )
    
    parser.add_argument(
        '--trajectory-color', 
        nargs=3, 
        type=float, 
        default=[0.0, 0.0, 0.0],
        metavar=('R', 'G', 'B'),
        help='Trajectory color as RGB values (0-1) (default: %(default)s)'
    )
    
    parser.add_argument(
        '--no-markers', 
        action='store_true',
        help='Disable start/end markers'
    )
    
    parser.add_argument(
        '--marker-size', 
        type=float, 
        default=0.02,
        help='Size of start/end markers (default: %(default)s)'
    )
    
    parser.add_argument(
        '--static', 
        action='store_true',
        help='Show static visualization instead of interactive loop'
    )
    
    parser.add_argument(
        '--plot-2d', 
        choices=['xy', 'xz', 'yz'],
        help='Show 2D trajectory plot in specified plane'
    )
    
    args = parser.parse_args()
    
    # Expand user path
    dataset_path = os.path.expanduser(args.dataset_path)
    
    # Check if file exists
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset file not found: {dataset_path}")
        sys.exit(1)
    
    print(f"Loading trajectory from: {dataset_path}")
    print(f"Using format: {args.format}")
    print()
    
    # Create visualizer
    visualizer = TrajectoryVisualizer(
        window_width=args.window_width,
        window_height=args.window_height,
        format_str=args.format
    )
    
    # Configure visualizer
    visualizer.set_window_title(args.title)
    visualizer.set_axis_length(args.axis_length)
    visualizer.set_line_width(args.line_width)
    visualizer.set_trajectory_color(*args.trajectory_color)
    visualizer.set_show_start_end_markers(not args.no_markers)
    visualizer.set_marker_size(args.marker_size)
    
    # Load trajectory
    if not visualizer.load_trajectory_from_file(dataset_path):
        print("Failed to load trajectory data!")
        sys.exit(1)
    
    print(f"Successfully loaded {len(visualizer.poses)} poses")
    print()
    
    # Show visualization based on options
    try:
        if args.plot_2d:
            print(f"Showing 2D plot in {args.plot_2d} plane...")
            visualizer.plot_2d_trajectory(args.plot_2d)
        elif args.static:
            print("Showing static 3D visualization...")
            visualizer.show_static()
        else:
            print("Starting interactive 3D visualization...")
            print("Close the window or press Ctrl+C to exit")
            visualizer.run()
    except KeyboardInterrupt:
        print("\nVisualization interrupted by user")
    except Exception as e:
        print(f"Error during visualization: {e}")
        sys.exit(1)
    
    print("Visualization complete")


if __name__ == '__main__':
    main()