import os
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class FrameData:
    """Data structure representing a single frame with RGB, depth, and pose information."""

    timestamp_rgb: float
    rgb_file_path: str
    timestamp_depth: float
    depth_file_path: str
    pose_timestamp: float
    tx: float
    ty: float
    tz: float
    qx: float
    qy: float
    qz: float
    qw: float


class DataLoader:
    """Loads and manages frame associations from TUM RGB-D dataset format."""

    def __init__(self, associations_file_path: str, dataset_root_path: str = ""):
        """
        Initialize DataLoader with associations file and optional dataset root path.

        Args:
            associations_file_path: Path to the associations.txt file
            dataset_root_path: Optional root path to prepend to image paths
        """
        self.frames: List[FrameData] = []
        self.dataset_path: str = dataset_root_path

        try:
            with open(associations_file_path, "r") as file:
                for line in file:
                    line = line.strip()

                    # Skip empty lines and comments
                    if not line or line.startswith("#"):
                        continue

                    parts = line.split()
                    if len(parts) >= 12:  # Ensure we have all required fields
                        try:
                            frame = FrameData(
                                timestamp_rgb=float(parts[0]),
                                rgb_file_path=parts[1],
                                timestamp_depth=float(parts[2]),
                                depth_file_path=parts[3],
                                pose_timestamp=float(parts[4]),
                                tx=float(parts[5]),
                                ty=float(parts[6]),
                                tz=float(parts[7]),
                                qx=float(parts[8]),
                                qy=float(parts[9]),
                                qz=float(parts[10]),
                                qw=float(parts[11]),
                            )
                            self.frames.append(frame)
                        except ValueError as e:
                            print(f"Warning: Could not parse line: {line} - {e}")
                    else:
                        print(f"Warning: Could not parse line: {line}")

            print(f"Loaded {len(self.frames)} frame associations")

        except FileNotFoundError:
            print(f"Error: Could not open associations file: {associations_file_path}")
        except Exception as e:
            print(f"Error reading associations file: {e}")

    def load_associations(self) -> bool:
        """
        Check if associations were loaded successfully.

        Returns:
            True if frames were loaded, False otherwise
        """
        return len(self.frames) > 0

    def size(self) -> int:
        """
        Get the number of loaded frames.

        Returns:
            Number of frames
        """
        return len(self.frames)

    def get_frame(self, index: int) -> FrameData:
        """
        Get frame data at the specified index.

        Args:
            index: Frame index

        Returns:
            FrameData object

        Raises:
            IndexError: If index is out of range
        """
        if index >= len(self.frames):
            raise IndexError("Frame index out of range")
        return self.frames[index]

    def get_rgb_path(self, index: int) -> str:
        """
        Get the full RGB image path for the specified frame.

        Args:
            index: Frame index

        Returns:
            Full path to RGB image

        Raises:
            IndexError: If index is out of range
        """
        if index >= len(self.frames):
            raise IndexError("Frame index out of range")

        if not self.dataset_path:
            return self.frames[index].rgb_file_path
        else:
            return os.path.join(self.dataset_path, self.frames[index].rgb_file_path)

    def get_depth_path(self, index: int) -> str:
        """
        Get the full depth image path for the specified frame.

        Args:
            index: Frame index

        Returns:
            Full path to depth image

        Raises:
            IndexError: If index is out of range
        """
        if index >= len(self.frames):
            raise IndexError("Frame index out of range")

        if not self.dataset_path:
            return self.frames[index].depth_file_path
        else:
            return os.path.join(self.dataset_path, self.frames[index].depth_file_path)

    def print_frame_info(self, index: int) -> None:
        """
        Print detailed information about a specific frame.

        Args:
            index: Frame index
        """
        if index >= len(self.frames):
            print(f"Error: Frame index {index} out of range")
            return

        frame = self.frames[index]
        print(f"Frame {index}:")
        print(f"  RGB timestamp: {frame.timestamp_rgb}")
        print(f"  RGB path: {self.get_rgb_path(index)}")
        print(f"  Depth timestamp: {frame.timestamp_depth}")
        print(f"  Depth path: {self.get_depth_path(index)}")
        print(f"  Pose timestamp: {frame.pose_timestamp}")
        print(f"  Position: ({frame.tx}, {frame.ty}, {frame.tz})")
        print(f"  Quaternion: ({frame.qx}, {frame.qy}, {frame.qz}, {frame.qw})")

    def get_all_frames(self) -> List[FrameData]:
        """
        Get all loaded frames.

        Returns:
            List of all FrameData objects
        """
        return self.frames
