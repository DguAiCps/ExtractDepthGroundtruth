#include <iostream>
#include <string>
#include "TrajectoryVisualizer.h"

using namespace std;

void printUsage(const string& program_name) {
    cout << "Usage: " << program_name << " [trajectory_file]" << endl;
    cout << "  trajectory_file: Path to trajectory file (default: datasets/TrajectoryExample/trajectory.txt)" << endl;
    cout << endl;
    cout << "Trajectory file format:" << endl;
    cout << "  time tx ty tz qx qy qz qw" << endl;
    cout << "  where (tx,ty,tz) is translation and (qx,qy,qz,qw) is quaternion" << endl;
}

int main(int argc, char** argv) {
    string trajectory_file = "datasets/TrajectoryExample/trajectory.txt"; // default

    // Parse command line arguments
    if (argc > 2) {
        printUsage(argv[0]);
        return 1;
    } else if (argc == 2) {
        string arg = argv[1];
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        }
        trajectory_file = arg;
    }

    cout << "Trajectory Visualizer" << endl;
    cout << "Using trajectory file: " << trajectory_file << endl;
    cout << endl;

    // Create trajectory visualizer with complex format (automatically skips non-pose fields)
    TrajectoryVisualizer visualizer(1024, 1024, "timestamp_rgb rgb_path timestamp_depth depth_path timestamp tx ty tz qx qy qz qw");
    // TrajectoryVisualizer visualizer(1024, 1024, "timestamp tx ty tz qx qy qz qw");

    visualizer.SetWindowTitle("Trajectory Viewer - " + trajectory_file);
    visualizer.SetAxisLength(0.0001);
    visualizer.SetMarkerSize(0.01f);  // Set marker size (adjust as needed)

    // Load trajectory from file
    if (!visualizer.LoadTrajectoryFromFile(trajectory_file)) {
        cout << "Failed to load trajectory file: " << trajectory_file << endl;
        cout << "Please check if the file exists and has the correct format." << endl;
        return 1;
    }
    //
    // cout << "Controls:" << endl;
    cout << "- Left click + drag: Rotate view" << endl;
    cout << "- Right click + drag: Pan view" << endl;
    cout << "- Scroll wheel: Zoom in/out" << endl;
    cout << "- Press 'q' or close window to exit" << endl;
    cout << endl;

    // Run visualization
    visualizer.Run();

    cout << "Visualization closed. Exiting..." << endl;
    return 0;
}
