#ifndef TRAJECTORY_VISUALIZER_H
#define TRAJECTORY_VISUALIZER_H

#include <pangolin/pangolin.h>
#include <Eigen/Core>
#include <vector>
#include <string>

using namespace Eigen;
using namespace std;

class TrajectoryVisualizer {
public:
    TrajectoryVisualizer(int window_width = 1024, int window_height = 768, 
                        const string& format = "timestamp tx ty tz qx qy qz qw");
    ~TrajectoryVisualizer();

    bool LoadTrajectoryFromFile(const string& trajectory_file);
    void AddPose(const Isometry3d& pose);
    void AddPoses(const vector<Isometry3d, Eigen::aligned_allocator<Isometry3d>>& poses);
    void ClearTrajectory();

    void SetWindowTitle(const string& title);
    void SetAxisLength(double length);
    void SetLineWidth(float width);
    void SetTrajectoryColor(float r, float g, float b);
    void SetAxisColors(float r_x, float g_x, float b_x,
                       float r_y, float g_y, float b_y,
                       float r_z, float g_z, float b_z);
    void SetShowStartEndMarkers(bool show);
    void SetMarkerSize(float size);

    void DrawTrajectory();
    void Run();

private:
    void InitializePangolin();
    void DrawPoseAxes(const Isometry3d& pose);
    void DrawTrajectoryLines();
    void DrawStartEndMarkers();
    void ParseFormat(const string& format);

    vector<Isometry3d, Eigen::aligned_allocator<Isometry3d>> poses_;

    int window_width_;
    int window_height_;
    string window_title_;

    double axis_length_;
    float line_width_;

    float trajectory_color_[3];
    float axis_colors_[9]; // RGB for X, Y, Z axes
    
    // Start/End markers
    bool show_start_end_markers_;
    float marker_size_;

    bool pangolin_initialized_;
    pangolin::OpenGlRenderState* s_cam_;
    pangolin::View* d_cam_;
    
    // Format parsing
    string format_string_;
    vector<string> format_fields_;
    int timestamp_idx_, tx_idx_, ty_idx_, tz_idx_;
    int qx_idx_, qy_idx_, qz_idx_, qw_idx_;
};

#endif // TRAJECTORY_VISUALIZER_H
