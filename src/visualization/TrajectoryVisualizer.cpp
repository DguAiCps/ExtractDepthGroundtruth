#include "TrajectoryVisualizer.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <unistd.h>
#include <cmath>
#include <GL/gl.h>

TrajectoryVisualizer::TrajectoryVisualizer(int window_width, int window_height, const string& format)
    : window_width_(window_width), window_height_(window_height),
      window_title_("Trajectory Viewer"), axis_length_(0.1), line_width_(2.0f),
      show_start_end_markers_(true), marker_size_(0.02f),
      pangolin_initialized_(false), s_cam_(nullptr), d_cam_(nullptr),
      format_string_(format) {
    // Set default trajectory color (black)
    trajectory_color_[0] = 0.0f;
    trajectory_color_[1] = 0.0f;
    trajectory_color_[2] = 0.0f;

    // Set default axis colors (RGB for X, Y, Z)
    axis_colors_[0] = 1.0f;
    axis_colors_[1] = 0.0f;
    axis_colors_[2] = 0.0f; // X-axis: red
    axis_colors_[3] = 0.0f;
    axis_colors_[4] = 1.0f;
    axis_colors_[5] = 0.0f; // Y-axis: green
    axis_colors_[6] = 0.0f;
    axis_colors_[7] = 0.0f;
    axis_colors_[8] = 1.0f; // Z-axis: blue

    // Parse the format string
    ParseFormat(format_string_);
}

TrajectoryVisualizer::~TrajectoryVisualizer() {
    if (s_cam_) delete s_cam_;
    if (d_cam_) delete d_cam_;
}

void TrajectoryVisualizer::ParseFormat(const string& format) {
    // Initialize indices to -1 (not found)
    timestamp_idx_ = tx_idx_ = ty_idx_ = tz_idx_ = -1;
    qx_idx_ = qy_idx_ = qz_idx_ = qw_idx_ = -1;

    // Clear and parse format fields
    format_fields_.clear();
    stringstream ss(format);
    string field;
    int index = 0;

    vector<string> used_fields;
    vector<string> skipped_fields;

    while (ss >> field) {
        format_fields_.push_back(field);

        bool field_used = false;

        // Map field names to indices
        if (field == "timestamp" || field == "time") {
            timestamp_idx_ = index;
            field_used = true;
        } else if (field == "tx") {
            tx_idx_ = index;
            field_used = true;
        } else if (field == "ty") {
            ty_idx_ = index;
            field_used = true;
        } else if (field == "tz") {
            tz_idx_ = index;
            field_used = true;
        } else if (field == "qx") {
            qx_idx_ = index;
            field_used = true;
        } else if (field == "qy") {
            qy_idx_ = index;
            field_used = true;
        } else if (field == "qz") {
            qz_idx_ = index;
            field_used = true;
        } else if (field == "qw") {
            qw_idx_ = index;
            field_used = true;
        }

        if (field_used) {
            used_fields.push_back(field + "(col " + to_string(index) + ")");
        } else {
            skipped_fields.push_back(field + "(col " + to_string(index) + ")");
        }

        index++;
    }

    // Report parsing results
    cout << "Format parsing results:" << endl;
    cout << "  Total fields: " << format_fields_.size() << endl;
    cout << "  Used for visualization: ";
    for (size_t i = 0; i < used_fields.size(); i++) {
        cout << used_fields[i];
        if (i < used_fields.size() - 1) cout << ", ";
    }
    cout << endl;

    if (!skipped_fields.empty()) {
        cout << "  Skipped fields: ";
        for (size_t i = 0; i < skipped_fields.size(); i++) {
            cout << skipped_fields[i];
            if (i < skipped_fields.size() - 1) cout << ", ";
        }
        cout << endl;
    }

    // Validate that all required fields are present
    if (tx_idx_ == -1 || ty_idx_ == -1 || tz_idx_ == -1 ||
        qx_idx_ == -1 || qy_idx_ == -1 || qz_idx_ == -1 || qw_idx_ == -1) {
        cout << "Error: Format string missing required pose fields!" << endl;
        cout << "Required: tx, ty, tz, qx, qy, qz, qw" << endl;
        cout << "Format: " << format << endl;
    }
    cout << endl;
}

bool TrajectoryVisualizer::LoadTrajectoryFromFile(const string& trajectory_file) {
    ifstream fin(trajectory_file);
    if (!fin) {
        cout << "Cannot find trajectory file at " << trajectory_file << endl;
        return false;
    }

    poses_.clear();
    string line;
    int line_count = 0;
    int skipped_lines = 0;

    while (getline(fin, line)) {
        line_count++;
        if (line.empty()) continue;

        stringstream ss(line);
        vector<string> tokens;
        string token;

        // Read all tokens from the line (handles both numeric and string values)
        while (ss >> token) {
            tokens.push_back(token);
        }

        // Debug: show first few lines
        if (line_count <= 3) {
            cout << "Line " << line_count << ": Found " << tokens.size() << " tokens, expected " << format_fields_.
                size() << endl;
        }

        // Check if we have enough values
        if (tokens.size() < format_fields_.size()) {
            skipped_lines++;
            continue;
        }

        // Convert numeric tokens to doubles for pose data
        vector<double> values(tokens.size(), 0.0);
        bool parse_error = false;
        for (size_t i = 0; i < tokens.size(); i++) {
            if (i == tx_idx_ || i == ty_idx_ || i == tz_idx_ ||
                i == qx_idx_ || i == qy_idx_ || i == qz_idx_ || i == qw_idx_ || i == timestamp_idx_) {
                try {
                    values[i] = stod(tokens[i]);
                } catch (...) {
                    parse_error = true;
                    if (line_count <= 3) {
                        cout << "  Parse error at token " << i << ": '" << tokens[i] << "'" << endl;
                    }
                    break;
                }
            }
            // Non-numeric fields remain 0.0 (placeholder)
        }

        if (parse_error) {
            skipped_lines++;
            continue;
        }

        // Extract pose data according to format
        double tx = (tx_idx_ >= 0 && tx_idx_ < values.size()) ? values[tx_idx_] : 0.0;
        double ty = (ty_idx_ >= 0 && ty_idx_ < values.size()) ? values[ty_idx_] : 0.0;
        double tz = (tz_idx_ >= 0 && tz_idx_ < values.size()) ? values[tz_idx_] : 0.0;
        double qx = (qx_idx_ >= 0 && qx_idx_ < values.size()) ? values[qx_idx_] : 0.0;
        double qy = (qy_idx_ >= 0 && qy_idx_ < values.size()) ? values[qy_idx_] : 0.0;
        double qz = (qz_idx_ >= 0 && qz_idx_ < values.size()) ? values[qz_idx_] : 0.0;
        double qw = (qw_idx_ >= 0 && qw_idx_ < values.size()) ? values[qw_idx_] : 1.0;

        // Create pose
        Isometry3d Twr(Quaterniond(qw, qx, qy, qz));
        Twr.pretranslate(Vector3d(tx, ty, tz));
        poses_.push_back(Twr);
    }

    if (skipped_lines > 0) {
        cout << "Skipped " << skipped_lines << " lines due to parsing errors or insufficient fields." << endl;
    }

    cout << "Read total " << poses_.size() << " pose entries using format: " << format_string_ << endl;
    return true;
}

void TrajectoryVisualizer::AddPose(const Isometry3d& pose) {
    poses_.push_back(pose);
}

void TrajectoryVisualizer::AddPoses(const vector<Isometry3d, Eigen::aligned_allocator<Isometry3d>>& poses) {
    poses_.insert(poses_.end(), poses.begin(), poses.end());
}

void TrajectoryVisualizer::ClearTrajectory() {
    poses_.clear();
}

void TrajectoryVisualizer::SetWindowTitle(const string& title) {
    window_title_ = title;
}

void TrajectoryVisualizer::SetAxisLength(double length) {
    axis_length_ = length;
}

void TrajectoryVisualizer::SetLineWidth(float width) {
    line_width_ = width;
}

void TrajectoryVisualizer::SetTrajectoryColor(float r, float g, float b) {
    trajectory_color_[0] = r;
    trajectory_color_[1] = g;
    trajectory_color_[2] = b;
}

void TrajectoryVisualizer::SetAxisColors(float r_x, float g_x, float b_x,
                                         float r_y, float g_y, float b_y,
                                         float r_z, float g_z, float b_z) {
    axis_colors_[0] = r_x;
    axis_colors_[1] = g_x;
    axis_colors_[2] = b_x;
    axis_colors_[3] = r_y;
    axis_colors_[4] = g_y;
    axis_colors_[5] = b_y;
    axis_colors_[6] = r_z;
    axis_colors_[7] = g_z;
    axis_colors_[8] = b_z;
}

void TrajectoryVisualizer::SetShowStartEndMarkers(bool show) {
    show_start_end_markers_ = show;
}

void TrajectoryVisualizer::SetMarkerSize(float size) {
    marker_size_ = size;
}

void TrajectoryVisualizer::InitializePangolin() {
    if (pangolin_initialized_) return;

    pangolin::CreateWindowAndBind(window_title_, window_width_, window_height_);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    s_cam_ = new pangolin::OpenGlRenderState(
        pangolin::ProjectionMatrix(window_width_, window_height_, 500, 500,
                                   window_width_ / 2, window_height_ / 2, 0.1, 1000),
        pangolin::ModelViewLookAt(0, -0.1, -1.8, 0, 0, 0, 0.0, -1.0, 0.0)
    );

    d_cam_ = &pangolin::CreateDisplay()
              .SetBounds(0.0, 1.0, 0.0, 1.0, -static_cast<float>(window_width_) / window_height_)
              .SetHandler(new pangolin::Handler3D(*s_cam_));

    pangolin_initialized_ = true;
}

void TrajectoryVisualizer::DrawPoseAxes(const Isometry3d& pose) {
    Vector3d Ow = pose.translation();
    Vector3d Xw = pose * (axis_length_ * Vector3d(1, 0, 0));
    Vector3d Yw = pose * (axis_length_ * Vector3d(0, 1, 0));
    Vector3d Zw = pose * (axis_length_ * Vector3d(0, 0, 1));

    glBegin(GL_LINES);

    // X-axis (red)
    glColor3f(axis_colors_[0], axis_colors_[1], axis_colors_[2]);
    glVertex3d(Ow[0], Ow[1], Ow[2]);
    glVertex3d(Xw[0], Xw[1], Xw[2]);

    // Y-axis (green)
    glColor3f(axis_colors_[3], axis_colors_[4], axis_colors_[5]);
    glVertex3d(Ow[0], Ow[1], Ow[2]);
    glVertex3d(Yw[0], Yw[1], Yw[2]);

    // Z-axis (blue)
    glColor3f(axis_colors_[6], axis_colors_[7], axis_colors_[8]);
    glVertex3d(Ow[0], Ow[1], Ow[2]);
    glVertex3d(Zw[0], Zw[1], Zw[2]);

    glEnd();
}

void TrajectoryVisualizer::DrawTrajectoryLines() {
    if (poses_.size() < 2) return;

    glColor3f(trajectory_color_[0], trajectory_color_[1], trajectory_color_[2]);
    glBegin(GL_LINES);

    for (size_t i = 0; i < poses_.size() - 1; i++) {
        auto p1 = poses_[i];
        auto p2 = poses_[i + 1];
        glVertex3d(p1.translation()[0], p1.translation()[1], p1.translation()[2]);
        glVertex3d(p2.translation()[0], p2.translation()[1], p2.translation()[2]);
    }

    glEnd();
}

void TrajectoryVisualizer::DrawStartEndMarkers() {
    if (!show_start_end_markers_ || poses_.empty()) return;

    // Get start and end positions
    Vector3d start_pos = poses_.front().translation();
    Vector3d end_pos = poses_.back().translation();

    // Draw start marker 'O' (circle)
    glColor3f(0.0f, 1.0f, 0.0f); // Green for start
    glBegin(GL_LINE_LOOP);
    const int circle_segments = 16;
    for (int i = 0; i < circle_segments; i++) {
        float angle = 2.0f * M_PI * i / circle_segments;
        float x = marker_size_ * cos(angle);
        float y = marker_size_ * sin(angle);
        glVertex3d(start_pos[0] + x, start_pos[1] + y, start_pos[2]);
    }
    glEnd();

    // Draw end marker 'X' (cross)
    glColor3f(1.0f, 0.0f, 0.0f); // Red for end
    glBegin(GL_LINES);
    // First diagonal of X
    glVertex3d(end_pos[0] - marker_size_, end_pos[1] - marker_size_, end_pos[2]);
    glVertex3d(end_pos[0] + marker_size_, end_pos[1] + marker_size_, end_pos[2]);
    // Second diagonal of X
    glVertex3d(end_pos[0] - marker_size_, end_pos[1] + marker_size_, end_pos[2]);
    glVertex3d(end_pos[0] + marker_size_, end_pos[1] - marker_size_, end_pos[2]);
    glEnd();
}

void TrajectoryVisualizer::DrawTrajectory() {
    if (!pangolin_initialized_) {
        InitializePangolin();
    }

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    d_cam_->Activate(*s_cam_);
    glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
    glLineWidth(line_width_);

    // Only draw if we have poses
    if (!poses_.empty()) {
        // Draw pose axes
        for (size_t i = 0; i < poses_.size(); i++) {
            DrawPoseAxes(poses_[i]);
        }

        // Draw trajectory lines
        DrawTrajectoryLines();
        
        // Draw start/end markers
        DrawStartEndMarkers();
    } else {
        // Draw origin coordinate axes when no trajectory is loaded
        glBegin(GL_LINES);
        // X-axis (red)
        glColor3f(1.0f, 0.0f, 0.0f);
        glVertex3f(0.0f, 0.0f, 0.0f);
        glVertex3f(1.0f, 0.0f, 0.0f);
        // Y-axis (green)
        glColor3f(0.0f, 1.0f, 0.0f);
        glVertex3f(0.0f, 0.0f, 0.0f);
        glVertex3f(0.0f, 1.0f, 0.0f);
        // Z-axis (blue)
        glColor3f(0.0f, 0.0f, 1.0f);
        glVertex3f(0.0f, 0.0f, 0.0f);
        glVertex3f(0.0f, 0.0f, 1.0f);
        glEnd();
    }

    pangolin::FinishFrame();
}

void TrajectoryVisualizer::Run() {
    if (!pangolin_initialized_) {
        InitializePangolin();
    }

    while (pangolin::ShouldQuit() == false) {
        DrawTrajectory();
        usleep(5000); // sleep 5 ms
    }
}
