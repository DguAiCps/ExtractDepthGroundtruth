#ifndef TRIANGULATION_MODULE_H
#define TRIANGULATION_MODULE_H

#include <iostream>
#include <opencv2/opencv.hpp>
#include <vector>
#include <exception>

class InsufficientMotionException : public std::exception {
private:
    std::string message;
public:
    InsufficientMotionException(double displacement_value) 
        : message("Insufficient motion detected. Average feature displacement: " + std::to_string(displacement_value) + " pixels") {}
    const char* what() const noexcept override { return message.c_str(); }
};

class NegativeDepthException : public std::exception {
private:
    std::string message;
public:
    NegativeDepthException(int negative_count, int total_points) 
        : message("Triangulation failed: " + std::to_string(negative_count) + " out of " + 
                 std::to_string(total_points) + " points have negative depth. This indicates incorrect pose estimation.") {}
    const char* what() const noexcept override { return message.c_str(); }
};

class Triangulation {
public:
    // Constructors
    Triangulation();
    Triangulation(const cv::Mat& K);
    Triangulation(const cv::Mat& K, double displacement_threshold);
    
    // Main processing function
    void processImages(const std::string& img1_path, const std::string& img2_path, 
                      std::vector<cv::Point3d>& points, cv::Mat& R, cv::Mat& t, 
                      bool visualize = false);
    
    // Overloaded function using image matrices
    void processImages(const cv::Mat& img_1, const cv::Mat& img_2,
                      std::vector<cv::Point3d>& points, cv::Mat& R, cv::Mat& t, 
                      bool visualize = false);
    
    // Feature detection and matching
    void findFeatureMatches(
        const cv::Mat& img_1, const cv::Mat& img_2,
        std::vector<cv::KeyPoint>& keypoints_1,
        std::vector<cv::KeyPoint>& keypoints_2,
        std::vector<cv::DMatch>& matches);
    
    // Pose estimation from 2D-2D correspondences
    void poseEstimation2d2d(
        const std::vector<cv::KeyPoint>& keypoints_1,
        const std::vector<cv::KeyPoint>& keypoints_2,
        const std::vector<cv::DMatch>& matches,
        cv::Mat& R, cv::Mat& t);
    
    // Triangulation function
    void triangulate(
        const std::vector<cv::KeyPoint>& keypoint_1,
        const std::vector<cv::KeyPoint>& keypoint_2,
        const std::vector<cv::DMatch>& matches,
        const cv::Mat& R, const cv::Mat& t,
        std::vector<cv::Point3d>& points);
    
    // Visualization functions
    void visualizeResults(
        const cv::Mat& img_1, const cv::Mat& img_2,
        const std::vector<cv::KeyPoint>& keypoints_1,
        const std::vector<cv::KeyPoint>& keypoints_2,
        const std::vector<cv::DMatch>& matches,
        const std::vector<cv::Point3d>& points,
        const cv::Mat& R, const cv::Mat& t);

private:
    // Utility functions
    cv::Scalar getColor(double depth);
    static cv::Point2d pixel2cam(const cv::Point2d& p, const cv::Mat& K);
    
    // Camera intrinsic parameters (TUM Freiburg2)
    cv::Mat K_;
    
    // Motion detection threshold
    double MIN_DISPLACEMENT_THRESHOLD;
};

#endif // TRIANGULATION_MODULE_H