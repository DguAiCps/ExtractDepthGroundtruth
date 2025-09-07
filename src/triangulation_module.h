#ifndef TRIANGULATION_MODULE_H
#define TRIANGULATION_MODULE_H

#include <iostream>
#include <opencv2/opencv.hpp>
#include <vector>

class Triangulation {
public:
    // Constructor
    Triangulation();
    
    // Main processing function
    void processImages(const std::string& img1_path, const std::string& img2_path);
    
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
    cv::Scalar getColor(float depth);
    cv::Point2f pixel2cam(const cv::Point2d& p, const cv::Mat& K);
    
    // Camera intrinsic parameters (TUM Freiburg2)
    cv::Mat K_;
};

#endif // TRIANGULATION_MODULE_H