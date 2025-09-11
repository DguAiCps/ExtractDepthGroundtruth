#include "triangulation.h"
#include <iomanip>

using namespace std;
using namespace cv;

Triangulation::Triangulation() {
    // Initialize camera intrinsic parameters (TUM Freiburg2)
    K_ = (Mat_<double>(3, 3) << 520.9, 0, 325.1, 0, 521.0, 249.7, 0, 0, 1);
    MIN_DISPLACEMENT_THRESHOLD = 15.0;
}

Triangulation::Triangulation(const cv::Mat& K) {
    // Initialize with custom camera intrinsic parameters
    K_ = K.clone();
    MIN_DISPLACEMENT_THRESHOLD = 15.0;
}

Triangulation::Triangulation(const cv::Mat& K, const double displacement_threshold) {
    K_ = K.clone();
    MIN_DISPLACEMENT_THRESHOLD = displacement_threshold;
}

void Triangulation::processImages(const string& img1_path, const string& img2_path,
                                  vector<Point3d>& points, Mat& R, Mat& t, const bool visualize) {
    // Read images
    Mat img_1 = imread(img1_path, cv::IMREAD_COLOR);
    Mat img_2 = imread(img2_path, cv::IMREAD_COLOR);

    if (img_1.empty() || img_2.empty()) {
        cout << "Error: Could not load images!" << endl;
        return;
    }

    vector<KeyPoint> keypoints_1, keypoints_2;
    vector<DMatch> matches;
    findFeatureMatches(img_1, img_2, keypoints_1, keypoints_2, matches);
    cout << "Found " << matches.size() << " matching points in total" << endl;

    // Estimate motion between two images
    poseEstimation2d2d(keypoints_1, keypoints_2, matches, R, t);

    // Motion validation - check average feature displacement
    double total_displacement = 0.0;
    for (const auto& match : matches) {
        cv::Point2f pt1 = keypoints_1[match.queryIdx].pt;
        cv::Point2f pt2 = keypoints_2[match.trainIdx].pt;
        double displacement = cv::norm(pt1 - pt2);
        total_displacement += displacement;
    }
    double avg_displacement = total_displacement / matches.size();

    if (avg_displacement < MIN_DISPLACEMENT_THRESHOLD) {
        throw InsufficientMotionException(avg_displacement);
    }

    // Triangulation (only if motion is sufficient)
    triangulate(keypoints_1, keypoints_2, matches, R, t, points);

    // Visualize results if requested
    if (visualize) {
        visualizeResults(img_1, img_2, keypoints_1, keypoints_2, matches, points, R, t);
    }
}

void Triangulation::processImages(const Mat& img_1, const Mat& img_2,
                                  vector<Point3d>& points, Mat& R, Mat& t, const bool visualize) {
    if (img_1.empty() || img_2.empty()) {
        cout << "Error: Empty image matrices provided!" << endl;
        return;
    }

    vector<KeyPoint> keypoints_1, keypoints_2;
    vector<DMatch> matches;
    findFeatureMatches(img_1, img_2, keypoints_1, keypoints_2, matches);
    cout << "Found " << matches.size() << " matching points in total" << endl;

    // Estimate motion between two images
    poseEstimation2d2d(keypoints_1, keypoints_2, matches, R, t);

    // Motion validation - check average feature displacement
    double total_displacement = 0.0;
    for (const auto& match : matches) {
        cv::Point2f pt1 = keypoints_1[match.queryIdx].pt;
        cv::Point2f pt2 = keypoints_2[match.trainIdx].pt;
        double displacement = cv::norm(pt1 - pt2);
        total_displacement += displacement;
    }
    double avg_displacement = total_displacement / matches.size();

    if (avg_displacement < MIN_DISPLACEMENT_THRESHOLD) {
        throw InsufficientMotionException(avg_displacement);
    }

    // Triangulation (only if motion is sufficient)
    triangulate(keypoints_1, keypoints_2, matches, R, t, points);

    // Visualize results if requested
    if (visualize) {
        visualizeResults(img_1, img_2, keypoints_1, keypoints_2, matches, points, R, t);
    }
}

void Triangulation::findFeatureMatches(const Mat& img_1, const Mat& img_2,
                                       std::vector<KeyPoint>& keypoints_1,
                                       std::vector<KeyPoint>& keypoints_2,
                                       std::vector<DMatch>& matches) {
    // Initialize
    Mat descriptors_1, descriptors_2;
    Ptr<ORB> orb = ORB::create();
    Ptr<DescriptorMatcher> matcher = DescriptorMatcher::create("BruteForce-Hamming");

    // Step 1 & 2: Detect keypoints and compute descriptors in one step (modern approach)
    orb->detectAndCompute(img_1, noArray(), keypoints_1, descriptors_1);
    orb->detectAndCompute(img_2, noArray(), keypoints_2, descriptors_2);

    // Step 3: Match BRIEF descriptors between two images using Hamming distance
    vector<DMatch> match;
    // BFMatcher matcher ( NORM_HAMMING );
    matcher->match(descriptors_1, descriptors_2, match);

    // Step 4: Filter matched point pairs
    double min_dist = 10000, max_dist = 0;

    // Find minimum and maximum distances between all matches, i.e., distances between most similar and most dissimilar point pairs
    for (int i = 0; i < descriptors_1.rows; i++) {
        double dist = match[i].distance;
        if (dist < min_dist) min_dist = dist;
        if (dist > max_dist) max_dist = dist;
    }

    printf("-- Max dist : %f \n", max_dist);
    printf("-- Min dist : %f \n", min_dist);

    // When distance between descriptors is greater than twice the minimum distance, consider it a bad match. Sometimes minimum distance can be very small, so set empirical value of 30 as lower bound.
    for (int i = 0; i < descriptors_1.rows; i++) {
        if (match[i].distance <= max(2 * min_dist, 30.0)) {
            matches.push_back(match[i]);
        }
    }
}

void Triangulation::poseEstimation2d2d(
    const std::vector<KeyPoint>& keypoints_1,
    const std::vector<KeyPoint>& keypoints_2,
    const std::vector<DMatch>& matches,
    Mat& R, Mat& t) {
    // Convert matched points to vector<Point2f> format
    vector<Point2f> points1;
    vector<Point2f> points2;

    for (int i = 0; i < static_cast<int>(matches.size()); i++) {
        points1.push_back(keypoints_1[matches[i].queryIdx].pt);
        points2.push_back(keypoints_2[matches[i].trainIdx].pt);
    }

    // Extract camera parameters from K_ matrix for consistency
    double focal_length = K_.at<double>(0, 0); // fx (assuming fx ≈ fy)
    Point2d principal_point(K_.at<double>(0, 2), K_.at<double>(1, 2)); // cx, cy

    // Calculate essential matrix
    Mat essential_matrix = findEssentialMat(points1, points2, focal_length, principal_point);

    // Recover rotation and translation information from essential matrix
    recoverPose(essential_matrix, points1, points2, R, t, focal_length, principal_point);
}

void Triangulation::triangulate(
    const vector<KeyPoint>& keypoint_1,
    const vector<KeyPoint>& keypoint_2,
    const std::vector<DMatch>& matches,
    const Mat& R, const Mat& t,
    vector<Point3d>& points) {
    // P1 = K * [I | 0] = K
    Mat P1;
    Mat I = Mat::eye(3, 4, CV_64F);
    P1 = K_ * I;

    // P2 = K * [R | t]
    Mat P2;
    Mat RT = Mat::zeros(3, 4, CV_64F);
    R.copyTo(RT(Rect(0, 0, 3, 3)));
    t.copyTo(RT(Rect(3, 0, 1, 3)));
    P2 = K_ * RT;

    vector<Point2f> pts_1, pts_2;
    for (const DMatch& m : matches) {
        // Use pixel coordinates directly
        pts_1.push_back(keypoint_1[m.queryIdx].pt);
        pts_2.push_back(keypoint_2[m.trainIdx].pt);
    }

    Mat pts_4d;
    cv::triangulatePoints(P1, P2, pts_1, pts_2, pts_4d);

    // Convert to non-homogeneous coordinates
    int negative_depth_count = 0;
    int total_points = pts_4d.cols;

    for (int i = 0; i < pts_4d.cols; i++) {
        Mat x = pts_4d.col(i);
        x /= x.at<float>(3, 0); // Normalize
        Point3d p(
            x.at<float>(0, 0),
            x.at<float>(1, 0),
            x.at<float>(2, 0)
        );

        if (p.z > 0) {
            points.push_back(p);
        } else {
            negative_depth_count++;
        }
    }

    // Check negative depth ratio - throw exception if > 60% have negative depth
    double negative_ratio = static_cast<double>(negative_depth_count) / total_points;
    if (negative_ratio > 0.05) {
        throw NegativeDepthException(negative_depth_count, total_points);
    }

    // Log warning if some points have negative depth but within acceptable range
    if (negative_depth_count > 0) {
        std::cout << "Warning: " << negative_depth_count << " out of " << total_points
            << " (" << std::fixed << std::setprecision(1) << (negative_ratio * 100)
            << "%) triangulated points have negative depth and were excluded." << std::endl;
    }
}

void Triangulation::visualizeResults(
    const Mat& img_1, const Mat& img_2,
    const std::vector<KeyPoint>& keypoints_1,
    const std::vector<KeyPoint>& keypoints_2,
    const std::vector<DMatch>& matches,
    const std::vector<Point3d>& points,
    const Mat& R, const Mat& t) {
    // Verify reprojection relationship between triangulated points and feature points
    Mat img1_plot = img_1.clone();
    Mat img2_plot = img_2.clone();

    for (int i = 0; i < matches.size(); i++) {
        // First image
        double depth1 = points[i].z;
        cout << "depth: " << depth1 << endl;
        Point2f pt1 = keypoints_1[matches[i].queryIdx].pt;
        cv::circle(img1_plot, pt1, 2, getColor(depth1), 2);

        // Add depth label for first image
        string depth_text1 = cv::format("%.1f", depth1);
        cv::putText(img1_plot, depth_text1, Point2f(pt1.x + 5, pt1.y - 5),
                    FONT_HERSHEY_SIMPLEX, 0.4, Scalar(255, 255, 255), 1);

        // Second image
        Mat pt2_trans = R * (Mat_<double>(3, 1) << points[i].x, points[i].y, points[i].z) + t;
        double depth2 = pt2_trans.at<double>(2, 0);
        Point2f pt2 = keypoints_2[matches[i].trainIdx].pt;
        cv::circle(img2_plot, pt2, 2, getColor(depth2), 2);

        // Add depth label for second image
        string depth_text2 = cv::format("%.1f", depth2);
        cv::putText(img2_plot, depth_text2, Point2f(pt2.x + 5, pt2.y - 5),
                    FONT_HERSHEY_SIMPLEX, 0.4, Scalar(255, 255, 255), 1);
    }

    cv::imshow("img 1", img1_plot);
    cv::imshow("img 2", img2_plot);
    cv::waitKey();
}

// For visualization
cv::Scalar Triangulation::getColor(double depth) {
    double up_th = 50.0, low_th = 10.0, th_range = up_th - low_th;
    if (depth > up_th) depth = up_th;
    if (depth < low_th) depth = low_th;
    return cv::Scalar(255 * depth / th_range, 0, 255 * (1 - depth / th_range));
}

// Convert pixel coordinates to normalized camera coordinates
Point2d Triangulation::pixel2cam(const Point2d& p, const Mat& K) {
    return Point2d(
        (p.x - K.at<double>(0, 2)) / K.at<double>(0, 0),
        (p.y - K.at<double>(1, 2)) / K.at<double>(1, 1)
    );
}
