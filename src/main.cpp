#include <iostream>
#include <chrono>
#include <sophus/se3.hpp>
#include <opencv2/opencv.hpp>
#include <pangolin/pangolin.h>
#include <GL/gl.h>
#include "dataloader/DataLoader.h"
#include "triangulation/triangulation.h"

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cout << "Usage: " << argv[0] << " <associations_file> <dataset_root_path>" << std::endl;
        std::cout << "Example: " << argv[0] << " datasets/TUM/rgbd_dataset_freiburg1_xyz/final_associations.txt datasets/TUM/rgbd_dataset_freiburg1_xyz" << std::endl;
        return -1;
    }

    std::string associations_file = argv[1];
    std::string dataset_root = argv[2];

    std::cout << "=== Loading TUM Dataset ===\n";
    std::cout << "Associations file: " << associations_file << std::endl;
    std::cout << "Dataset root: " << dataset_root << std::endl;

    DataLoader dataloader(associations_file, dataset_root);
    
    if (dataloader.size() < 3) {
        std::cerr << "Error: Need at least 3 frames for processing. Found " << dataloader.size() << " frames." << std::endl;
        return -1;
    }

    std::cout << "Successfully loaded " << dataloader.size() << " frames\n" << std::endl;

    std::cout << "=== Processing Consecutive Frames ===\n";
    
    FrameData frame3 = dataloader.getFrame(2);
    std::cout << "Frame 3: " << frame3.rgb_file_path << " (kept for future processing)\n" << std::endl;
    
    bool triangulation_successful = false;
    size_t successful_frame1 = 0, successful_frame2 = 0;
    std::vector<cv::Point3d> triangulated_points;
    cv::Mat R, t;

    for (size_t i = 0; i < dataloader.size() - 1; ++i) {
        try {
            std::string rgb1_path = dataloader.getRGBPath(i);
            std::string rgb2_path = dataloader.getRGBPath(i + 1);
            
            std::cout << "Attempting triangulation: Frame " << i << " -> Frame " << (i+1) << std::endl;
            std::cout << "  RGB1: " << rgb1_path << std::endl;
            std::cout << "  RGB2: " << rgb2_path << std::endl;

            cv::Mat K = (cv::Mat_<double>(3, 3) << 520.9, 0, 325.1, 0, 521.0, 249.7, 0, 0, 1);

            Triangulation triangulator(K, 18.0);
            triangulator.processImages(rgb1_path, rgb2_path, triangulated_points, R, t, true);
            
            std::cout << "✓ Success! Triangulated " << triangulated_points.size() << " points" << std::endl;
            std::cout << "  Motion validation passed (feature-based)" << std::endl;
            
            successful_frame1 = i;
            successful_frame2 = i + 1;
            triangulation_successful = true;
            break; // Stop after first successful triangulation
            
        } catch (const InsufficientMotionException& e) {
            std::cout << "✗ Skipping frame pair " << i << "-" << (i+1) << ": " << e.what() << std::endl;
            continue; // Try next consecutive pair
        } catch (const std::exception& e) {
            std::cout << "✗ Error in frame pair " << i << "-" << (i+1) << ": " << e.what() << std::endl;
            continue; // Try next consecutive pair
        }
    }

    std::cout << "\n=== Processing Summary ===\n";
    if (triangulation_successful) {
        std::cout << "✓ Successfully triangulated Frame " << successful_frame1 << " and Frame " << successful_frame2 
                  << " (" << triangulated_points.size() << " 3D points)" << std::endl;
        std::cout << "✓ Motion validation: Feature displacement-based" << std::endl;
        std::cout << "✓ Frame 3: Kept for future processing" << std::endl;
    } else {
        std::cout << "✗ No suitable frame pairs found with sufficient motion" << std::endl;
        std::cout << "✓ Frame 3: Kept for future processing" << std::endl;
    }
    
    return 0;
}