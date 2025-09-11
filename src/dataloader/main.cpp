#include "DataLoader.h"
#include <iostream>
#include <filesystem>

int main(int argc, char* argv[]) {
    std::cout << "=== DataLoader Test Program ===" << std::endl;

    if (argc < 3) {
        std::cout << "Usage: " << argv[0] << " <associations_file> <dataset_root_path>" << std::endl;
        std::cout << "Example: " << argv[0] <<
            " datasets/TUM/rgbd_dataset_freiburg1_xyz/final_associations.txt datasets/TUM/rgbd_dataset_freiburg1_xyz" <<
            std::endl;
        return -1;
    }

    std::string associations_file = argv[1];
    std::string dataset_root = argv[2];

    std::cout << "Loading associations from: " << associations_file << std::endl;
    std::cout << "Dataset root path: " << dataset_root << std::endl << std::endl;

    DataLoader dataloader(associations_file, dataset_root);

    if (dataloader.size() == 0) {
        std::cout << "Error: No data loaded!" << std::endl;
        return -1;
    }

    std::cout << "Successfully loaded " << dataloader.size() << " frames" << std::endl << std::endl;

    std::cout << "=== Testing first 3 frames ===" << std::endl;
    for (size_t i = 0; i < std::min(static_cast<size_t>(3), dataloader.size()); ++i) {
        dataloader.printFrameInfo(i);

        std::string rgb_path = dataloader.getRGBPath(i);
        std::string depth_path = dataloader.getDepthPath(i);

        std::cout << "  File exists check:" << std::endl;
        std::cout << "    RGB: " << (std::filesystem::exists(rgb_path) ? "EXISTS" : "MISSING") << std::endl;
        std::cout << "    Depth: " << (std::filesystem::exists(depth_path) ? "EXISTS" : "MISSING") << std::endl;
        std::cout << std::endl;
    }

    std::cout << "=== Testing middle frame ===" << std::endl;
    if (dataloader.size() > 10) {
        size_t mid_idx = dataloader.size() / 2;
        dataloader.printFrameInfo(mid_idx);
        std::cout << std::endl;
    }

    std::cout << "=== Testing last frame ===" << std::endl;
    if (dataloader.size() > 0) {
        dataloader.printFrameInfo(dataloader.size() - 1);
        std::cout << std::endl;
    }

    std::cout << "=== Testing error handling ===" << std::endl;
    try {
        dataloader.getFrame(dataloader.size() + 10);
    } catch (const std::out_of_range& e) {
        std::cout << "Correctly caught out_of_range exception: " << e.what() << std::endl;
    }

    std::cout << std::endl << "=== DataLoader test completed successfully! ===" << std::endl;

    return 0;
}
