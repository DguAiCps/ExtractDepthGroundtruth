#include "DataLoader.h"
#include <iostream>
#include <filesystem>

DataLoader::DataLoader(const std::string& associations_file_path, const std::string& dataset_root_path) 
    : dataset_path(dataset_root_path) {
    
    std::ifstream file(associations_file_path);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open associations file: " << associations_file_path << std::endl;
        return;
    }
    
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        
        std::istringstream iss(line);
        FrameData frame;
        
        if (iss >> frame.timestamp_rgb >> frame.rgb_file_path >> 
                   frame.timestamp_depth >> frame.depth_file_path >>
                   frame.pose_timestamp >> frame.tx >> frame.ty >> frame.tz >>
                   frame.qx >> frame.qy >> frame.qz >> frame.qw) {
            frames.push_back(frame);
        } else {
            std::cerr << "Warning: Could not parse line: " << line << std::endl;
        }
    }
    
    file.close();
    std::cout << "Loaded " << frames.size() << " frame associations" << std::endl;
}

bool DataLoader::loadAssociations() {
    return !frames.empty();
}

const FrameData& DataLoader::getFrame(size_t index) const {
    if (index >= frames.size()) {
        throw std::out_of_range("Frame index out of range");
    }
    return frames[index];
}

std::string DataLoader::getRGBPath(size_t index) const {
    if (index >= frames.size()) {
        throw std::out_of_range("Frame index out of range");
    }
    
    if (dataset_path.empty()) {
        return frames[index].rgb_file_path;
    } else {
        return dataset_path + "/" + frames[index].rgb_file_path;
    }
}

std::string DataLoader::getDepthPath(size_t index) const {
    if (index >= frames.size()) {
        throw std::out_of_range("Frame index out of range");
    }
    
    if (dataset_path.empty()) {
        return frames[index].depth_file_path;
    } else {
        return dataset_path + "/" + frames[index].depth_file_path;
    }
}

void DataLoader::printFrameInfo(size_t index) const {
    if (index >= frames.size()) {
        std::cout << "Error: Frame index " << index << " out of range" << std::endl;
        return;
    }
    
    const FrameData& frame = frames[index];
    std::cout << "Frame " << index << ":" << std::endl;
    std::cout << "  RGB timestamp: " << frame.timestamp_rgb << std::endl;
    std::cout << "  RGB path: " << getRGBPath(index) << std::endl;
    std::cout << "  Depth timestamp: " << frame.timestamp_depth << std::endl;
    std::cout << "  Depth path: " << getDepthPath(index) << std::endl;
    std::cout << "  Pose timestamp: " << frame.pose_timestamp << std::endl;
    std::cout << "  Position: (" << frame.tx << ", " << frame.ty << ", " << frame.tz << ")" << std::endl;
    std::cout << "  Quaternion: (" << frame.qx << ", " << frame.qy << ", " << frame.qz << ", " << frame.qw << ")" << std::endl;
}