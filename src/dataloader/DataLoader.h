#ifndef DATALOADER_H
#define DATALOADER_H

#include <string>
#include <vector>
#include <fstream>
#include <sstream>

struct FrameData {
    double timestamp_rgb;
    std::string rgb_file_path;
    double timestamp_depth;
    std::string depth_file_path;
    double pose_timestamp;
    double tx, ty, tz;
    double qx, qy, qz, qw;
};

class DataLoader {
private:
    std::vector<FrameData> frames;
    std::string dataset_path;
    
public:
    DataLoader(const std::string& associations_file_path, const std::string& dataset_root_path = "");
    
    bool loadAssociations();
    
    size_t size() const { return frames.size(); }
    
    const FrameData& getFrame(size_t index) const;
    
    std::string getRGBPath(size_t index) const;
    std::string getDepthPath(size_t index) const;
    
    void printFrameInfo(size_t index) const;
    
    const std::vector<FrameData>& getAllFrames() const { return frames; }
};

#endif