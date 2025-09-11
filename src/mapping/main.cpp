#include <iostream>
#include <fstream>

using namespace std;

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <Eigen/Geometry>
#include <boost/format.hpp>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters//voxel_grid.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/filters/statistical_outlier_removal.h>

int main(int argc, char** argv) {
    vector<cv::Mat> colorImgs, depthImgs;
    vector<Eigen::Isometry3d> poses;

    const string DATASET_DIR = "datasets/ICL-NUIM/";
    const string POSE_DATASET_DIR = DATASET_DIR + "pose.txt";
    const string OUTPUT_DIR = "outputs/";

    ifstream fin(POSE_DATASET_DIR);
    if (!fin) {
        cerr << "Unable to open file: " << POSE_DATASET_DIR << endl;
        return 1;
    }

    boost::format fmt(DATASET_DIR + "%s/%d.%s");
    for (int i = 1; i <= 5; i++) {
        colorImgs.push_back(cv::imread((fmt % "color" % i % "png").str()));
        depthImgs.push_back(cv::imread((fmt % "depth" % i % "png").str(), -1));

        double data[7] = {0};
        for (int j = 0; j < 7; j++) {
            fin >> data[j];
        }

        Eigen::Quaterniond q(data[6], data[3], data[4], data[5]);
        Eigen::Isometry3d T(q);
        T.pretranslate(Eigen::Vector3d(data[0], data[1], data[2]));
        poses.push_back(T);
    }

    const double cx = 319.5, cy = 239.5, fx = 481.2, fy = -480.0;
    const double depthScale = 5000.0;

    typedef pcl::PointXYZRGB PointT;
    typedef pcl::PointCloud<PointT> PointCloud;

    auto pointCloud = std::make_shared<PointCloud>();
    for (int i = 0; i < 5; i++) {
        auto current = std::make_shared<PointCloud>();
        cout << "Processing " << i << endl;

        cv::Mat color = colorImgs[i];
        cv::Mat depth = depthImgs[i];
        Eigen::Isometry3d T = poses[i];

        for (int v = 0; v < color.rows; v++) {
            for (int u = 0; u < color.cols; u++) {
                auto d = static_cast<unsigned int>(depth.ptr<unsigned short>(v)[u]);
                if (d == 0) continue;

                Eigen::Vector3d point;
                point[2] = static_cast<double>(d) / depthScale;
                point[0] = (u - cx) * point[2] / fx;
                point[1] = (v - cy) * point[2] / fy;
                Eigen::Vector3d pointWorld = T * point;

                PointT p;
                p.x = pointWorld[0];
                p.y = pointWorld[1];
                p.z = pointWorld[2];
                p.b = color.data[v * color.step + u * color.channels()];
                p.g = color.data[v * color.step + u * color.channels() + 1];
                p.a = color.data[v * color.step + u * color.channels() + 2];
                current->points.push_back(p);
            }
        }

        auto tmp = std::make_shared<PointCloud>();
        pcl::StatisticalOutlierRemoval<PointT> statistical_filter;
        statistical_filter.setMeanK(50);
        statistical_filter.setStddevMulThresh(1.0);
        statistical_filter.setInputCloud(current);
        statistical_filter.filter(*tmp);
        (*pointCloud) += *tmp;
    }

    pointCloud->is_dense = false;
    cout << "Size of pointCloud: " << pointCloud->size() << endl;

    const float resolution = 0.03;
    pcl::VoxelGrid<PointT> voxel_filter;
    voxel_filter.setLeafSize(resolution, resolution, resolution);
    auto tmp = std::make_shared<PointCloud>();
    voxel_filter.setInputCloud(pointCloud);
    voxel_filter.filter(*tmp);
    tmp->swap(*pointCloud);

    cout << "Size of pointCloud: " << pointCloud->size() << endl;

    pcl::io::savePCDFileBinary(OUTPUT_DIR + "map.pcd", *pointCloud);
    return 0;
}
