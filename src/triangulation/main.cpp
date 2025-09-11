#include <iostream>
#include "triangulation.h"

using namespace std;

int main(int argc, char** argv) {
    if (argc != 3) {
        cout << "usage: triangulation img1 img2" << endl;
        return 1;
    }
    
    // Create triangulation object and process images
    Triangulation triangulator;

    vector<cv::Point3d> points;
    cv::Mat R, t;

    triangulator.processImages(argv[1], argv[2], points, R, t, true);

    return 0;
}
