#pragma once

#include <vector>
#include <opencv2/opencv.hpp>

struct DSU {
    std::vector<int> parent, rank_;
    int make();
    int find(int x);
    void unite(int a, int b);
};

cv::Mat connectedComponents(const cv::Mat& mask, int& num_labels);

struct Component {
    int label = 0;
    int area  = 0;
    int xmin = INT_MAX, ymin = INT_MAX;
    int xmax = INT_MIN, ymax = INT_MIN;
    double cx = 0, cy = 0;

    int    bbox_w()    const;
    int    bbox_h()    const;
    int    bbox_area() const;
    double aspect()    const;
    double fill()      const;
};

std::vector<Component> collectComponents(const cv::Mat& labels, int num_labels);

cv::Mat colorizeLabels(const cv::Mat& labels, int num_labels);
