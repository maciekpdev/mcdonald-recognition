#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

struct Invariants {
    double M[7];
    double circularity;
};

Invariants extract_invariants(const cv::Mat& binary);

Invariants extract_template_invariants(const std::string& path);

Invariants average_invariants(const std::vector<Invariants>& data);
