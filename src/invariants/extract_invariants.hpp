#pragma once

#include <opencv2/opencv.hpp>

struct Invariants {
    float M[7];
    float circularity;
};

Invariants extract_invariants(const cv::Mat& binary);
