#pragma once

#include <opencv2/opencv.hpp>

#include <invariants/invariants.hpp>
#include <selection/selection.hpp>

const double THRESHOLD = 2.5;

void drawRectangle(
    cv::Mat& img,
    cv::Point pt1,
    cv::Point pt2,
    cv::Scalar color,
    int thickness = 1
);

bool classify_mcdonald_logo(
    cv::Mat& overlay,
    const Component& c,
    const Invariants& template_inv,
    cv::Mat& mcdonald_logo_binary
);
