#pragma once

#include <opencv2/opencv.hpp>

cv::Mat applyKernel(const cv::Mat &I, const cv::Mat &kernel, const float norm_factor);

cv::Mat gaussianBlur(const cv::Mat &I);

cv::Mat applyMask(const cv::Mat &src, const cv::Mat &mask);

