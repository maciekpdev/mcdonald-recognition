#pragma once

#include <opencv2/opencv.hpp>

cv::Mat& threshold(cv::Mat& I, int X);

int otsuThreshold(const cv::Mat& I);

double otsuThreshold(const cv::Mat& src, cv::Mat& dst);
