#pragma once

#include <opencv2/opencv.hpp>

float calculate_m(const cv::Mat& I, int n, int m);
float calculate_M1(const cv::Mat& I);
float calculate_M2(const cv::Mat& I);
float calculate_M3(const cv::Mat& I);
float calculate_M4(const cv::Mat& I);
float calculate_M5(const cv::Mat& I);
float calculate_M6(const cv::Mat& I);
float calculate_M7(const cv::Mat& I);
double momentDistance(const float a[7], const float b[7]);
float calculate_circularity(const cv::Mat& I);
