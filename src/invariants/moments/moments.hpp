#pragma once

#include <opencv2/opencv.hpp>

double calculate_m(const cv::Mat& I, int n, int m);
double calculate_M1(const cv::Mat& I);
double calculate_M2(const cv::Mat& I);
double calculate_M3(const cv::Mat& I);
double calculate_M4(const cv::Mat& I);
double calculate_M5(const cv::Mat& I);
double calculate_M6(const cv::Mat& I);
double calculate_M7(const cv::Mat& I);
double momentDistance(const double a[7], const double b[7]);
double calculate_circularity(const cv::Mat& I);
