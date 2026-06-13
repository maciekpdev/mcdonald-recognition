#include <opencv2/opencv.hpp>
#include "extract_invariants.hpp"
#include <invariants/moments/moments.hpp>

Invariants extract_invariants(const cv::Mat& binary) {
    Invariants invariants{
        calculate_M1(binary),
        calculate_M2(binary),
        calculate_M3(binary),
        calculate_M4(binary),
        calculate_M5(binary),
        calculate_M6(binary),
        calculate_M7(binary),
        calculate_circularity(binary)
    };

    return invariants;
}
