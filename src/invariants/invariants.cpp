#include <opencv2/opencv.hpp>
#include "invariants.hpp"
#include <invariants/moments/moments.hpp>
#include <preprocessing/threshold.hpp>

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

Invariants extract_template_invariants(const std::string& path) {
    Invariants invariants;

    cv::Mat logo_image = cv::imread(path);
    if (!logo_image.empty()) {
        cv::Mat logo_gray;
        cv::cvtColor(logo_image, logo_gray, cv::COLOR_BGR2GRAY);

        cv::Mat logo_binary = threshold(logo_gray, 127);

        cv::imshow("Logo Binary", logo_binary);

        invariants = extract_invariants(logo_binary);
    }

    return invariants;
}

Invariants average_invariants(const std::vector<Invariants>& data)
{
    Invariants avg{};

    if (data.empty()) return avg;

    for (int i = 0; i < 7; i++) {
        avg.M[i] = 0.0f;
    }
    avg.circularity = 0.0f;

    for (const auto& inv : data) {
        for (int i = 0; i < 7; i++) {
            avg.M[i] += inv.M[i];
        }
        avg.circularity += inv.circularity;
    }

    float n = static_cast<float>(data.size());

    for (int i = 0; i < 7; i++) {
        avg.M[i] /= n;
    }

    avg.circularity /= n;

    return avg;
}
