#include <opencv2/opencv.hpp>
#include <cmath>

float calculate_m(const cv::Mat& I, int n, int m) {
    CV_Assert(I.type() == CV_8UC1);

    float result = 0.0f;

    for (int i = 0; i < I.rows; i++) {
        for (int j = 0; j < I.cols; j++) {
            if (I.at<uint8_t>(i, j) > 128) {
                result += std::pow((float)j, n) * std::pow((float)i, m);
            }
        }
    }

    return result;
}

float calculate_M1(const cv::Mat& I) {
    float m20 = calculate_m(I, 2, 0);
    float m10 = calculate_m(I, 1, 0);
    float m00 = calculate_m(I, 0, 0);

    float M20 = m20 - (std::pow(m10, 2) / m00);

    float m02 = calculate_m(I, 0, 2);
    float m01 = calculate_m(I, 0, 1);

    float M02 = m02 - (std::pow(m01, 2) / m00);

    return (M20 + M02) / std::pow(m00, 2);
}

float calculate_M2(const cv::Mat& I) {
    float m20 = calculate_m(I, 2, 0);
    float m10 = calculate_m(I, 1, 0);
    float m00 = calculate_m(I, 0, 0);

    float M20 = m20 - (std::pow(m10, 2) / m00);

    float m02 = calculate_m(I, 0, 2);
    float m01 = calculate_m(I, 0, 1);
    float m11 = calculate_m(I, 1, 1);

    float M02 = m02 - (std::pow(m01, 2) / m00);
    float M11 = m11 - ((m10 * m01) / m00);

    float term1 = std::pow((M20 - M02), 2);
    float term2 = 4.0f * std::pow(M11, 2);

    return (term1 + term2) / std::pow(m00, 4);
}

float calculate_M3(const cv::Mat& I) {
    float m10 = calculate_m(I, 1, 0);
    float m01 = calculate_m(I, 0, 1);
    float m00 = calculate_m(I, 0, 0);

    float cx = m10 / m00;
    float cy = m01 / m00;

    float m20 = calculate_m(I, 2, 0);  // ← ADD THIS
    float m11 = calculate_m(I, 1, 1);  // ← ADD THIS
    float m02 = calculate_m(I, 0, 2);  // ← ADD THIS

    float m30 = calculate_m(I, 3, 0);
    float m12 = calculate_m(I, 1, 2);
    float m21 = calculate_m(I, 2, 1);
    float m03 = calculate_m(I, 0, 3);

    float M30 = m30 - 3.0f * cx * m20 + 2.0f * std::pow(cx, 3) * m00;
    float M12 = m12 - 2.0f * cy * m11 - cx * m02 + 2.0f * std::pow(cy, 2) * m10;
    float M21 = m21 - 2.0f * cx * m11 - cy * m20 + 2.0f * std::pow(cx, 2) * m01;
    float M03 = m03 - 3.0f * cy * m02 + 2.0f * std::pow(cy, 3) * m00;

    float term1 = std::pow((M30 - 3.0f * M12), 2);
    float term2 = std::pow((3.0f * M21 - M03), 2);

    return (term1 + term2) / std::pow(m00, 5);
}

float calculate_M4(const cv::Mat& I) {
    float m10 = calculate_m(I, 1, 0);
    float m01 = calculate_m(I, 0, 1);
    float m00 = calculate_m(I, 0, 0);

    float cx = m10 / m00;
    float cy = m01 / m00;

    float m30 = calculate_m(I, 3, 0);
    float m12 = calculate_m(I, 1, 2);
    float m21 = calculate_m(I, 2, 1);
    float m03 = calculate_m(I, 0, 3);
    float m20 = calculate_m(I, 2, 0);
    float m11 = calculate_m(I, 1, 1);
    float m02 = calculate_m(I, 0, 2);

    float M30 = m30 - 3.0f * cx * m20 + 2.0f * std::pow(cx, 3) * m00;
    float M12 = m12 - 2.0f * cy * m11 - cx * m02 + 2.0f * std::pow(cy, 2) * m10;
    float M21 = m21 - 2.0f * cx * m11 - cy * m20 + 2.0f * std::pow(cx, 2) * m01;
    float M03 = m03 - 3.0f * cy * m02 + 2.0f * std::pow(cy, 3) * m00;

    float term1 = std::pow((M30 + M12), 2);
    float term2 = std::pow((M21 + M03), 2);

    return (term1 + term2) / std::pow(m00, 5);
}

float calculate_M5(const cv::Mat& I) {
    float m10 = calculate_m(I, 1, 0);
    float m01 = calculate_m(I, 0, 1);
    float m00 = calculate_m(I, 0, 0);

    float cx = m10 / m00;
    float cy = m01 / m00;

    float m30 = calculate_m(I, 3, 0);
    float m12 = calculate_m(I, 1, 2);
    float m21 = calculate_m(I, 2, 1);
    float m03 = calculate_m(I, 0, 3);
    float m20 = calculate_m(I, 2, 0);
    float m11 = calculate_m(I, 1, 1);
    float m02 = calculate_m(I, 0, 2);

    float M30 = m30 - 3.0f * cx * m20 + 2.0f * std::pow(cx, 3) * m00;
    float M12 = m12 - 2.0f * cy * m11 - cx * m02 + 2.0f * std::pow(cy, 2) * m10;
    float M21 = m21 - 2.0f * cx * m11 - cy * m20 + 2.0f * std::pow(cx, 2) * m01;
    float M03 = m03 - 3.0f * cy * m02 + 2.0f * std::pow(cy, 3) * m00;

    float A = M30 - 3.0f * M12;
    float B = M30 + M12;
    float C = 3.0f * M21 - M03;
    float D = M21 + M03;

    float term1 = A * B * (std::pow(B, 2) - 3.0f * std::pow(D, 2));
    float term2 = C * D * (3.0f * std::pow(B, 2) - std::pow(D, 2));

    return (term1 + term2) / std::pow(m00, 10);
}

float calculate_M6(const cv::Mat& I) {
    float m10 = calculate_m(I, 1, 0);
    float m01 = calculate_m(I, 0, 1);
    float m00 = calculate_m(I, 0, 0);

    float cx = m10 / m00;
    float cy = m01 / m00;

    float m30 = calculate_m(I, 3, 0);
    float m12 = calculate_m(I, 1, 2);
    float m21 = calculate_m(I, 2, 1);
    float m03 = calculate_m(I, 0, 3);
    float m20 = calculate_m(I, 2, 0);
    float m11 = calculate_m(I, 1, 1);
    float m02 = calculate_m(I, 0, 2);

    float M20 = m20 - (std::pow(m10, 2) / m00);
    float M02 = m02 - (std::pow(m01, 2) / m00);
    float M11 = m11 - ((m10 * m01) / m00);

    float M30 = m30 - 3.0f * cx * m20 + 2.0f * std::pow(cx, 3) * m00;
    float M12 = m12 - 2.0f * cy * m11 - cx * m02 + 2.0f * std::pow(cy, 2) * m10;
    float M21 = m21 - 2.0f * cx * m11 - cy * m20 + 2.0f * std::pow(cx, 2) * m01;
    float M03 = m03 - 3.0f * cy * m02 + 2.0f * std::pow(cy, 3) * m00;

    float B = M30 + M12;
    float D = M21 + M03;

    float term1 = (M20 - M02) * (std::pow(B, 2) - std::pow(D, 2));
    float term2 = 4.0f * M11 * B * D;

    return (term1 + term2) / std::pow(m00, 6.5f);
}

float calculate_M7(const cv::Mat& I) {
    float m10 = calculate_m(I, 1, 0);
    float m01 = calculate_m(I, 0, 1);
    float m00 = calculate_m(I, 0, 0);

    float cx = m10 / m00;
    float cy = m01 / m00;

    float m30 = calculate_m(I, 3, 0);
    float m12 = calculate_m(I, 1, 2);
    float m21 = calculate_m(I, 2, 1);
    float m03 = calculate_m(I, 0, 3);
    float m20 = calculate_m(I, 2, 0);
    float m11 = calculate_m(I, 1, 1);
    float m02 = calculate_m(I, 0, 2);

    float M30 = m30 - 3.0f * cx * m20 + 2.0f * std::pow(cx, 3) * m00;
    float M12 = m12 - 2.0f * cy * m11 - cx * m02 + 2.0f * std::pow(cy, 2) * m10;
    float M21 = m21 - 2.0f * cx * m11 - cy * m20 + 2.0f * std::pow(cx, 2) * m01;
    float M03 = m03 - 3.0f * cy * m02 + 2.0f * std::pow(cy, 3) * m00;

    float A = M30 - 3.0f * M12;
    float B = M30 + M12;
    float C = 3.0f * M21 - M03;
    float D = M21 + M03;

    float term1 = C * B * (std::pow(B, 2) - 3.0f * std::pow(D, 2));
    float term2 = A * D * (3.0f * std::pow(B, 2) - std::pow(D, 2));

    return (term1 - term2) / std::pow(m00, 10);
}

double momentDistance(const float a[7], const float b[7]) {
    static const double w[4] = {1.0, 1.0, 0.8, 0.6};
    double dist = 0.0;
    for (int i = 0; i < 4; ++i) {
        if (a[i] == 0 || b[i] == 0) continue;
        double diff = std::log(std::abs(a[i])) - std::log(std::abs(b[i]));
        dist += w[i] * diff * diff;
    }
    return std::sqrt(dist);
}

float calculate_circularity(const cv::Mat& I) {
    CV_Assert(I.type() == CV_8UC1);

    int area = 0;
    int perimeter = 0;

    for (int i = 0; i < I.rows; i++) {
        for (int j = 0; j < I.cols; j++) {
            if (I.at<uint8_t>(i, j) <= 128) continue;

            ++area;

            bool isBorder = false;
            int dx[] = {-1, 1, 0, 0};
            int dy[] = {0, 0, -1, 1};
            for (int d = 0; d < 4; ++d) {
                int ni = i + dy[d];
                int nj = j + dx[d];
                if (ni < 0 || ni >= I.rows || nj < 0 || nj >= I.cols
                    || I.at<uint8_t>(ni, nj) <= 128) {
                    isBorder = true;
                    break;
                }
            }
            if (isBorder) ++perimeter;
        }
    }

    if (perimeter == 0) return 0.0f;

    return (4.0f * (float)M_PI * area) / ((float)perimeter * (float)perimeter);
}
