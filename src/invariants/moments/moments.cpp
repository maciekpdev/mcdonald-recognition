#include <opencv2/opencv.hpp>
#include <cmath>

double calculate_m(const cv::Mat& I, int n, int m) {
    CV_Assert(I.type() == CV_8UC1);

    double result = 0.0;

    for (int i = 0; i < I.rows; i++) {
        for (int j = 0; j < I.cols; j++) {
            if (I.at<uint8_t>(i, j) > 128) {
                result += std::pow((double)j, n) * std::pow((double)i, m);
            }
        }
    }

    return result;
}

double calculate_M1(const cv::Mat& I) {
    double m20 = calculate_m(I, 2, 0);
    double m10 = calculate_m(I, 1, 0);
    double m00 = calculate_m(I, 0, 0);

    double M20 = m20 - (std::pow(m10, 2) / m00);

    double m02 = calculate_m(I, 0, 2);
    double m01 = calculate_m(I, 0, 1);

    double M02 = m02 - (std::pow(m01, 2) / m00);

    return (M20 + M02) / std::pow(m00, 2);
}

double calculate_M2(const cv::Mat& I) {
    double m20 = calculate_m(I, 2, 0);
    double m10 = calculate_m(I, 1, 0);
    double m00 = calculate_m(I, 0, 0);

    double M20 = m20 - (std::pow(m10, 2) / m00);

    double m02 = calculate_m(I, 0, 2);
    double m01 = calculate_m(I, 0, 1);
    double m11 = calculate_m(I, 1, 1);

    double M02 = m02 - (std::pow(m01, 2) / m00);
    double M11 = m11 - ((m10 * m01) / m00);

    double term1 = std::pow((M20 - M02), 2);
    double term2 = 4.0 * std::pow(M11, 2);

    return (term1 + term2) / std::pow(m00, 4);
}

double calculate_M3(const cv::Mat& I) {
    double m10 = calculate_m(I, 1, 0);
    double m01 = calculate_m(I, 0, 1);
    double m00 = calculate_m(I, 0, 0);

    double cx = m10 / m00;
    double cy = m01 / m00;

    double m20 = calculate_m(I, 2, 0);
    double m11 = calculate_m(I, 1, 1);
    double m02 = calculate_m(I, 0, 2);

    double m30 = calculate_m(I, 3, 0);
    double m12 = calculate_m(I, 1, 2);
    double m21 = calculate_m(I, 2, 1);
    double m03 = calculate_m(I, 0, 3);

    double M30 = m30 - 3.0 * cx * m20 + 2.0 * std::pow(cx, 3) * m00;
    double M12 = m12 - 2.0 * cy * m11 - cx * m02 + 2.0 * std::pow(cy, 2) * m10;
    double M21 = m21 - 2.0 * cx * m11 - cy * m20 + 2.0 * std::pow(cx, 2) * m01;
    double M03 = m03 - 3.0 * cy * m02 + 2.0 * std::pow(cy, 3) * m00;

    double term1 = std::pow((M30 - 3.0 * M12), 2);
    double term2 = std::pow((3.0 * M21 - M03), 2);

    return (term1 + term2) / std::pow(m00, 5);
}

double calculate_M4(const cv::Mat& I) {
    double m10 = calculate_m(I, 1, 0);
    double m01 = calculate_m(I, 0, 1);
    double m00 = calculate_m(I, 0, 0);

    double cx = m10 / m00;
    double cy = m01 / m00;

    double m30 = calculate_m(I, 3, 0);
    double m12 = calculate_m(I, 1, 2);
    double m21 = calculate_m(I, 2, 1);
    double m03 = calculate_m(I, 0, 3);
    double m20 = calculate_m(I, 2, 0);
    double m11 = calculate_m(I, 1, 1);
    double m02 = calculate_m(I, 0, 2);

    double M30 = m30 - 3.0 * cx * m20 + 2.0 * std::pow(cx, 3) * m00;
    double M12 = m12 - 2.0 * cy * m11 - cx * m02 + 2.0 * std::pow(cy, 2) * m10;
    double M21 = m21 - 2.0 * cx * m11 - cy * m20 + 2.0 * std::pow(cx, 2) * m01;
    double M03 = m03 - 3.0 * cy * m02 + 2.0 * std::pow(cy, 3) * m00;

    double term1 = std::pow((M30 + M12), 2);
    double term2 = std::pow((M21 + M03), 2);

    return (term1 + term2) / std::pow(m00, 5);
}

double calculate_M5(const cv::Mat& I) {
    double m10 = calculate_m(I, 1, 0);
    double m01 = calculate_m(I, 0, 1);
    double m00 = calculate_m(I, 0, 0);

    double cx = m10 / m00;
    double cy = m01 / m00;

    double m30 = calculate_m(I, 3, 0);
    double m12 = calculate_m(I, 1, 2);
    double m21 = calculate_m(I, 2, 1);
    double m03 = calculate_m(I, 0, 3);
    double m20 = calculate_m(I, 2, 0);
    double m11 = calculate_m(I, 1, 1);
    double m02 = calculate_m(I, 0, 2);

    double M30 = m30 - 3.0 * cx * m20 + 2.0 * std::pow(cx, 3) * m00;
    double M12 = m12 - 2.0 * cy * m11 - cx * m02 + 2.0 * std::pow(cy, 2) * m10;
    double M21 = m21 - 2.0 * cx * m11 - cy * m20 + 2.0 * std::pow(cx, 2) * m01;
    double M03 = m03 - 3.0 * cy * m02 + 2.0 * std::pow(cy, 3) * m00;

    double A = M30 - 3.0 * M12;
    double B = M30 + M12;
    double C = 3.0 * M21 - M03;
    double D = M21 + M03;

    double term1 = A * B * (std::pow(B, 2) - 3.0 * std::pow(D, 2));
    double term2 = C * D * (3.0 * std::pow(B, 2) - std::pow(D, 2));

    return (term1 + term2) / std::pow(m00, 10);
}

double calculate_M6(const cv::Mat& I) {
    double m10 = calculate_m(I, 1, 0);
    double m01 = calculate_m(I, 0, 1);
    double m00 = calculate_m(I, 0, 0);

    double cx = m10 / m00;
    double cy = m01 / m00;

    double m30 = calculate_m(I, 3, 0);
    double m12 = calculate_m(I, 1, 2);
    double m21 = calculate_m(I, 2, 1);
    double m03 = calculate_m(I, 0, 3);
    double m20 = calculate_m(I, 2, 0);
    double m11 = calculate_m(I, 1, 1);
    double m02 = calculate_m(I, 0, 2);

    double M20 = m20 - (std::pow(m10, 2) / m00);
    double M02 = m02 - (std::pow(m01, 2) / m00);
    double M11 = m11 - ((m10 * m01) / m00);

    double M30 = m30 - 3.0 * cx * m20 + 2.0 * std::pow(cx, 3) * m00;
    double M12 = m12 - 2.0 * cy * m11 - cx * m02 + 2.0 * std::pow(cy, 2) * m10;
    double M21 = m21 - 2.0 * cx * m11 - cy * m20 + 2.0 * std::pow(cx, 2) * m01;
    double M03 = m03 - 3.0 * cy * m02 + 2.0 * std::pow(cy, 3) * m00;

    double B = M30 + M12;
    double D = M21 + M03;

    double term1 = (M20 - M02) * (std::pow(B, 2) - std::pow(D, 2));
    double term2 = 4.0 * M11 * B * D;

    return (term1 + term2) / std::pow(m00, 6.5);
}

double calculate_M7(const cv::Mat& I) {
    double m10 = calculate_m(I, 1, 0);
    double m01 = calculate_m(I, 0, 1);
    double m00 = calculate_m(I, 0, 0);

    double cx = m10 / m00;
    double cy = m01 / m00;

    double m30 = calculate_m(I, 3, 0);
    double m12 = calculate_m(I, 1, 2);
    double m21 = calculate_m(I, 2, 1);
    double m03 = calculate_m(I, 0, 3);
    double m20 = calculate_m(I, 2, 0);
    double m11 = calculate_m(I, 1, 1);
    double m02 = calculate_m(I, 0, 2);

    double M30 = m30 - 3.0 * cx * m20 + 2.0 * std::pow(cx, 3) * m00;
    double M12 = m12 - 2.0 * cy * m11 - cx * m02 + 2.0 * std::pow(cy, 2) * m10;
    double M21 = m21 - 2.0 * cx * m11 - cy * m20 + 2.0 * std::pow(cx, 2) * m01;
    double M03 = m03 - 3.0 * cy * m02 + 2.0 * std::pow(cy, 3) * m00;

    double A = M30 - 3.0 * M12;
    double B = M30 + M12;
    double C = 3.0 * M21 - M03;
    double D = M21 + M03;

    double term1 = C * B * (std::pow(B, 2) - 3.0 * std::pow(D, 2));
    double term2 = A * D * (3.0 * std::pow(B, 2) - std::pow(D, 2));

    return (term1 - term2) / std::pow(m00, 10);
}

double momentDistance(const double a[7], const double b[7]) {
    static const double w[7] = {1.0, 1.0, 0.8, 0.6};
    double dist = 0.0;
    for (int i = 0; i < 7; ++i) {
        if (a[i] == 0 || b[i] == 0) continue;
        double diff = std::log(std::abs(a[i])) - std::log(std::abs(b[i]));
        dist += w[i] * diff * diff;
    }
    return std::sqrt(dist);
}

double calculate_circularity(const cv::Mat& I) {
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
                if (ni < 0 || ni >= I.rows || nj < 0 || nj >= I.cols || I.at<uint8_t>(ni, nj) <= 128) {
                    isBorder = true;
                    break;
                }
            }

            if (isBorder) ++perimeter;
        }
    }

    if (perimeter == 0) return 0.0;

    double pi = std::acos(-1.0);
    return (4.0 * pi * area) / ((double)perimeter * (double)perimeter);
}
