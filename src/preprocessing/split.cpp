#include "split.hpp"

std::vector<cv::Mat> split(const cv::Mat& input) {
    CV_Assert(input.type() == CV_8UC3);

    std::vector<cv::Mat> channels(3);

    for (int c = 0; c < 3; ++c) {
        channels[c] = cv::Mat(input.rows, input.cols, CV_8UC1);
    }

    for (int y = 0; y < input.rows; ++y) {
        const cv::Vec3b* src = input.ptr<cv::Vec3b>(y);

        uchar* dst0 = channels[0].ptr<uchar>(y);
        uchar* dst1 = channels[1].ptr<uchar>(y);
        uchar* dst2 = channels[2].ptr<uchar>(y);

        for (int x = 0; x < input.cols; ++x) {
            dst0[x] = src[x][0];
            dst1[x] = src[x][1];
            dst2[x] = src[x][2];
        }
    }

    return channels;
}
