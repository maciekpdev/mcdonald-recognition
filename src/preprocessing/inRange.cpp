#include "inRange.hpp"

cv::Mat inRange(const cv::Mat& src, const cv::Scalar& lowerb, const cv::Scalar& upperb) {
    CV_Assert(src.type() == CV_8UC3);

    cv::Mat mask(src.rows, src.cols, CV_8UC1);

    for (int r = 0; r < src.rows; ++r) {
        const cv::Vec3b* srcRow = src.ptr<cv::Vec3b>(r);
        uchar* maskRow = mask.ptr<uchar>(r);

        for (int c = 0; c < src.cols; ++c) {
            const cv::Vec3b& px = srcRow[c];
            bool inBounds = true;
            for (int ch = 0; ch < 3; ++ch) {
                if (px[ch] < lowerb[ch] || px[ch] > upperb[ch]) {
                    inBounds = false;
                    break;
                }
            }
            maskRow[c] = inBounds ? 255 : 0;
        }
    }
    return mask;
}
