#include "classify.hpp"

#include <invariants/moments/moments.hpp>

void drawRectangle(
    cv::Mat& img,
    cv::Point pt1,
    cv::Point pt2,
    cv::Scalar color,
    int thickness
)
{
    if (thickness == -1) {
        for (int y = pt1.y; y <= pt2.y; ++y) {
            if (y < 0 || y >= img.rows) continue;
            cv::Vec3b* row = img.ptr<cv::Vec3b>(y);
            for (int x = pt1.x; x <= pt2.x; ++x) {
                if (x < 0 || x >= img.cols) continue;
                row[x] = cv::Vec3b((uchar)color[0], (uchar)color[1], (uchar)color[2]);
            }
        }
        return;
    }

    auto setPixel = [&](int x, int y) {
        if (x >= 0 && x < img.cols && y >= 0 && y < img.rows) {
            img.at<cv::Vec3b>(y, x) = cv::Vec3b(
                (uchar)color[0], (uchar)color[1], (uchar)color[2]);
        }
    };

    auto drawHLine = [&](int y, int x1, int x2) {
        for (int t = 0; t < thickness; ++t) {
            for (int x = x1; x <= x2; ++x)
                setPixel(x, y + t);
        }
    };

    auto drawVLine = [&](int x, int y1, int y2) {
        for (int t = 0; t < thickness; ++t) {
            for (int y = y1; y <= y2; ++y)
                setPixel(x + t, y);
        }
    };

    drawHLine(pt1.y, pt1.x, pt2.x);
    drawHLine(pt2.y - thickness + 1, pt1.x, pt2.x);
    drawVLine(pt1.x, pt1.y, pt2.y);
    drawVLine(pt2.x - thickness + 1, pt1.y, pt2.y);
}

bool classify_mcdonald_logo(
    cv::Mat& overlay,
    const Component& c,
    const Invariants& template_inv,
    cv::Mat& mcdonald_logo_binary
) {
    const int img_area = overlay.rows * overlay.cols;
    const int min_area = std::max(20, int(0.001 * img_area));
    const int max_area = int(0.5 * img_area);

    if (c.area < min_area || c.area > max_area)
        return false;
    if (c.fill() < 0.20 || c.fill() > 0.80)
        return false;
    if (c.aspect() < 0.5 || c.aspect() > 2.0)
        return false;

    cv::Rect roi(c.xmin, c.ymin, c.bbox_w(), c.bbox_h());
    cv::Mat compMask = mcdonald_logo_binary(roi);

    Invariants compInv = extract_invariants(compMask);
    std::cout << "\nL=" << c.label << "  circularity=" << compInv.circularity << "\n";

    const double CIRC_BAND = 0.01;
    std::cout << " circ_diff=" << std::fabs(compInv.circularity - template_inv.circularity) << "\n";
    if (std::fabs(compInv.circularity - template_inv.circularity) > CIRC_BAND)
        return false;

    double dist = momentDistance(compInv.M, template_inv.M);
    std::cout << "L=" << c.label << "  dist=" << dist << "\n";
    if (dist > THRESHOLD)
        return false;

    drawRectangle(overlay,
                  cv::Point(c.xmin, c.ymin),
                  cv::Point(c.xmax, c.ymax),
                  cv::Scalar(0, 0, 255), 3);

    int baseLine = 0;
    cv::Size textSize = cv::getTextSize(std::to_string(c.label),
                                        cv::FONT_HERSHEY_SIMPLEX,
                                        0.6,
                                        2,
                                        &baseLine);
    cv::Point textOrg(c.xmin,
                      std::max(0, c.ymin - 5));

    cv::putText(overlay,
                std::to_string(c.label),
                textOrg,
                cv::FONT_HERSHEY_SIMPLEX,
                0.6,
                cv::Scalar(0, 0, 255),
                2);
    std::cout << "Label " << c.label << " moments:\n";
    std::cout << "M1: " << compInv.M[0] << "\n";
    std::cout << "M2: " << compInv.M[1] << "\n";
    std::cout << "M3: " << compInv.M[2] << "\n";
    std::cout << "M4: " << compInv.M[3] << "\n";
    std::cout << "M5: " << compInv.M[4] << "\n";
    std::cout << "M6: " << compInv.M[5] << "\n";
    std::cout << "M7: " << compInv.M[6] << "\n";

    return true;
}
