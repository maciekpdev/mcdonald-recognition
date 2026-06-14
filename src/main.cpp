#include <algorithm>

#include <invariants/invariants.hpp>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <preprocessing/filters.hpp>
#include <preprocessing/threshold.hpp>
#include <preprocessing/split.hpp>
#include <selection/selection.hpp>
#include <invariants/moments/moments.hpp>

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

void drawRectangle(cv::Mat& img,
                   cv::Point pt1,
                   cv::Point pt2,
                   cv::Scalar color,
                   int thickness = 1)
{
    if (thickness == -1) {
        // Filled rectangle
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

    // Draw 4 sides as thick lines
    // Clamp helper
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

int main() {
  Invariants template_inv = extract_template_invariants("../mcdonald-logo.jpg");
  Invariants template_inv2 = extract_template_invariants("../mcdonald-logo-2.jpg");
  template_inv = average_invariants({template_inv, template_inv2});

  cv::Mat image = cv::imread("../mcdonald_3.jpg");
  if (image.empty()) {
    std::cerr << "Nie można wczytać pliku graficznego!" << std::endl;
    return -1;
  }

  cv::Mat usredniajacy = gaussianBlur(image);

  cv::Mat hsv;
  cv::cvtColor(image, hsv, cv::COLOR_BGR2HSV);

  cv::Scalar lower_yellow(15, 100, 50);
  cv::Scalar upper_yellow(30, 255, 255);
  cv::Mat yellow_mask = inRange(hsv, lower_yellow, upper_yellow);

  std::vector<cv::Mat> hsv_channels = split(hsv);
  cv::Mat v_channel = hsv_channels[2];

  cv::Mat yellow_gray = applyMask(v_channel, yellow_mask);

  cv::Mat mcdonald_logo_binary;
  double thresh_val = otsuThreshold(yellow_gray, mcdonald_logo_binary);

  std::cout << "Optymalny próg jasności Otsu wyniósł: " << thresh_val
            << std::endl;
  cv::imshow("mcdonald_logo_binary", mcdonald_logo_binary);

  int num_labels = 0;
  cv::Mat labels = connectedComponents(mcdonald_logo_binary, num_labels);
  auto comps = collectComponents(labels, num_labels);

  std::cout << "Znaleziono " << num_labels << " komponentow\n";

  const int img_area = image.rows * image.cols;
  const int min_area = std::max(20, int(0.001 * img_area));
  const int max_area = int(0.5 * img_area);

  cv::Mat overlay = image.clone();
  int kept = 0;

  const double THRESHOLD = 2.5;
  for (int i = 1; i <= num_labels; ++i) {
      const auto &c = comps[i];
      if (c.area < min_area || c.area > max_area)
          continue;
      if (c.fill() < 0.20 || c.fill() > 0.80)
          continue;
      if (c.aspect() < 0.5 || c.aspect() > 2.0)
          continue;

      cv::Rect roi(c.xmin, c.ymin, c.bbox_w(), c.bbox_h());
      cv::Mat compMask = mcdonald_logo_binary(roi);

      Invariants compInv = extract_invariants(compMask);
      std::cout << "\nL=" << c.label << "  circularity=" << compInv.circularity << "\n";

      const double CIRC_BAND = 0.035;
      std::cout << "  circ_diff=" << std::fabs(compInv.circularity - template_inv.circularity) << "\n";
      if (std::fabs(compInv.circularity - template_inv.circularity) > CIRC_BAND)
          continue;

      double dist = momentDistance(compInv.M, template_inv.M);
      std::cout << "L=" << c.label << "  dist=" << dist << "\n";
      if (dist > THRESHOLD)
          continue;

      ++kept;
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
  }

  cv::Mat label_vis = colorizeLabels(labels, num_labels);
  cv::imshow("CCL (kolorowane segmenty)", label_vis);
  cv::imshow("Kandydaci (bbox+srodek masy)", overlay);

  cv::waitKey(0);
  return 0;
}
