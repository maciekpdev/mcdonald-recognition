#include "threshold.hpp"

cv::Mat& threshold(cv::Mat& I, int X) {
  CV_Assert(I.type() == CV_8UC1);
  cv::Mat_<uchar> _I = I;

  for (int i = 0; i < I.rows; i++) {
    for (int j = 0; j < I.cols; j++) {
      uchar& pixel = _I(i, j);

      if (pixel > X)
        pixel = 255;
      else
        pixel = 0;
    }
  }

  return I;
}

int otsuThreshold(const cv::Mat& I) {
  CV_Assert(I.type() == CV_8UC1);

  long histogram[256] = {0};
  for (int i = 0; i < I.rows; i++) {
    const uchar* row = I.ptr<uchar>(i);
    for (int j = 0; j < I.cols; j++) {
      histogram[row[j]]++;
    }
  }

  const long total = static_cast<long>(I.rows) * I.cols;

  double sum_total = 0.0;
  for (int t = 0; t < 256; t++) {
    sum_total += static_cast<double>(t) * histogram[t];
  }

  double sum_background = 0.0;
  long weight_background = 0;

  double max_variance = -1.0;
  int best_threshold = 0;

  for (int t = 0; t < 256; t++) {
    weight_background += histogram[t];
    if (weight_background == 0)
      continue;

    long weight_foreground = total - weight_background;
    if (weight_foreground == 0)
      break;

    sum_background += static_cast<double>(t) * histogram[t];

    double mean_background = sum_background / weight_background;
    double mean_foreground =
        (sum_total - sum_background) / weight_foreground;

    double mean_diff = mean_background - mean_foreground;
    double between_variance = static_cast<double>(weight_background) *
                              weight_foreground * mean_diff * mean_diff;

    if (between_variance > max_variance) {
      max_variance = between_variance;
      best_threshold = t;
    }
  }

  return best_threshold;
}

double otsuThreshold(const cv::Mat& src, cv::Mat& dst) {
  CV_Assert(src.type() == CV_8UC1);

  int t = otsuThreshold(src);

  dst.create(src.rows, src.cols, CV_8UC1);
  for (int i = 0; i < src.rows; i++) {
    const uchar* src_row = src.ptr<uchar>(i);
    uchar* dst_row = dst.ptr<uchar>(i);
    for (int j = 0; j < src.cols; j++) {
      dst_row[j] = (src_row[j] > t) ? 255 : 0;
    }
  }

  return static_cast<double>(t);
}
