#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>

cv::Mat applyKernel(const cv::Mat &I, const cv::Mat &kernel,
                    const float norm_factor) {
  CV_Assert(I.type() == CV_8UC3);
  CV_Assert(kernel.type() == CV_32F);

  int kRows = kernel.rows;
  int kCols = kernel.cols;
  int kCenterY = kRows / 2;
  int kCenterX = kCols / 2;

  cv::Mat output = I.clone();

  for (int y = kCenterY; y < I.rows - kCenterY; y++) {
    for (int x = kCenterX; x < I.cols - kCenterX; x++) {
      cv::Vec3f sum(0, 0, 0);

      for (int m = 0; m < kRows; m++) {
        for (int n = 0; n < kCols; n++) {
          int yy = y + (m - kCenterY);
          int xx = x + (n - kCenterX);

          cv::Vec3b pixel = I.at<cv::Vec3b>(yy, xx);
          float kVal = kernel.at<float>(m, n);

          for (int c = 0; c < 3; c++) {
            sum[c] += (float)pixel[c] * (float)kVal;
          }
        }
      }

      cv::Vec3b &outPixel = output.at<cv::Vec3b>(y, x);

      for (int c = 0; c < 3; c++) {
        float value = (float)sum[c] * (float)norm_factor;
        value = std::min(255, std::max(0, (int)std::abs(value)));
        outPixel[c] = static_cast<uchar>(value);
      }
    }
  }

  return output;
}

cv::Mat gaussianBlur(const cv::Mat &I) {
  cv::Mat kernel = (
      cv::Mat_<float>(3, 3) <<
      1, 2, 1,
      2, 4, 2,
      1, 2, 1
  );
  return applyKernel(I, kernel, 1.0f / 16.0f);
}

cv::Mat applyMask(const cv::Mat &src, const cv::Mat &mask) {
  CV_Assert(src.type() == CV_8UC1);
  CV_Assert(mask.type() == CV_8UC1);
  CV_Assert(mask.rows == src.rows && mask.cols == src.cols);

  cv::Mat dst(src.rows, src.cols, CV_8UC1);

  for (int i = 0; i < src.rows; i++) {
    const uchar *row_src = src.ptr<uchar>(i);
    const uchar *row_mask = mask.ptr<uchar>(i);
    uchar *row_dst = dst.ptr<uchar>(i);

    for (int j = 0; j < src.cols; j++) {
      row_dst[j] = (row_mask[j] != 0) ? row_src[j] : 0;
    }
  }

  return dst;
}

cv::Mat sobelX(const cv::Mat &I) {
  cv::Mat kernel = (
      cv::Mat_<float>(3, 3) <<
      -1, 0, 1,
      -2, 0, 2,
      -1, 0, 1
  );

  return applyKernel(I, kernel, 1.0f);
}

cv::Mat sobelY(const cv::Mat &I) {
  cv::Mat kernel = (
      cv::Mat_<float>(3, 3) <<
      -1, -2, -1,
      0, 0, 0,
      1, 2, 1
  );

  return applyKernel(I, kernel);
}

cv::Mat magnitude(const cv::Mat& gx, const cv::Mat& gy) {
    CV_Assert(gx.size() == gy.size());
    CV_Assert(gx.type() == CV_32F);
    CV_Assert(gy.type() == CV_32F);

    cv::Mat result(gx.rows, gx.cols, CV_32F);

    for (int y = 0; y < gx.rows; ++y) {
        for (int x = 0; x < gx.cols; ++x) {
            float dx = gx.at<float>(y, x);
            float dy = gy.at<float>(y, x);

            result.at<float>(y, x) =
                std::sqrt(dx * dx + dy * dy);
        }
    }

    return result;
}

cv::Mat sobel(const cv::Mat &I) {
  cv::Mat gx = sobelX(I);
  cv::Mat gy = sobelY(I);

  return magnitude(gx, gy);
}
