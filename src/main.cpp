#include <classification/classify.hpp>
#include <invariants/invariants.hpp>
#include <opencv2/opencv.hpp>
#include <preprocessing/filters.hpp>
#include <preprocessing/threshold.hpp>
#include <preprocessing/split.hpp>
#include <preprocessing/inRange.hpp>
#include <selection/selection.hpp>
#include <invariants/moments/moments.hpp>

#include <algorithm>
#include <iostream>

int main() {
    cv::Mat logo_image = cv::imread("../mcdonald-logo.jpg");
    if (logo_image.empty()) {
        std::cerr << "Cannot load mcdonald-logo.jpg" << std::endl;
        return -1;
    }

  Invariants template_inv = extract_template_invariants(logo_image);
  cv::Mat logo_image2 = cv::imread("../mcdonald-logo-2.jpg");
  if (logo_image2.empty()) {
      std::cerr << "Cannot load mcdonald-logo-2.jpg" << std::endl;
      return -1;
  }
  Invariants template_inv2 = extract_template_invariants(logo_image2);
  cv::imshow("logo_image", logo_image);
  cv::imshow("logo_image2", logo_image2);

  template_inv = average_invariants({template_inv, template_inv2});

  std::cout << "Template invariants ";
  std::cout << "M1: " << template_inv.M[0] << "\n";
  std::cout << "M2: " << template_inv.M[1] << "\n";
  std::cout << "M3: " << template_inv.M[2] << "\n";
  std::cout << "M4: " << template_inv.M[3] << "\n";
  std::cout << "M5: " << template_inv.M[4] << "\n";
  std::cout << "M6: " << template_inv.M[5] << "\n";
  std::cout << "M7: " << template_inv.M[6] << "\n";
  std::cout << "Circularity: " << template_inv.circularity << "\n";

  std::vector<std::string> image_paths = {
    "../mcdonald_1.jpg",
  };

  int j = 0;

  for(const auto& path: image_paths) {
      cv::Mat image = cv::imread(path);
      if (image.empty()) {
        std::cerr << "Cannot load " << path << std::endl;
        return -1;
      }

      //cv::Mat blurred = gaussianBlur(image);
      cv::Mat sobeled = sobel(image);
      cv::imshw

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

      std::cout << "Optimal otsu threshold: " << thresh_val
                << std::endl;
      cv::imshow("mcdonald_logo_binary " + std::to_string(j), mcdonald_logo_binary);

      int num_labels = 0;
      cv::Mat labels = connectedComponents(mcdonald_logo_binary, num_labels);
      auto comps = collectComponents(labels, num_labels);

      cv::Mat coloredLabels = colorizeLabels(labels, num_labels);
      cv::imshow("Colored segments " + std::to_string(j), coloredLabels);

      cv::Mat overlay = image.clone();
      int classifiedCount = 0;

      for (int i = 1; i <= num_labels; ++i) {
          if (classify_mcdonald_logo(overlay, comps[i], template_inv, mcdonald_logo_binary)) {
              classifiedCount++;
          }
      }

      std::cout << "Classified " << classifiedCount << " out of " << num_labels << " components\n";

      cv::imshow("Classified logos " + std::to_string(j), overlay);

      j++;
  }

  cv::waitKey(0);
  return 0;
}
