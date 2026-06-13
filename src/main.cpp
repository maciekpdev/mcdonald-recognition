#include <algorithm>
#include <condition_variable>
#include <invariants/extract_invariants.hpp>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <preprocessing/filters.hpp>
#include <selection/selection.hpp>
#include <invariants/moments/moments.hpp>

int main() {
  cv::Mat logo_image = cv::imread("../mcdonald-logo-5.jpg");
  Invariants template_inv;
  if (!logo_image.empty()) {
    cv::Mat logo_gray;
    cv::cvtColor(logo_image, logo_gray, cv::COLOR_BGR2GRAY);

    cv::Mat logo_binary;
    cv::threshold(logo_gray, logo_binary, 127, 255, cv::THRESH_BINARY);

    cv::imshow("Logo Binary", logo_binary);

    template_inv = extract_invariants(logo_binary);

    std::cout << "\nTemplate moments (mcdonald-logo):\n";
    std::cout << "M1: " << template_inv.M[0] << "\n";
    std::cout << "M2: " << template_inv.M[1] << "\n";
    std::cout << "M3: " << template_inv.M[2] << "\n";
    std::cout << "M4: " << template_inv.M[3] << "\n";
    std::cout << "M5: " << template_inv.M[4] << "\n";
    std::cout << "M6: " << template_inv.M[5] << "\n";
    std::cout << "M7: " << template_inv.M[6] << "\n";
    std::cout << "Circularity: " << template_inv.circularity << "\n";
  }

  cv::Mat image = cv::imread("../mcdonald_3.jpg");
  if (image.empty()) {
    std::cerr << "Nie można wczytać pliku graficznego!" << std::endl;
    return -1;
  }

  cv::Mat usredniajacy = gaussianBlur(image);
  cv::imshow("Usredniajacy", usredniajacy);

  cv::Mat hsv;
  cv::cvtColor(image, hsv, cv::COLOR_BGR2HSV);

  // --- maska żółtego ---
  cv::Scalar lower_yellow(15, 100, 50);
  cv::Scalar upper_yellow(30, 255, 255);
  cv::Mat yellow_mask;
  cv::inRange(hsv, lower_yellow, upper_yellow, yellow_mask);

  // --- maska szarego/białego (małe M na szkle) ---
  // niska saturacja + wysoka jasność
  cv::Scalar lower_gray(0, 0, 160);
  cv::Scalar upper_gray(180, 60, 255);
  cv::Mat gray_mask;
  cv::inRange(hsv, lower_gray, upper_gray, gray_mask);

  // --- połącz obie maski ---
  cv::Mat combined_mask;
  cv::bitwise_or(yellow_mask, gray_mask, combined_mask);

  // --- wyciągnij kanał V i zastosuj połączoną maskę ---
  std::vector<cv::Mat> hsv_channels;
  cv::split(hsv, hsv_channels);
  cv::Mat v_channel = hsv_channels[2];

  cv::Mat yellow_gray;
  cv::bitwise_and(v_channel, v_channel, yellow_gray, combined_mask);

  cv::Mat mcdonald_logo_binary;
  double thresh_val = cv::threshold(yellow_gray, mcdonald_logo_binary, 0, 255,
                                    cv::THRESH_BINARY | cv::THRESH_OTSU);

  std::cout << "Optymalny próg jasności Otsu wyniósł: " << thresh_val
            << std::endl;
  cv::imshow("mcdonald_logo_binary", mcdonald_logo_binary);

  int num_labels = 0;
  cv::Mat labels = connectedComponents(mcdonald_logo_binary, num_labels);
  auto comps = collectComponents(labels, num_labels);

  std::cout << "Znaleziono " << num_labels << " komponentow\n";

  const int img_area = image.rows * image.cols;
  const int min_area = std::max(20, int(0.0003 * img_area));
  const int max_area = int(0.5 * img_area);

  cv::Mat overlay = image.clone();
  int kept = 0;
  // for (int i = 1; i <= num_labels; ++i) {
  //   const auto &c = comps[i];
  //   // if (c.area < min_area || c.area > max_area)
  //   //   continue;
  //   // if (c.aspect() < 0.5 || c.aspect() > 2.0)
  //   //   continue;
  //   // if (c.fill() < 0.30 || c.fill() > 0.95)
  //   //   continue;

  //   ++kept;
  //   cv::rectangle(overlay, cv::Point(c.xmin, c.ymin), cv::Point(c.xmax, c.ymax),
  //                 cv::Scalar(0, 255, 0), 2);
  //   cv::circle(overlay, cv::Point(int(c.cx), int(c.cy)), 3,
  //              cv::Scalar(0, 0, 255), -1);

  //   std::cout << "  L=" << c.label << "  area=" << c.area
  //             << "  bbox=" << c.bbox_w() << "x" << c.bbox_h()
  //             << "  aspect=" << c.aspect() << "  fill=" << c.fill() << "\n";
  // }
  // std::cout << "Po filtracji zostalo " << kept << " kandydatow na logo M\n";

  const double THRESHOLD = 6.0;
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
      std::cout << "  L=" << c.label << "  circularity=" << compInv.circularity << "\n";

      if (compInv.circularity < 0.05 || compInv.circularity > 0.18)
          continue;

      double dist = momentDistance(compInv.M, template_inv.M);
      std::cout << "  L=" << c.label << "  dist=" << dist << "\n";
      if (dist > THRESHOLD)
          continue;

      ++kept;
      cv::rectangle(overlay, cv::Point(c.xmin, c.ymin), cv::Point(c.xmax, c.ymax),
                    cv::Scalar(0, 255, 0), 2);
      cv::circle(overlay, cv::Point(int(c.cx), int(c.cy)), 3,
                 cv::Scalar(0, 0, 255), -1);

      std::cout << "  L=" << c.label << "  area=" << c.area
                << "  bbox=" << c.bbox_w() << "x" << c.bbox_h()
                << "  aspect=" << c.aspect() << "  fill=" << c.fill()
                << "  dist=" << dist << "  circularity=" << compInv.circularity << "\n";
  }

  cv::Mat label_vis = colorizeLabels(labels, num_labels);
  cv::imshow("CCL (kolorowane segmenty)", label_vis);
  cv::imshow("Kandydaci (bbox+srodek masy)", overlay);

  cv::waitKey(0);
  return 0;
}
