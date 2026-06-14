#include <algorithm>
#include <condition_variable>
#include <invariants/extract_invariants.hpp>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <preprocessing/filters.hpp>
#include <selection/selection.hpp>
#include <invariants/moments/moments.hpp>

Invariants average_invariants(const std::vector<Invariants>& data)
{
    Invariants avg{};

    if (data.empty()) return avg;

    for (int i = 0; i < 7; i++) {
        avg.M[i] = 0.0f;
    }
    avg.circularity = 0.0f;

    for (const auto& inv : data) {
        for (int i = 0; i < 7; i++) {
            avg.M[i] += inv.M[i];
        }
        avg.circularity += inv.circularity;
    }

    float n = static_cast<float>(data.size());

    for (int i = 0; i < 7; i++) {
        avg.M[i] /= n;
    }

    avg.circularity /= n;

    return avg;
}

int main() {
  cv::Mat logo_image = cv::imread("../mcdonald-logo.jpg");
  Invariants template_inv;
  if (!logo_image.empty()) {
    cv::Mat logo_gray;
    cv::cvtColor(logo_image, logo_gray, cv::COLOR_BGR2GRAY);

    cv::Mat logo_binary;
    cv::threshold(logo_gray, logo_binary, 127, 255, cv::THRESH_BINARY);

    cv::imshow("Logo Binary", logo_binary);

    template_inv = extract_invariants(logo_binary);
  }

  cv::Mat logo_image2 = cv::imread("../mcdonald-logo-2.jpg");
  Invariants template_inv2;
  if (!logo_image2.empty()) {
    cv::Mat logo_gray;
    cv::cvtColor(logo_image2, logo_gray, cv::COLOR_BGR2GRAY);

    cv::Mat logo_binary;
    cv::threshold(logo_gray, logo_binary, 127, 255, cv::THRESH_BINARY);

    cv::imshow("Logo Binary", logo_binary);

    template_inv2 = extract_invariants(logo_binary);
  }

  template_inv = average_invariants({template_inv, template_inv2});

  std::cout << "\nTemplate moments (mcdonald-logo):\n";
  std::cout << "M1: " << template_inv.M[0] << "\n";
  std::cout << "M2: " << template_inv.M[1] << "\n";
  std::cout << "M3: " << template_inv.M[2] << "\n";
  std::cout << "M4: " << template_inv.M[3] << "\n";
  std::cout << "M5: " << template_inv.M[4] << "\n";
  std::cout << "M6: " << template_inv.M[5] << "\n";
  std::cout << "M7: " << template_inv.M[6] << "\n";
  std::cout << "Circularity: " << template_inv.circularity << "\n";

  cv::Mat image = cv::imread("../mcdonald_2.jpg");
  if (image.empty()) {
    std::cerr << "Nie można wczytać pliku graficznego!" << std::endl;
    return -1;
  }

  cv::Mat deglared;
  cv::bilateralFilter(image, deglared, 9, 150, 75);
  cv::imshow("Deglared", deglared);


  cv::Mat usredniajacy = gaussianBlur(image);
  cv::imshow("Usredniajacy", usredniajacy);

  cv::Mat hsv;
  cv::cvtColor(image, hsv, cv::COLOR_BGR2HSV);

  // --- maska żółtego ---
  cv::Scalar lower_yellow(15, 100, 50);
  cv::Scalar upper_yellow(30, 255, 255);
  cv::Mat yellow_mask;
  cv::inRange(hsv, lower_yellow, upper_yellow, yellow_mask);

  // --- wyciągnij kanał V i zastosuj połączoną maskę ---
  std::vector<cv::Mat> hsv_channels;
  cv::split(hsv, hsv_channels);
  cv::Mat v_channel = hsv_channels[2];

  cv::Mat yellow_gray;
  cv::bitwise_and(v_channel, v_channel, yellow_gray, yellow_mask);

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
  const int min_area = std::max(20, int(0.001 * img_area));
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
      cv::rectangle(overlay,
                    cv::Point(c.xmin, c.ymin),
                    cv::Point(c.xmax, c.ymax),
                    cv::Scalar(0, 255, 0), 2);

      cv::circle(overlay,
                 cv::Point(int(c.cx), int(c.cy)),
                 3,
                 cv::Scalar(0, 0, 255), -1);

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
                  cv::Scalar(0, 255, 0),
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
