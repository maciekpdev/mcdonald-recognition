#include <opencv2/opencv.hpp>
#include <algorithm>
#include <climits>
#include <iostream>
#include <vector>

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

struct DSU {
    std::vector<int> parent, rank_;
    int make() {
        parent.push_back(int(parent.size()));
        rank_.push_back(0);
        return int(parent.size()) - 1;
    }
    int find(int x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    }
    void unite(int a, int b) {
        a = find(a); b = find(b);
        if (a == b) return;
        if (rank_[a] < rank_[b]) std::swap(a, b);
        parent[b] = a;
        if (rank_[a] == rank_[b]) ++rank_[a];
    }
};

cv::Mat connectedComponents(const cv::Mat& mask, int& num_labels) {
    CV_Assert(mask.type() == CV_8UC1);
    const int H = mask.rows, W = mask.cols;
    cv::Mat labels = cv::Mat::zeros(H, W, CV_32SC1);

    DSU dsu;
    dsu.make();

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (!mask.at<uint8_t>(y, x)) continue;

            int nb[4] = {0,0,0,0};
            if (y > 0 && x > 0)     nb[0] = labels.at<int>(y-1, x-1);
            if (y > 0)              nb[1] = labels.at<int>(y-1, x);
            if (y > 0 && x < W-1)   nb[2] = labels.at<int>(y-1, x+1);
            if (x > 0)              nb[3] = labels.at<int>(y, x-1);

            int min_lbl = 0;
            for (int v : nb) if (v && (!min_lbl || v < min_lbl)) min_lbl = v;

            if (min_lbl == 0) {
                labels.at<int>(y, x) = dsu.make();
            } else {
                labels.at<int>(y, x) = min_lbl;
                for (int v : nb) if (v) dsu.unite(min_lbl, v);
            }
        }
    }

    std::vector<int> remap(dsu.parent.size(), 0);
    int next = 0;
    for (int y = 0; y < H; ++y) {
        int* row = labels.ptr<int>(y);
        for (int x = 0; x < W; ++x) {
            if (!row[x]) continue;
            int r = dsu.find(row[x]);
            if (!remap[r]) remap[r] = ++next;
            row[x] = remap[r];
        }
    }
    num_labels = next;
    return labels;
}

struct Component {
    int label = 0;
    int area  = 0;
    int xmin = INT_MAX, ymin = INT_MAX;
    int xmax = INT_MIN, ymax = INT_MIN;
    double cx = 0, cy = 0;

    int    bbox_w()    const { return xmax - xmin + 1; }
    int    bbox_h()    const { return ymax - ymin + 1; }
    int    bbox_area() const { return bbox_w() * bbox_h(); }
    double aspect()    const { return double(bbox_w()) / std::max(bbox_h(), 1); }
    double fill()      const { return double(area)    / std::max(bbox_area(), 1); }
};

std::vector<Component> collectComponents(const cv::Mat& labels, int num_labels) {
    std::vector<Component> cs(num_labels + 1);
    for (int i = 0; i <= num_labels; ++i) cs[i].label = i;

    std::vector<long> sx(num_labels + 1, 0), sy(num_labels + 1, 0);
    for (int y = 0; y < labels.rows; ++y) {
        const int* row = labels.ptr<int>(y);
        for (int x = 0; x < labels.cols; ++x) {
            int L = row[x];
            if (!L) continue;
            auto& c = cs[L];
            ++c.area;
            c.xmin = std::min(c.xmin, x);
            c.xmax = std::max(c.xmax, x);
            c.ymin = std::min(c.ymin, y);
            c.ymax = std::max(c.ymax, y);
            sx[L] += x; sy[L] += y;
        }
    }
    for (int i = 1; i <= num_labels; ++i) {
        if (cs[i].area > 0) {
            cs[i].cx = double(sx[i]) / cs[i].area;
            cs[i].cy = double(sy[i]) / cs[i].area;
        }
    }
    return cs;
}

cv::Mat colorizeLabels(const cv::Mat& labels, int num_labels) {
    cv::Mat out = cv::Mat::zeros(labels.size(), CV_8UC3);
    std::vector<cv::Vec3b> palette(num_labels + 1, cv::Vec3b(0,0,0));
    for (int i = 1; i <= num_labels; ++i) {
        palette[i] = cv::Vec3b(uint8_t((i*37)%256),
                               uint8_t((i*91)%256),
                               uint8_t((i*151)%256));
    }
    for (int y = 0; y < labels.rows; ++y) {
        const int* row = labels.ptr<int>(y);
        cv::Vec3b* dst = out.ptr<cv::Vec3b>(y);
        for (int x = 0; x < labels.cols; ++x)
            if (row[x]) dst[x] = palette[row[x]];
    }
    return out;
}

int main() {
    cv::Mat image = cv::imread("../mcdonald_1.jpg");
    if (image.empty()) {
        std::cerr << "Nie można wczytać pliku graficznego!" << std::endl;
        return -1;
    }

    cv::Mat kernel_sr = (
        cv::Mat_<float>(3, 3) <<
        1, 2, 1,
        2, 4, 2,
        1, 2, 1
    );

    cv::Mat usredniajacy = applyKernel(image, kernel_sr, 1.0 / 9.0);
    cv::imshow("Usredniajacy", usredniajacy);

    cv::Mat hsv;
    cv::cvtColor(image, hsv, cv::COLOR_BGR2HSV);

    cv::Scalar lower_yellow(10, 80, 50);
    cv::Scalar upper_yellow(35, 255, 255);

    cv::Mat yellow_mask;
    cv::inRange(hsv, lower_yellow, upper_yellow, yellow_mask);

    std::vector<cv::Mat> hsv_channels;
    cv::split(hsv, hsv_channels);
    cv::Mat v_channel = hsv_channels[2];

    cv::Mat yellow_gray;
    cv::bitwise_and(v_channel, v_channel, yellow_gray, yellow_mask);

    cv::Mat mcdonald_logo_binary;
    double thresh_val = cv::threshold(yellow_gray, mcdonald_logo_binary,
                                       0, 255,
                                       cv::THRESH_BINARY | cv::THRESH_OTSU);

    std::cout << "Optymalny próg jasności Otsu wyniósł: " << thresh_val << std::endl;
    cv::imshow("mcdonald_logo_binary", mcdonald_logo_binary);

    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5,5));
    cv::morphologyEx(mcdonald_logo_binary, mcdonald_logo_binary, cv::MORPH_CLOSE, kernel);

    int num_labels = 0;
    cv::Mat labels = connectedComponents(mcdonald_logo_binary, num_labels);
    auto comps     = collectComponents(labels, num_labels);

    std::cout << "Znaleziono " << num_labels << " komponentow\n";

    const int img_area = image.rows * image.cols;
    const int min_area = std::max(20, int(0.00005 * img_area));
    const int max_area = int(0.5 * img_area);

    cv::Mat overlay = image.clone();
    int kept = 0;
    for (int i = 1; i <= num_labels; ++i) {
        const auto& c = comps[i];
        if (c.area < min_area || c.area > max_area) continue;
        if (c.aspect() < 0.3 || c.aspect() > 3.0)   continue;
        if (c.fill()   < 0.30 || c.fill() > 0.95)   continue;

        ++kept;
        cv::rectangle(overlay,
                      cv::Point(c.xmin, c.ymin),
                      cv::Point(c.xmax, c.ymax),
                      cv::Scalar(0, 255, 0), 2);
        cv::circle(overlay, cv::Point(int(c.cx), int(c.cy)),
                   3, cv::Scalar(0, 0, 255), -1);

        std::cout << "  L=" << c.label
                  << "  area=" << c.area
                  << "  bbox=" << c.bbox_w() << "x" << c.bbox_h()
                  << "  aspect=" << c.aspect()
                  << "  fill="   << c.fill() << "\n";
    }
    std::cout << "Po filtracji zostalo " << kept << " kandydatow na logo M\n";

    cv::Mat label_vis = colorizeLabels(labels, num_labels);
    cv::imshow("CCL (kolorowane segmenty)", label_vis);
    cv::imshow("Kandydaci (bbox+srodek masy)", overlay);

    cv::waitKey(0);
    return 0;
}
