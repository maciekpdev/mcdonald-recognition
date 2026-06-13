#include "selection.hpp"

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cstdint>

int DSU::make() {
    parent.push_back(int(parent.size()));
    rank_.push_back(0);
    return int(parent.size()) - 1;
}
int DSU::find(int x) {
    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
}
void DSU::unite(int a, int b) {
    a = find(a); b = find(b);
    if (a == b) return;
    if (rank_[a] < rank_[b]) std::swap(a, b);
    parent[b] = a;
    if (rank_[a] == rank_[b]) ++rank_[a];
}

int    Component::bbox_w()    const { return xmax - xmin + 1; }
int    Component::bbox_h()    const { return ymax - ymin + 1; }
int    Component::bbox_area() const { return bbox_w() * bbox_h(); }
double Component::aspect()    const { return double(bbox_w()) / std::max(bbox_h(), 1); }
double Component::fill()      const { return double(area)     / std::max(bbox_area(), 1); }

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
