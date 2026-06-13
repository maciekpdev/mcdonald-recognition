cv::Mat &threshold(cv::Mat &I, int X) {
  CV_Assert(I.type() == CV_8UC3);
  cv::Mat_<cv::Vec3b> _I = I;

  for (int i = 0; i < I.rows; i++) {
    for (int j = 0; j < I.cols; j++) {
      cv::Vec3b &pixel = _I(i, j);

      for (int c = 0; c < 3; c++) {
        int value = pixel[c];
        if (value > X)
          value = 255;
        else
          value = 0;

        pixel[c] = value;
      }
    }
  }
