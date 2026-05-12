package org.example.utils;

import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Size;
import static org.bytedeco.opencv.global.opencv_core.CV_32F;
import static org.bytedeco.opencv.global.opencv_imgproc.*;

public class ImageUtils {

  public static Mat preprocessForAI(Mat faceMat) {
    Mat gray = new Mat();
    Mat resized = new Mat();
    Mat normalized = new Mat();

    // 1. Chuyển sang ảnh xám
    cvtColor(faceMat, gray, COLOR_BGR2GRAY);

    // 2. Resize về 48x48
    resize(gray, resized, new Size(48, 48));

    // 3. Chuẩn hóa về [0, 1]
    resized.convertTo(normalized, CV_32F, 1.0 / 255.0, 0);

    return normalized;
  }
}