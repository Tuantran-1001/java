package org.example.service;

import org.bytedeco.javacv.CanvasFrame;
import org.bytedeco.javacv.OpenCVFrameConverter;
import org.bytedeco.javacv.OpenCVFrameGrabber;
import org.bytedeco.opencv.opencv_core.*;
import org.bytedeco.opencv.global.opencv_imgproc;

public class CameraService {
    public void start() throws Exception {
        // Mở camera số 0 (mặc định)
        OpenCVFrameGrabber grabber = new OpenCVFrameGrabber(0);
        grabber.start();

        // Converter giữa định dạng của JavaCV và OpenCV Mat
        OpenCVFrameConverter.ToMat converter = new OpenCVFrameConverter.ToMat();
        FaceDetectionService detector = new FaceDetectionService();

        // Cửa sổ hiển thị test
        CanvasFrame canvas = new CanvasFrame("Preview");

        while (canvas.isVisible()) {
            Mat frame = converter.convert(grabber.grab());
            if (frame == null) continue;

            // Phát hiện mặt
            RectVector faces = detector.detect(frame);

            for (long i = 0; i < faces.size(); i++) {
                Rect rect = faces.get(i);
                // Vẽ hình chữ nhật xanh quanh mặt
                opencv_imgproc.rectangle(frame, rect, Scalar.GREEN);

                // CẮT MẶT (Cung cấp cho Thành viên 2)
                Mat faceOnly = new Mat(frame, rect);
                // Mat readyForAI = ImageUtils.preprocess(faceOnly);
            }

            canvas.showImage(converter.convert(frame));
        }
        grabber.stop();
    }
}