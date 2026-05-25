package org.example.service;

import org.bytedeco.javacv.CanvasFrame;
import org.bytedeco.javacv.OpenCVFrameConverter;
import org.bytedeco.javacv.OpenCVFrameGrabber;
import org.bytedeco.opencv.global.opencv_imgproc;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Rect;
import org.bytedeco.opencv.opencv_core.RectVector;
import org.bytedeco.opencv.opencv_core.Scalar;


public class CameraService {


    public void start() throws Exception {

        OpenCVFrameGrabber grabber = new OpenCVFrameGrabber(0);
        grabber.start();


        OpenCVFrameConverter.ToMat converter = new OpenCVFrameConverter.ToMat();


        FaceDetectionService detector = new FaceDetectionService();


        CanvasFrame canvas = new CanvasFrame("Preview");

        while (canvas.isVisible()) {
            Mat frame = converter.convert(grabber.grab());
            if (frame == null) {
                continue;
            }

            RectVector faces = detector.detect(frame);

            for (long i = 0; i < faces.size(); i++) {
                Rect rect = faces.get(i);
                opencv_imgproc.rectangle(frame, rect, Scalar.GREEN);


            }

            canvas.showImage(converter.convert(frame));
        }
        grabber.stop();
    }
}
