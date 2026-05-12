package org.example.service;

import org.bytedeco.opencv.opencv_core.*;
import org.bytedeco.opencv.opencv_objdetect.CascadeClassifier;
import static org.bytedeco.opencv.global.opencv_objdetect.*;

public class FaceDetectionService {
    private CascadeClassifier classifier;

    public FaceDetectionService() {
        // Load file XML từ resources
        String path = "src/main/resources/weights/haarcascade_frontalface_alt.xml";
        this.classifier = new CascadeClassifier(path);
    }

    public RectVector detect(Mat frame) {
        RectVector faces = new RectVector();
        // DetectMultiScale: quét ảnh ở nhiều kích thước khác nhau để tìm mặt xa/gần
        classifier.detectMultiScale(frame, faces);
        return faces;
    }
}