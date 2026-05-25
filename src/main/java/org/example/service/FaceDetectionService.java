package org.example.service;

import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.RectVector;
import org.bytedeco.opencv.opencv_core.Size;
import org.bytedeco.opencv.opencv_objdetect.CascadeClassifier;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;

import static org.bytedeco.opencv.global.opencv_imgproc.COLOR_BGR2GRAY;
import static org.bytedeco.opencv.global.opencv_imgproc.cvtColor;
import static org.bytedeco.opencv.global.opencv_imgproc.equalizeHist;
import static org.bytedeco.opencv.global.opencv_objdetect.CASCADE_SCALE_IMAGE;

public class FaceDetectionService {
    private static final String CASCADE_RESOURCE = "/haarcascade_frontalface_alt.xml";

    private final CascadeClassifier classifier;

    public FaceDetectionService() {
        String cascadePath = extractCascadeResource();
        classifier = new CascadeClassifier(cascadePath);
        if (classifier.empty()) {
            throw new IllegalStateException("Cannot load face cascade from: " + cascadePath);
        }
    }

    public RectVector detect(Mat frame) {
        RectVector faces = new RectVector();
        if (frame == null || frame.empty()) {
            return faces;
        }

        Mat grayFrame = toGrayscale(frame);
        equalizeHist(grayFrame, grayFrame);

        classifier.detectMultiScale(
                grayFrame,
                faces,
                1.1,
                3,
                CASCADE_SCALE_IMAGE,
                new Size(30, 30),
                new Size());
        return faces;
    }

    private Mat toGrayscale(Mat frame) {
        if (frame.channels() == 1) {
            return frame;
        }

        Mat grayFrame = new Mat();
        cvtColor(frame, grayFrame, COLOR_BGR2GRAY);
        return grayFrame;
    }

    private String extractCascadeResource() {
        try (InputStream inputStream = FaceDetectionService.class.getResourceAsStream(CASCADE_RESOURCE)) {
            if (inputStream == null) {
                File sourceFile = new File("src/main/resources" + CASCADE_RESOURCE);
                if (sourceFile.exists()) {
                    return sourceFile.getAbsolutePath();
                }
                throw new IllegalStateException("Missing resource: " + CASCADE_RESOURCE);
            }

            File cascadeFile = File.createTempFile("haarcascade_frontalface_alt", ".xml");
            cascadeFile.deleteOnExit();
            Files.copy(inputStream, cascadeFile.toPath(), StandardCopyOption.REPLACE_EXISTING);
            return cascadeFile.getAbsolutePath();
        } catch (IOException exception) {
            throw new IllegalStateException("Cannot prepare face cascade resource", exception);
        }
    }
}
