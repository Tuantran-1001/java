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
        String path = extractCascadeResource();
        this.classifier = new CascadeClassifier(path);
        if (this.classifier.empty()) {
            throw new IllegalStateException("Cannot load face cascade from: " + path);
        }
    }


    public RectVector detect(Mat frame) {
        RectVector faces = new RectVector();
        if (frame == null || frame.empty()) {
            return faces;
        }


        Mat gray = new Mat();
        if (frame.channels() == 1) {
            gray = frame;
        } else {
            cvtColor(frame, gray, COLOR_BGR2GRAY);
        }
        equalizeHist(gray, gray);


        classifier.detectMultiScale(
                gray,
                faces,
                1.1,
                3,
                CASCADE_SCALE_IMAGE,
                new Size(30, 30),
                new Size());
        return faces;
    }


    private String extractCascadeResource() {
        try (InputStream in = FaceDetectionService.class.getResourceAsStream(CASCADE_RESOURCE)) {
            if (in == null) {
                File sourceFile = new File("src/main/resources" + CASCADE_RESOURCE);
                if (sourceFile.exists()) {
                    return sourceFile.getAbsolutePath();
                }
                throw new IllegalStateException("Missing resource: " + CASCADE_RESOURCE);
            }

            File cascadeFile = File.createTempFile("haarcascade_frontalface_alt", ".xml");
            cascadeFile.deleteOnExit();
            Files.copy(in, cascadeFile.toPath(), StandardCopyOption.REPLACE_EXISTING);
            return cascadeFile.getAbsolutePath();
        } catch (IOException e) {
            throw new IllegalStateException("Cannot prepare face cascade resource", e);
        }
    }
}
