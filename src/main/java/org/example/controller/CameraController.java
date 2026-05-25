package org.example.controller;

import org.bytedeco.javacv.Java2DFrameConverter;
import org.bytedeco.javacv.OpenCVFrameConverter;
import org.bytedeco.javacv.OpenCVFrameGrabber;
import org.bytedeco.opencv.global.opencv_imgproc;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Point;
import org.bytedeco.opencv.opencv_core.Rect;
import org.bytedeco.opencv.opencv_core.RectVector;
import org.bytedeco.opencv.opencv_core.Scalar;
import org.example.model.EmotionResult;
import org.example.service.EmotionRecognitionService;
import org.example.service.FaceDetectionService;
import org.example.ui.MainUI;

import javax.swing.SwingUtilities;
import java.awt.image.BufferedImage;
import java.util.logging.Level;
import java.util.logging.Logger;

public class CameraController {
    private static final Logger LOGGER = Logger.getLogger(CameraController.class.getName());
    private static final int DEFAULT_CAMERA_INDEX = 0;
    private static final Scalar DRAW_COLOR = new Scalar(0, 255, 0, 0);
    private static final String NONE_EMOTION = "none";

    private final MainUI ui;
    private final FaceDetectionService faceDetectionService;
    private final EmotionRecognitionService emotionRecognitionService;
    private final OpenCVFrameConverter.ToMat frameConverter;
    private final Java2DFrameConverter imageConverter;

    private volatile boolean running;
    private OpenCVFrameGrabber grabber;

    public CameraController(MainUI ui,
                            FaceDetectionService faceDetectionService,
                            EmotionRecognitionService emotionRecognitionService) {
        this.ui = ui;
        this.faceDetectionService = faceDetectionService;
        this.emotionRecognitionService = emotionRecognitionService;
        frameConverter = new OpenCVFrameConverter.ToMat();
        imageConverter = new Java2DFrameConverter();
    }

    public void startCamera() {
        if (running) {
            return;
        }

        running = true;
        ui.updateStatus("Camera Running");
        new Thread(this::runCameraLoop, "camera-thread").start();
    }

    public void stopCamera() {
        running = false;
        stopGrabber();
        ui.updateStatus("Ready");
        ui.updateEmotion(NONE_EMOTION);
        ui.clearCameraPreview();
    }

    private void runCameraLoop() {
        try {
            grabber = new OpenCVFrameGrabber(DEFAULT_CAMERA_INDEX);
            grabber.start();

            while (running) {
                processNextFrame();
            }
        } catch (Exception exception) {
            LOGGER.log(Level.SEVERE, "Camera loop failed", exception);
            SwingUtilities.invokeLater(() -> ui.updateStatus("Camera error"));
        } finally {
            stopGrabber();
        }
    }

    private void processNextFrame() throws Exception {
        Mat frame = frameConverter.convert(grabber.grab());
        if (frame == null || frame.empty()) {
            return;
        }

        String emotion = annotateFrame(frame);
        BufferedImage image = imageConverter.convert(frameConverter.convert(frame));

        SwingUtilities.invokeLater(() -> {
            ui.updateEmotion(emotion.toLowerCase());
            ui.updateCameraImage(image);
        });
    }

    private String annotateFrame(Mat frame) {
        RectVector faces = faceDetectionService.detect(frame);
        String emotion = NONE_EMOTION;

        for (long i = 0; i < faces.size(); i++) {
            Rect faceBounds = faces.get(i);
            drawFaceBox(frame, faceBounds);

            if (emotionRecognitionService != null) {
                EmotionResult result = predictEmotion(frame, faceBounds);
                emotion = result.getEmotion();
                drawEmotionText(frame, faceBounds, result);
            }
        }

        return emotion;
    }

    private void drawFaceBox(Mat frame, Rect faceBounds) {
        opencv_imgproc.rectangle(frame, faceBounds, DRAW_COLOR, 2, 8, 0);
    }

    private EmotionResult predictEmotion(Mat frame, Rect faceBounds) {
        Mat croppedFace = new Mat(frame, faceBounds);
        return emotionRecognitionService.predict(croppedFace);
    }

    private void drawEmotionText(Mat frame, Rect faceBounds, EmotionResult result) {
        opencv_imgproc.putText(
                frame,
                result.getEmotion() + " " + String.format("%.0f%%", result.getConfidence() * 100),
                new Point(faceBounds.x(), faceBounds.y() - 10),
                opencv_imgproc.FONT_HERSHEY_SIMPLEX,
                0.9,
                DRAW_COLOR,
                2,
                8,
                false);
    }

    private void stopGrabber() {
        if (grabber == null) {
            return;
        }

        try {
            grabber.stop();
            grabber.release();
        } catch (Exception exception) {
            LOGGER.log(Level.WARNING, "Could not stop camera grabber cleanly", exception);
        } finally {
            grabber = null;
        }
    }
}
