package org.example;

import org.bytedeco.javacv.Java2DFrameConverter;
import org.bytedeco.javacv.OpenCVFrameConverter;
import org.bytedeco.javacv.OpenCVFrameGrabber;
import org.bytedeco.opencv.opencv_core.*;
import org.bytedeco.opencv.global.opencv_imgproc;
import org.example.model.EmotionResult;
import org.example.service.EmotionRecognitionService;
import org.example.service.FaceDetectionService;
import org.example.ui.MainUI;

import javax.swing.*;
import java.awt.image.BufferedImage;

public class Main {

    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> {
            MainUI ui = new MainUI();
            setupApp(ui);
        });
    }

    private static void setupApp(MainUI ui) {
        FaceDetectionService detector = new FaceDetectionService();

        // Load model AI — nếu chưa có thì vẫn chạy được (chỉ không có emotion)
        EmotionRecognitionService emotionService;
        try {
            emotionService = new EmotionRecognitionService("model/emotion_model.zip");
        } catch (Exception e) {
            System.out.println("⚠️ Chưa có model — chạy ModelTrainer.main() trước!");
            emotionService = null;
        }

        final EmotionRecognitionService finalEmotionService = emotionService;
        final OpenCVFrameGrabber[] grabberHolder = {null};
        final boolean[] running = {false};

        // ── Start Camera ──────────────────────────────────────
        ui.startButton.addActionListener(e -> {
            if (running[0]) return;
            running[0] = true;
            ui.updateStatus("Camera Running");

            new Thread(() -> {
                try {
                    OpenCVFrameGrabber grabber = new OpenCVFrameGrabber(0);
                    grabberHolder[0] = grabber;
                    grabber.start();

                    OpenCVFrameConverter.ToMat converter =
                            new OpenCVFrameConverter.ToMat();
                    Java2DFrameConverter j2d = new Java2DFrameConverter();

                    while (running[0]) {
                        Mat frame = converter.convert(grabber.grab());
                        if (frame == null || frame.empty()) continue;

                        // Phát hiện khuôn mặt
                        RectVector faces = detector.detect(frame);
                        String emotionText = "None";

                        for (long i = 0; i < faces.size(); i++) {
                            Rect rect = faces.get(i);

                            // Vẽ khung xanh quanh mặt
                            opencv_imgproc.rectangle(
                                    frame, rect,
                                    new Scalar(0, 255, 0, 0), 2, 8, 0);

                            // Dự đoán cảm xúc
                            if (finalEmotionService != null) {
                                Mat faceOnly = new Mat(frame, rect);
                                EmotionResult result =
                                        finalEmotionService.predict(faceOnly);

                                emotionText = result.getEmotion();

                                // Vẽ text cảm xúc lên frame
                                opencv_imgproc.putText(
                                        frame,
                                        result.getEmotion() + " "
                                                + String.format("%.0f%%",
                                                result.getConfidence() * 100),
                                        new Point(rect.x(), rect.y() - 10),
                                        opencv_imgproc.FONT_HERSHEY_SIMPLEX,
                                        0.9,
                                        new Scalar(0, 255, 0, 0),
                                        2, 8, false);
                            }
                        }

                        // Hiển thị frame lên JLabel
                        BufferedImage img = j2d.convert(converter.convert(frame));
                        final String emotion = emotionText;
                        final BufferedImage finalImg = img;

                        SwingUtilities.invokeLater(() -> {
                            ui.updateEmotion(emotion.toLowerCase());
                            if (finalImg != null) {
                                // Scale ảnh vừa với JLabel
                                int w = ui.cameraLabel.getWidth();
                                int h = ui.cameraLabel.getHeight();
                                if (w > 0 && h > 0) {
                                    java.awt.Image scaled = finalImg
                                            .getScaledInstance(w, h,
                                                    java.awt.Image.SCALE_FAST);
                                    ui.cameraLabel.setText("");
                                    ui.cameraLabel.setIcon(
                                            new ImageIcon(scaled));
                                }
                            }
                        });
                    }

                    grabber.stop();

                } catch (Exception ex) {
                    ex.printStackTrace();
                    SwingUtilities.invokeLater(() ->
                            ui.updateStatus("Lỗi camera!"));
                }
            }, "camera-thread").start();
        });

        // ── Stop Camera ───────────────────────────────────────
        ui.stopButton.addActionListener(e -> {
            running[0] = false;
            ui.updateStatus("Ready");
            ui.updateEmotion("none");
            ui.cameraLabel.setIcon(null);
            ui.cameraLabel.setText("Camera Preview");
        });
    }
}