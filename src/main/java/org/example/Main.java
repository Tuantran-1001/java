package org.example;

import org.example.controller.CameraController;
import org.example.service.EmotionRecognitionService;
import org.example.service.FaceDetectionService;
import org.example.ui.MainUI;

import javax.swing.SwingUtilities;
import java.util.logging.Level;
import java.util.logging.Logger;

public class Main {
    private static final Logger LOGGER = Logger.getLogger(Main.class.getName());
    private static final String MODEL_PATH = "model/emotion_model.zip";


    public static void main(String[] args) {
        SwingUtilities.invokeLater(Main::createApplication);
    }


    private static void createApplication() {
        MainUI ui = new MainUI();
        FaceDetectionService faceDetectionService = new FaceDetectionService();
        EmotionRecognitionService emotionRecognitionService = loadEmotionRecognitionService();

        CameraController cameraController = new CameraController(
                ui,
                faceDetectionService,
                emotionRecognitionService);

        ui.onStartCamera(cameraController::startCamera);
        ui.onStopCamera(cameraController::stopCamera);
    }

    
    private static EmotionRecognitionService loadEmotionRecognitionService() {
        try {
            return new EmotionRecognitionService(MODEL_PATH);
        } catch (Exception exception) {
            LOGGER.log(Level.INFO, "Model not found. Run ModelTrainer.main() before using emotion prediction.", exception);
            return null;
        }
    }
}
