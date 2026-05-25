package org.example.service;

import org.bytedeco.opencv.opencv_core.Mat;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.example.config.EmotionModelConfig;
import org.example.model.EmotionResult;
import org.example.utils.ImageUtils;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.io.File;
import java.util.logging.Level;
import java.util.logging.Logger;


public class EmotionRecognitionService {
    private static final Logger LOGGER = Logger.getLogger(EmotionRecognitionService.class.getName());

    private final MultiLayerNetwork model;


    public EmotionRecognitionService(String modelPath) throws Exception {
        File modelFile = new File(modelPath);
        if (!modelFile.exists()) {
            throw new RuntimeException(
                    "Cannot find model: " + modelPath
                            + "\nRun ModelTrainer.main() first.");
        }

        this.model = MultiLayerNetwork.load(modelFile, false);
        LOGGER.info(() -> "Loaded model: " + modelPath);
    }


    public EmotionResult predict(Mat faceImage) {
        try {
            INDArray input = ImageUtils.toModelInput(
                    faceImage,
                    EmotionModelConfig.IMAGE_WIDTH,
                    EmotionModelConfig.IMAGE_HEIGHT);

            INDArray output = model.output(input);
            int bestLabelIndex = findBestLabelIndex(output);
            double confidence = output.getDouble(bestLabelIndex);

            return new EmotionResult(
                    EmotionModelConfig.LABELS.get(bestLabelIndex),
                    confidence);
        } catch (Exception exception) {
            LOGGER.log(Level.WARNING, "Emotion prediction failed", exception);
            return new EmotionResult("Unknown", 0.0);
        }
    }


    private int findBestLabelIndex(INDArray output) {
        int bestLabelIndex = 0;
        double bestConfidence = output.getDouble(0);

        for (int labelIndex = 1; labelIndex < EmotionModelConfig.LABELS.size(); labelIndex++) {
            double confidence = output.getDouble(labelIndex);
            if (confidence > bestConfidence) {
                bestConfidence = confidence;
                bestLabelIndex = labelIndex;
            }
        }

        return bestLabelIndex;
    }
}
