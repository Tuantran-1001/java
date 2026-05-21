package org.example.service;

import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Size;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.example.model.EmotionResult;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;

import static org.bytedeco.opencv.global.opencv_imgproc.*;

public class EmotionRecognitionService {

    // Thứ tự PHẢI khớp alphabet folder dataset
    private static final String[] LABELS = {
            "Angry", "Happy", "Neutral", "Sad", "Surprise"
    };

    private final MultiLayerNetwork model;

    public EmotionRecognitionService(String modelPath) throws Exception {
        File f = new File(modelPath);
        if (!f.exists()) {
            throw new RuntimeException(
                    "Không tìm thấy model: " + modelPath
                            + "\n→ Chạy ModelTrainer.main() trước!");
        }
        this.model = MultiLayerNetwork.load(f, false);
        System.out.println("✅ Đã load model: " + modelPath);
    }

    public EmotionResult predict(Mat faceMat) {
        try {
            // 1. Grayscale
            Mat gray = new Mat();
            if (faceMat.channels() == 3) {
                cvtColor(faceMat, gray, COLOR_BGR2GRAY);
            } else {
                gray = faceMat.clone();
            }

            // 2. Resize 48x48
            Mat resized = new Mat();
            resize(gray, resized, new Size(48, 48));

            // 3. Đọc byte[] trực tiếp — dùng .data() giống ModelTrainer
            byte[] bytes = new byte[48 * 48];
            resized.data().get(bytes);

            // 4. Normalize [0,1]
            float[] floatData = new float[48 * 48];
            for (int i = 0; i < bytes.length; i++) {
                floatData[i] = (bytes[i] & 0xFF) / 255.0f;
            }

            // 5. INDArray [1, 1, 48, 48]
            INDArray input = Nd4j.create(floatData,
                    new int[]{1, 1, 48, 48}, 'c');

            // 6. Dự đoán
            INDArray output = model.output(input);

            int bestIdx = 0;
            double bestVal = output.getDouble(0);
            for (int i = 1; i < LABELS.length; i++) {
                double val = output.getDouble(i);
                if (val > bestVal) {
                    bestVal = val;
                    bestIdx = i;
                }
            }

            return new EmotionResult(LABELS[bestIdx], bestVal);

        } catch (Exception e) {
            e.printStackTrace();
            return new EmotionResult("Unknown", 0.0);
        }
    }
}