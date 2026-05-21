package org.example.service;

import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Size;
import org.deeplearning4j.nn.conf.*;
import org.deeplearning4j.nn.conf.inputs.InputType;
import org.deeplearning4j.nn.conf.layers.*;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;

import java.io.File;
import java.util.*;

import static org.bytedeco.opencv.global.opencv_imgcodecs.*;
import static org.bytedeco.opencv.global.opencv_imgproc.*;

public class ModelTrainer {

    static final int HEIGHT      = 48;
    static final int WIDTH       = 48;
    static final int CHANNELS    = 1;
    static final int NUM_CLASSES = 5;
    private static final int  BATCH_SIZE = 32;
    private static final int  EPOCHS     = 30;
    private static final long SEED       = 123L;

    static final String[] EMOTION_FOLDERS = {
            "angry", "happy", "neutral", "sad", "surprise"
    };

    public static void main(String[] args) throws Exception {
        System.out.println("=== BẮT ĐẦU TRAIN MODEL ===");

        // ── 1. Đọc dataset ────────────────────────────────────
        System.out.println("Đang đọc dataset train...");
        List<INDArray> trainX = new ArrayList<>();
        List<INDArray> trainY = new ArrayList<>();
        readImages(new File("dataset/train"), trainX, trainY);
        System.out.println("✅ Train: " + trainX.size() + " ảnh");

        System.out.println("Đang đọc dataset test...");
        List<INDArray> testX = new ArrayList<>();
        List<INDArray> testY = new ArrayList<>();
        readImages(new File("dataset/test"), testX, testY);
        System.out.println("✅ Test:  " + testX.size() + " ảnh");

        if (trainX.isEmpty()) {
            System.out.println("❌ Không đọc được ảnh!");
            return;
        }

        // ── 2. Kiến trúc CNN ──────────────────────────────────
        MultiLayerConfiguration config = new NeuralNetConfiguration.Builder()
                .seed(SEED)
                .weightInit(WeightInit.XAVIER)
                .updater(new Adam(0.001))
                .l2(1e-4)
                .list()

                .layer(new ConvolutionLayer.Builder(3, 3)
                        .nIn(CHANNELS).nOut(32)
                        .activation(Activation.RELU).build())
                .layer(new BatchNormalization())
                .layer(new SubsamplingLayer.Builder(
                        SubsamplingLayer.PoolingType.MAX)
                        .kernelSize(2, 2).stride(2, 2).build())
                .layer(new DropoutLayer(0.75))

                .layer(new ConvolutionLayer.Builder(3, 3)
                        .nOut(64)
                        .activation(Activation.RELU).build())
                .layer(new BatchNormalization())
                .layer(new SubsamplingLayer.Builder(
                        SubsamplingLayer.PoolingType.MAX)
                        .kernelSize(2, 2).stride(2, 2).build())
                .layer(new DropoutLayer(0.75))

                .layer(new ConvolutionLayer.Builder(3, 3)
                        .nOut(128)
                        .activation(Activation.RELU).build())
                .layer(new BatchNormalization())
                .layer(new SubsamplingLayer.Builder(
                        SubsamplingLayer.PoolingType.MAX)
                        .kernelSize(2, 2).stride(2, 2).build())
                .layer(new DropoutLayer(0.75))

                .layer(new DenseLayer.Builder()
                        .nOut(256)
                        .activation(Activation.RELU).build())
                .layer(new DropoutLayer(0.5))
                .layer(new DenseLayer.Builder()
                        .nOut(128)
                        .activation(Activation.RELU).build())

                .layer(new OutputLayer.Builder(
                        LossFunctions.LossFunction.MCXENT)
                        .nOut(NUM_CLASSES)
                        .activation(Activation.SOFTMAX).build())

                .setInputType(InputType.convolutional(HEIGHT, WIDTH, CHANNELS))
                .build();

        // ── 3. Khởi tạo model ─────────────────────────────────
        MultiLayerNetwork model = new MultiLayerNetwork(config);
        model.init();
        model.setListeners(new ScoreIterationListener(100));
        System.out.println("Tổng tham số: " + model.numParams());

        // ── 4. Train ──────────────────────────────────────────
        Random rng = new Random(SEED);

        for (int epoch = 1; epoch <= EPOCHS; epoch++) {
            List<Integer> idx = new ArrayList<>();
            for (int i = 0; i < trainX.size(); i++) idx.add(i);
            Collections.shuffle(idx, rng);

            for (int b = 0; b < idx.size(); b += BATCH_SIZE) {
                int end = Math.min(b + BATCH_SIZE, idx.size());
                List<INDArray> bX = new ArrayList<>();
                List<INDArray> bY = new ArrayList<>();
                for (int i = b; i < end; i++) {
                    bX.add(trainX.get(idx.get(i)));
                    bY.add(trainY.get(idx.get(i)));
                }
                model.fit(new DataSet(Nd4j.vstack(bX), Nd4j.vstack(bY)));
            }

            if (epoch % 5 == 0 && !testX.isEmpty()) {
                int correct = 0;
                for (int i = 0; i < testX.size(); i++) {
                    INDArray out = model.output(testX.get(i));
                    if (argmax(out) == argmax(testY.get(i))) correct++;
                }
                double acc = (double) correct / testX.size() * 100;
                System.out.printf("Epoch %2d | Accuracy: %.2f%%%n", epoch, acc);
            }
        }

        // ── 5. Lưu model ──────────────────────────────────────
        File out = new File("model/emotion_model.zip");
        out.getParentFile().mkdirs();
        model.save(out, true);
        System.out.println("✅ Đã lưu: " + out.getAbsolutePath());
    }

    // ── Đọc ảnh từ thư mục ───────────────────────────────────
    private static void readImages(File rootDir,
                                   List<INDArray> inputList,
                                   List<INDArray> labelList) {
        if (!rootDir.exists()) {
            System.out.println("⚠️ Không tìm thấy: " + rootDir.getAbsolutePath());
            return;
        }

        for (int classIdx = 0; classIdx < EMOTION_FOLDERS.length; classIdx++) {
            File classDir = new File(rootDir, EMOTION_FOLDERS[classIdx]);
            if (!classDir.exists()) continue;

            File[] files = classDir.listFiles(f -> {
                String name = f.getName().toLowerCase();
                return name.endsWith(".jpg") || name.endsWith(".png")
                        || name.endsWith(".jpeg");
            });

            if (files == null || files.length == 0) continue;

            int count = 0;
            for (File imgFile : files) {
                try {
                    // 1. Đọc grayscale dạng byte
                    Mat raw = imread(imgFile.getAbsolutePath(), IMREAD_GRAYSCALE);
                    if (raw == null || raw.empty()) continue;

                    // 2. Resize 48x48
                    Mat resized = new Mat();
                    resize(raw, resized, new Size(WIDTH, HEIGHT));

                    // 3. Đọc byte[] trực tiếp — CÁCH MỚI, không dùng ByteBuffer
                    byte[] bytes = new byte[HEIGHT * WIDTH];
                    resized.data().get(bytes);

                    // 4. Normalize sang float [0, 1]
                    float[] floatData = new float[HEIGHT * WIDTH];
                    for (int i = 0; i < bytes.length; i++) {
                        floatData[i] = (bytes[i] & 0xFF) / 255.0f;
                    }

                    // 5. Tạo INDArray shape [1, 1, 48, 48]
                    INDArray input = Nd4j.create(floatData,
                            new int[]{1, 1, HEIGHT, WIDTH}, 'c');
                    inputList.add(input);

                    // 6. One-hot label
                    INDArray label = Nd4j.zeros(1, NUM_CLASSES);
                    label.putScalar(new int[]{0, classIdx}, 1.0);
                    labelList.add(label);

                    count++;

                } catch (Exception e) {
                    System.out.println("Lỗi: " + imgFile.getName()
                            + " → " + e.getMessage());
                }
            }
            System.out.println("  " + EMOTION_FOLDERS[classIdx]
                    + ": " + count + " ảnh");
        }
    }

    // ── Tìm index lớn nhất ────────────────────────────────────
    private static int argmax(INDArray arr) {
        int best = 0;
        double bestVal = arr.getDouble(0);
        for (int i = 1; i < arr.length(); i++) {
            if (arr.getDouble(i) > bestVal) {
                bestVal = arr.getDouble(i);
                best = i;
            }
        }
        return best;
    }
}