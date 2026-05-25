package org.example.service;

import org.bytedeco.opencv.opencv_core.Mat;
import org.example.config.EmotionModelConfig;
import org.example.utils.ImageUtils;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.inputs.InputType;
import org.deeplearning4j.nn.conf.layers.BatchNormalization;
import org.deeplearning4j.nn.conf.layers.ConvolutionLayer;
import org.deeplearning4j.nn.conf.layers.DenseLayer;
import org.deeplearning4j.nn.conf.layers.DropoutLayer;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.deeplearning4j.nn.conf.layers.SubsamplingLayer;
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
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import static org.bytedeco.opencv.global.opencv_imgcodecs.IMREAD_GRAYSCALE;
import static org.bytedeco.opencv.global.opencv_imgcodecs.imread;


public class ModelTrainer {
    private static final int BATCH_SIZE = 32;
    private static final int EPOCHS = 30;
    private static final long SEED = 123L;
    private static final String TRAIN_DATASET_PATH = "dataset/train";
    private static final String TEST_DATASET_PATH = "dataset/test";
    private static final String OUTPUT_MODEL_PATH = "model/emotion_model.zip";


    public static void main(String[] args) throws Exception {
        new ModelTrainer().train();
    }


    public void train() throws Exception {
        System.out.println("=== START TRAINING MODEL ===");

        TrainingData trainingData = loadTrainingData();
        if (trainingData.trainInputs.isEmpty()) {
            System.out.println("No training images were loaded.");
            return;
        }

        MultiLayerNetwork model = createModel();
        trainModel(model, trainingData);
        saveModel(model, new File(OUTPUT_MODEL_PATH));
    }


    private TrainingData loadTrainingData() {
        TrainingData trainingData = new TrainingData();

        readImages(new File(TRAIN_DATASET_PATH), trainingData.trainInputs, trainingData.trainLabels);
        System.out.println("Train images: " + trainingData.trainInputs.size());

        readImages(new File(TEST_DATASET_PATH), trainingData.testInputs, trainingData.testLabels);
        System.out.println("Test images: " + trainingData.testInputs.size());

        return trainingData;
    }


    private MultiLayerNetwork createModel() {
        MultiLayerNetwork model = new MultiLayerNetwork(createModelConfiguration());
        model.init();
        model.setListeners(new ScoreIterationListener(100));
        System.out.println("Total parameters: " + model.numParams());
        return model;
    }


    private MultiLayerConfiguration createModelConfiguration() {
        return new NeuralNetConfiguration.Builder()
                .seed(SEED)
                .weightInit(WeightInit.XAVIER)
                .updater(new Adam(0.001))
                .l2(1e-4)
                .list()
                .layer(createInputConvolutionLayer(32))
                .layer(new BatchNormalization())
                .layer(createMaxPoolingLayer())
                .layer(new DropoutLayer(0.75))
                .layer(createConvolutionLayer(64))
                .layer(new BatchNormalization())
                .layer(createMaxPoolingLayer())
                .layer(new DropoutLayer(0.75))
                .layer(createConvolutionLayer(128))
                .layer(new BatchNormalization())
                .layer(createMaxPoolingLayer())
                .layer(new DropoutLayer(0.75))
                .layer(new DenseLayer.Builder()
                        .nOut(256)
                        .activation(Activation.RELU)
                        .build())
                .layer(new DropoutLayer(0.5))
                .layer(new DenseLayer.Builder()
                        .nOut(128)
                        .activation(Activation.RELU)
                        .build())
                .layer(new OutputLayer.Builder(LossFunctions.LossFunction.MCXENT)
                        .nOut(EmotionModelConfig.NUM_CLASSES)
                        .activation(Activation.SOFTMAX)
                        .build())
                .setInputType(InputType.convolutional(
                        EmotionModelConfig.IMAGE_HEIGHT,
                        EmotionModelConfig.IMAGE_WIDTH,
                        EmotionModelConfig.CHANNELS))
                .build();
    }


    private ConvolutionLayer createInputConvolutionLayer(int outputChannels) {
        return new ConvolutionLayer.Builder(3, 3)
                .nIn(EmotionModelConfig.CHANNELS)
                .nOut(outputChannels)
                .activation(Activation.RELU)
                .build();
    }


    private ConvolutionLayer createConvolutionLayer(int outputChannels) {
        return new ConvolutionLayer.Builder(3, 3)
                .nOut(outputChannels)
                .activation(Activation.RELU)
                .build();
    }


    private SubsamplingLayer createMaxPoolingLayer() {
        return new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
                .kernelSize(2, 2)
                .stride(2, 2)
                .build();
    }


    private void trainModel(MultiLayerNetwork model, TrainingData trainingData) {
        Random random = new Random(SEED);

        for (int epoch = 1; epoch <= EPOCHS; epoch++) {
            trainEpoch(model, trainingData, random);
            evaluateEveryFiveEpochs(model, trainingData, epoch);
        }
    }


    private void trainEpoch(MultiLayerNetwork model, TrainingData trainingData, Random random) {
        List<Integer> shuffledIndexes = createShuffledIndexes(trainingData.trainInputs.size(), random);

        for (int batchStart = 0; batchStart < shuffledIndexes.size(); batchStart += BATCH_SIZE) {
            DataSet batch = createBatch(trainingData, shuffledIndexes, batchStart);
            model.fit(batch);
        }
    }


    private List<Integer> createShuffledIndexes(int size, Random random) {
        List<Integer> indexes = new ArrayList<>();
        for (int index = 0; index < size; index++) {
            indexes.add(index);
        }
        Collections.shuffle(indexes, random);
        return indexes;
    }


    private DataSet createBatch(TrainingData trainingData,
                                List<Integer> shuffledIndexes,
                                int batchStart) {
        int batchEnd = Math.min(batchStart + BATCH_SIZE, shuffledIndexes.size());
        List<INDArray> batchInputs = new ArrayList<>();
        List<INDArray> batchLabels = new ArrayList<>();

        for (int index = batchStart; index < batchEnd; index++) {
            int sampleIndex = shuffledIndexes.get(index);
            batchInputs.add(trainingData.trainInputs.get(sampleIndex));
            batchLabels.add(trainingData.trainLabels.get(sampleIndex));
        }

        return new DataSet(Nd4j.vstack(batchInputs), Nd4j.vstack(batchLabels));
    }


    private void evaluateEveryFiveEpochs(MultiLayerNetwork model, TrainingData trainingData, int epoch) {
        if (epoch % 5 != 0 || trainingData.testInputs.isEmpty()) {
            return;
        }

        double accuracy = calculateAccuracy(model, trainingData);
        System.out.printf("Epoch %2d | Accuracy: %.2f%%%n", epoch, accuracy);
    }


    private double calculateAccuracy(MultiLayerNetwork model, TrainingData trainingData) {
        int correctPredictions = 0;

        for (int index = 0; index < trainingData.testInputs.size(); index++) {
            INDArray output = model.output(trainingData.testInputs.get(index));
            if (argmax(output) == argmax(trainingData.testLabels.get(index))) {
                correctPredictions++;
            }
        }

        return (double) correctPredictions / trainingData.testInputs.size() * 100;
    }


    private void saveModel(MultiLayerNetwork model, File outputFile) throws Exception {
        outputFile.getParentFile().mkdirs();
        model.save(outputFile, true);
        System.out.println("Saved model: " + outputFile.getAbsolutePath());
    }


    private void readImages(File rootDir,
                            List<INDArray> inputList,
                            List<INDArray> labelList) {
        if (!rootDir.exists()) {
            System.out.println("Directory not found: " + rootDir.getAbsolutePath());
            return;
        }

        for (int classIndex = 0; classIndex < EmotionModelConfig.DATASET_FOLDERS.length; classIndex++) {
            readClassImages(rootDir, classIndex, inputList, labelList);
        }
    }


    private void readClassImages(File rootDir,
                                 int classIndex,
                                 List<INDArray> inputList,
                                 List<INDArray> labelList) {
        String folderName = EmotionModelConfig.DATASET_FOLDERS[classIndex];
        File classDir = new File(rootDir, folderName);
        if (!classDir.exists()) {
            return;
        }

        File[] imageFiles = classDir.listFiles(this::isSupportedImageFile);
        if (imageFiles == null || imageFiles.length == 0) {
            return;
        }

        int loadedCount = 0;
        for (File imageFile : imageFiles) {
            if (addTrainingSample(imageFile, classIndex, inputList, labelList)) {
                loadedCount++;
            }
        }

        System.out.println("  " + folderName + ": " + loadedCount + " images");
    }


    private boolean isSupportedImageFile(File file) {
        String name = file.getName().toLowerCase();
        return name.endsWith(".jpg") || name.endsWith(".png") || name.endsWith(".jpeg");
    }


    private boolean addTrainingSample(File imageFile,
                                      int classIndex,
                                      List<INDArray> inputList,
                                      List<INDArray> labelList) {
        try {
            Mat image = imread(imageFile.getAbsolutePath(), IMREAD_GRAYSCALE);
            if (image == null || image.empty()) {
                return false;
            }

            INDArray input = ImageUtils.toModelInput(
                    image,
                    EmotionModelConfig.IMAGE_WIDTH,
                    EmotionModelConfig.IMAGE_HEIGHT);
            INDArray label = createOneHotLabel(classIndex);

            inputList.add(input);
            labelList.add(label);
            return true;
        } catch (Exception exception) {
            System.out.println("Image error: " + imageFile.getName()
                    + " -> " + exception.getMessage());
            return false;
        }
    }


    private INDArray createOneHotLabel(int classIndex) {
        INDArray label = Nd4j.zeros(1, EmotionModelConfig.NUM_CLASSES);
        label.putScalar(new int[]{0, classIndex}, 1.0);
        return label;
    }


    private int argmax(INDArray values) {
        int bestIndex = 0;
        double bestValue = values.getDouble(0);

        for (int index = 1; index < values.length(); index++) {
            if (values.getDouble(index) > bestValue) {
                bestValue = values.getDouble(index);
                bestIndex = index;
            }
        }

        return bestIndex;
    }


    private static class TrainingData {
        private final List<INDArray> trainInputs = new ArrayList<>();
        private final List<INDArray> trainLabels = new ArrayList<>();
        private final List<INDArray> testInputs = new ArrayList<>();
        private final List<INDArray> testLabels = new ArrayList<>();
    }
}
