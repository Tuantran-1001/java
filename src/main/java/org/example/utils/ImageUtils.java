package org.example.utils;

import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Size;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import static org.bytedeco.opencv.global.opencv_imgproc.COLOR_BGR2GRAY;
import static org.bytedeco.opencv.global.opencv_imgproc.cvtColor;
import static org.bytedeco.opencv.global.opencv_imgproc.resize;


public final class ImageUtils {
    private ImageUtils() {
    }


    public static INDArray toModelInput(Mat image, int width, int height) {
        Mat grayImage = toGrayscale(image);
        Mat resizedImage = resizeImage(grayImage, width, height);
        float[] normalizedPixels = toNormalizedFloatArray(resizedImage, width, height);
        return Nd4j.create(normalizedPixels, new int[]{1, 1, height, width}, 'c');
    }


    private static Mat toGrayscale(Mat image) {
        if (image.channels() == 1) {
            return image.clone();
        }

        Mat grayImage = new Mat();
        cvtColor(image, grayImage, COLOR_BGR2GRAY);
        return grayImage;
    }


    private static Mat resizeImage(Mat image, int width, int height) {
        Mat resizedImage = new Mat();
        resize(image, resizedImage, new Size(width, height));
        return resizedImage;
    }


    private static float[] toNormalizedFloatArray(Mat image, int width, int height) {
        byte[] bytes = new byte[width * height];
        image.data().get(bytes);

        float[] normalizedPixels = new float[bytes.length];
        for (int i = 0; i < bytes.length; i++) {
            normalizedPixels[i] = (bytes[i] & 0xFF) / 255.0f;
        }
        return normalizedPixels;
    }
}
