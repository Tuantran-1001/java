package org.example.config;


import java.util.List;

public final class EmotionModelConfig {

    public static final int IMAGE_HEIGHT = 48;


    public static final int IMAGE_WIDTH = 48;


    public static final int CHANNELS = 1;


    public static final List<String> DATASET_FOLDERS = List.of("angry", "happy", "neutral", "sad", "surprise");


    public static final List<String> LABELS = List.of("Angry", "Happy", "Neutral", "Sad", "Surprise");


    public static final int NUM_CLASSES = LABELS.size();

    private EmotionModelConfig() {
    }
}
