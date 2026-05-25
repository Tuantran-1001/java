package org.example.config;


public final class EmotionModelConfig {

    public static final int IMAGE_HEIGHT = 48;


    public static final int IMAGE_WIDTH = 48;


    public static final int CHANNELS = 1;


    public static final String[] DATASET_FOLDERS = {"angry", "happy", "neutral", "sad", "surprise"};


    public static final String[] LABELS = {"Angry", "Happy", "Neutral", "Sad", "Surprise"};


    public static final int NUM_CLASSES = LABELS.length;

    private EmotionModelConfig() {
    }
}
