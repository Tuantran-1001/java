package org.example.model;

public class EmotionResult {

    private String emotion;
    private double confidence;

    public EmotionResult(String emotion, double confidence) {
        this.emotion = emotion;
        this.confidence = confidence;
    }

    public String getEmotion() {
        return emotion;
    }

    public double getConfidence() {
        return confidence;
    }
}