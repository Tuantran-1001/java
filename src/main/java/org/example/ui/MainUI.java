package org.example.ui;

import javax.swing.BorderFactory;
import javax.swing.ImageIcon;
import javax.swing.JButton;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JPanel;
import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.Image;
import java.awt.image.BufferedImage;

public class MainUI extends JFrame {
    private static final long serialVersionUID = 1L;
    private static final String CAMERA_PLACEHOLDER = "Camera Preview";

    private JLabel cameraLabel;
    private JLabel emotionLabel;
    private JLabel statusLabel;
    private JButton startButton;
    private JButton stopButton;

    public MainUI() {
        configureWindow();
        add(createHeaderPanel(), BorderLayout.NORTH);
        add(createCameraPanel(), BorderLayout.CENTER);
        add(createBottomPanel(), BorderLayout.SOUTH);
        setVisible(true);
    }

    public void onStartCamera(Runnable action) {
        startButton.addActionListener(event -> action.run());
    }

    public void onStopCamera(Runnable action) {
        stopButton.addActionListener(event -> action.run());
    }

    public void updateEmotion(String emotion) {
        emotionLabel.setText("Emotion: " + emotion);
        emotionLabel.setForeground(colorForEmotion(emotion));
    }

    public void updateStatus(String status) {
        statusLabel.setText("Status: " + status);
    }

    public void updateCameraImage(BufferedImage image) {
        if (image == null) {
            return;
        }

        int previewWidth = cameraLabel.getWidth();
        int previewHeight = cameraLabel.getHeight();
        if (previewWidth <= 0 || previewHeight <= 0) {
            return;
        }

        Image scaledImage = image.getScaledInstance(previewWidth, previewHeight, Image.SCALE_FAST);
        cameraLabel.setText("");
        cameraLabel.setIcon(new ImageIcon(scaledImage));
    }

    public void clearCameraPreview() {
        cameraLabel.setIcon(null);
        cameraLabel.setText(CAMERA_PLACEHOLDER);
    }

    private void configureWindow() {
        setTitle("Facial Emotion Recognition System");
        setSize(1100, 750);
        setLocationRelativeTo(null);
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setLayout(new BorderLayout());
        getContentPane().setBackground(new Color(18, 18, 18));
    }

    private JPanel createHeaderPanel() {
        JPanel headerPanel = new JPanel(new BorderLayout());
        headerPanel.setBackground(new Color(30, 30, 30));
        headerPanel.setBorder(BorderFactory.createEmptyBorder(15, 25, 15, 25));

        JLabel titleLabel = new JLabel("Facial Emotion Recognition System");
        titleLabel.setForeground(Color.WHITE);
        titleLabel.setFont(new Font("Arial", Font.BOLD, 28));

        statusLabel = new JLabel("Status: Ready");
        statusLabel.setForeground(new Color(180, 180, 180));
        statusLabel.setFont(new Font("Arial", Font.PLAIN, 16));

        headerPanel.add(titleLabel, BorderLayout.WEST);
        headerPanel.add(statusLabel, BorderLayout.EAST);
        return headerPanel;
    }

    private JPanel createCameraPanel() {
        JPanel cameraPanel = new JPanel(new BorderLayout());
        cameraPanel.setBackground(new Color(18, 18, 18));
        cameraPanel.setBorder(BorderFactory.createEmptyBorder(25, 25, 25, 25));

        cameraLabel = new JLabel(CAMERA_PLACEHOLDER);
        cameraLabel.setHorizontalAlignment(JLabel.CENTER);
        cameraLabel.setVerticalAlignment(JLabel.CENTER);
        cameraLabel.setForeground(new Color(160, 160, 160));
        cameraLabel.setFont(new Font("Arial", Font.BOLD, 26));
        cameraLabel.setOpaque(true);
        cameraLabel.setBackground(new Color(40, 40, 40));
        cameraLabel.setBorder(BorderFactory.createLineBorder(new Color(80, 80, 80), 3));

        cameraPanel.add(cameraLabel, BorderLayout.CENTER);
        return cameraPanel;
    }

    private JPanel createBottomPanel() {
        JPanel bottomPanel = new JPanel(new BorderLayout());
        bottomPanel.setBackground(new Color(30, 30, 30));
        bottomPanel.setBorder(BorderFactory.createEmptyBorder(15, 25, 15, 25));

        emotionLabel = new JLabel("Emotion: None");
        emotionLabel.setForeground(new Color(0, 255, 140));
        emotionLabel.setFont(new Font("Arial", Font.BOLD, 30));

        bottomPanel.add(emotionLabel, BorderLayout.WEST);
        bottomPanel.add(createButtonPanel(), BorderLayout.EAST);
        return bottomPanel;
    }

    private JPanel createButtonPanel() {
        JPanel buttonPanel = new JPanel(new FlowLayout(FlowLayout.RIGHT));
        buttonPanel.setBackground(new Color(30, 30, 30));

        startButton = createButton("Start Camera", new Color(0, 150, 90));
        stopButton = createButton("Stop Camera", new Color(180, 50, 50));

        buttonPanel.add(startButton);
        buttonPanel.add(stopButton);
        return buttonPanel;
    }

    private JButton createButton(String text, Color color) {
        JButton button = new JButton(text);
        button.setFocusPainted(false);
        button.setBackground(color);
        button.setForeground(Color.WHITE);
        button.setFont(new Font("Arial", Font.BOLD, 16));
        button.setPreferredSize(new Dimension(150, 40));
        button.setBorder(BorderFactory.createEmptyBorder(8, 15, 8, 15));
        return button;
    }

    private Color colorForEmotion(String emotion) {
        return switch (emotion.toLowerCase()) {
            case "happy" -> new Color(0, 255, 140);
            case "angry" -> new Color(255, 80, 80);
            case "sad" -> new Color(80, 160, 255);
            case "surprise" -> new Color(255, 220, 80);
            case "neutral" -> new Color(220, 220, 220);
            default -> new Color(0, 255, 140);
        };
    }
}
