package org.example.ui;

import javax.swing.*;
import java.awt.*;

public class MainUI extends JFrame {

    public JLabel cameraLabel;
    public JLabel emotionLabel;
    public JLabel statusLabel;
    public JButton startButton;
    public JButton stopButton;

    public MainUI() {
        setTitle("Facial Emotion Recognition System");
        setSize(1100, 750);
        setLocationRelativeTo(null);
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setLayout(new BorderLayout());
        getContentPane().setBackground(new Color(18, 18, 18));

        // HEADER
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

        // CAMERA AREA
        JPanel cameraPanel = new JPanel(new BorderLayout());
        cameraPanel.setBackground(new Color(18, 18, 18));
        cameraPanel.setBorder(BorderFactory.createEmptyBorder(25, 25, 25, 25));

        cameraLabel = new JLabel("Camera Preview");
        cameraLabel.setHorizontalAlignment(JLabel.CENTER);
        cameraLabel.setVerticalAlignment(JLabel.CENTER);
        cameraLabel.setForeground(new Color(160, 160, 160));
        cameraLabel.setFont(new Font("Arial", Font.BOLD, 26));
        cameraLabel.setOpaque(true);
        cameraLabel.setBackground(new Color(40, 40, 40));
        cameraLabel.setBorder(BorderFactory.createLineBorder(new Color(80, 80, 80), 3));

        cameraPanel.add(cameraLabel, BorderLayout.CENTER);

        // BOTTOM PANEL
        JPanel bottomPanel = new JPanel(new BorderLayout());
        bottomPanel.setBackground(new Color(30, 30, 30));
        bottomPanel.setBorder(BorderFactory.createEmptyBorder(15, 25, 15, 25));

        emotionLabel = new JLabel("Emotion: None");
        emotionLabel.setForeground(new Color(0, 255, 140));
        emotionLabel.setFont(new Font("Arial", Font.BOLD, 30));

        JPanel buttonPanel = new JPanel(new FlowLayout(FlowLayout.RIGHT));
        buttonPanel.setBackground(new Color(30, 30, 30));

        startButton = new JButton("Start Camera");
        stopButton = new JButton("Stop Camera");

        styleButton(startButton, new Color(0, 150, 90));
        styleButton(stopButton, new Color(180, 50, 50));

        buttonPanel.add(startButton);
        buttonPanel.add(stopButton);

        bottomPanel.add(emotionLabel, BorderLayout.WEST);
        bottomPanel.add(buttonPanel, BorderLayout.EAST);

        add(headerPanel, BorderLayout.NORTH);
        add(cameraPanel, BorderLayout.CENTER);
        add(bottomPanel, BorderLayout.SOUTH);

        setVisible(true);
    }

    private void styleButton(JButton button, Color color) {
        button.setFocusPainted(false);
        button.setBackground(color);
        button.setForeground(Color.WHITE);
        button.setFont(new Font("Arial", Font.BOLD, 16));
        button.setPreferredSize(new Dimension(150, 40));
        button.setBorder(BorderFactory.createEmptyBorder(8, 15, 8, 15));
    }

    public void updateEmotion(String emotion) {
        emotionLabel.setText("Emotion: " + emotion);

        switch (emotion.toLowerCase()) {
            case "happy":
                emotionLabel.setForeground(new Color(0, 255, 140));
                break;
            case "angry":
                emotionLabel.setForeground(new Color(255, 80, 80));
                break;
            case "sad":
                emotionLabel.setForeground(new Color(80, 160, 255));
                break;
            case "surprise":
                emotionLabel.setForeground(new Color(255, 220, 80));
                break;
            case "neutral":
                emotionLabel.setForeground(new Color(220, 220, 220));
                break;
            default:
                emotionLabel.setForeground(new Color(0, 255, 140));
        }
    }

    public void updateStatus(String status) {
        statusLabel.setText("Status: " + status);
    }
}