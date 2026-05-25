package org.example.ui;

import javax.swing.BorderFactory;
import javax.swing.ImageIcon;
import javax.swing.JButton;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.SwingConstants;
import javax.swing.border.CompoundBorder;
import javax.swing.border.EmptyBorder;
import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.GridBagConstraints;
import java.awt.GridBagLayout;
import java.awt.GridLayout;
import java.awt.Image;
import java.awt.Insets;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;

public class MainUI extends JFrame {
    private static final long serialVersionUID = 1L;
    private static final String CAMERA_PLACEHOLDER = "Camera Preview";
    private static final String STATUS_PREFIX = "Status";
    private static final String EMOTION_PREFIX = "Emotion";

    private static final Color APP_BACKGROUND = new Color(15, 18, 24);
    private static final Color PANEL_BACKGROUND = new Color(25, 30, 39);
    private static final Color PANEL_BACKGROUND_LIGHT = new Color(33, 40, 51);
    private static final Color BORDER_COLOR = new Color(55, 65, 81);
    private static final Color TEXT_PRIMARY = new Color(245, 247, 250);
    private static final Color TEXT_SECONDARY = new Color(160, 171, 186);
    private static final Color ACCENT_GREEN = new Color(22, 163, 117);
    private static final Color ACCENT_RED = new Color(220, 70, 70);
    private JLabel cameraLabel;
    private JLabel emotionValueLabel;
    private JLabel headerStatusLabel;
    private JLabel statusValueLabel;
    private StatusDot statusDot;
    private JButton startButton;
    private JButton stopButton;

    public MainUI() {
        configureWindow();
        add(createRootPanel(), BorderLayout.CENTER);
        setCameraRunning(false);
        setVisible(true);
    }

    public void onStartCamera(Runnable action) {
        startButton.addActionListener(event -> action.run());
    }


    public void onStopCamera(Runnable action) {
        stopButton.addActionListener(event -> action.run());
    }


    public void updateEmotion(String emotion) {
        emotionValueLabel.setText(formatValue(emotion));
        emotionValueLabel.setForeground(colorForEmotion(emotion));
    }


    public void updateStatus(String status) {
        String displayStatus = formatValue(status);
        headerStatusLabel.setText(displayStatus);
        statusValueLabel.setText(displayStatus);
        statusDot.setActive("Camera Running".equalsIgnoreCase(status));
    }


    public void setCameraRunning(boolean running) {
        startButton.setEnabled(!running);
        stopButton.setEnabled(running);
        statusDot.setActive(running);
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

        Image scaledImage = image.getScaledInstance(
                previewWidth,
                previewHeight,
                Image.SCALE_FAST);

        cameraLabel.setText("");
        cameraLabel.setIcon(new ImageIcon(scaledImage));
    }


    public void clearCameraPreview() {
        cameraLabel.setIcon(null);
        cameraLabel.setText(CAMERA_PLACEHOLDER);
    }


    private void configureWindow() {
        setTitle("Facial Emotion Recognition System");
        setMinimumSize(new Dimension(980, 700));
        setSize(1180, 760);
        setLocationRelativeTo(null);
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setLayout(new BorderLayout());
        getContentPane().setBackground(APP_BACKGROUND);
    }


    private JPanel createRootPanel() {
        JPanel rootPanel = new JPanel(new BorderLayout(0, 18));
        rootPanel.setBackground(APP_BACKGROUND);
        rootPanel.setBorder(new EmptyBorder(22, 26, 24, 26));
        rootPanel.add(createHeaderPanel(), BorderLayout.NORTH);
        rootPanel.add(createCameraPanel(), BorderLayout.CENTER);
        rootPanel.add(createBottomPanel(), BorderLayout.SOUTH);
        return rootPanel;
    }


    private JPanel createHeaderPanel() {
        JPanel headerPanel = new JPanel(new BorderLayout(18, 0));
        headerPanel.setOpaque(false);

        JPanel titlePanel = new JPanel(new GridLayout(2, 1, 0, 4));
        titlePanel.setOpaque(false);

        JLabel titleLabel = new JLabel("Facial Emotion Recognition");
        titleLabel.setForeground(TEXT_PRIMARY);
        titleLabel.setFont(new Font("Arial", Font.BOLD, 30));

        JLabel subtitleLabel = new JLabel("Real-time face detection and emotion prediction");
        subtitleLabel.setForeground(TEXT_SECONDARY);
        subtitleLabel.setFont(new Font("Arial", Font.PLAIN, 15));

        titlePanel.add(titleLabel);
        titlePanel.add(subtitleLabel);

        JPanel statusPanel = createStatusSummaryPanel();

        headerPanel.add(titlePanel, BorderLayout.WEST);
        headerPanel.add(statusPanel, BorderLayout.EAST);
        return headerPanel;
    }


    private JPanel createStatusSummaryPanel() {
        RoundedPanel statusPanel = new RoundedPanel(PANEL_BACKGROUND_LIGHT, 14);
        statusPanel.setLayout(new FlowLayout(FlowLayout.LEFT, 10, 8));
        statusPanel.setBorder(new EmptyBorder(2, 8, 2, 10));

        statusDot = new StatusDot();
        headerStatusLabel = new JLabel("Ready");
        headerStatusLabel.setForeground(TEXT_PRIMARY);
        headerStatusLabel.setFont(new Font("Arial", Font.BOLD, 14));

        statusPanel.add(statusDot);
        statusPanel.add(headerStatusLabel);
        return statusPanel;
    }


    private JPanel createCameraPanel() {
        RoundedPanel cameraPanel = new RoundedPanel(PANEL_BACKGROUND, 18);
        cameraPanel.setLayout(new BorderLayout());
        cameraPanel.setBorder(new CompoundBorder(
                BorderFactory.createLineBorder(BORDER_COLOR, 1),
                new EmptyBorder(16, 16, 16, 16)));

        cameraLabel = new JLabel(CAMERA_PLACEHOLDER);
        cameraLabel.setHorizontalAlignment(SwingConstants.CENTER);
        cameraLabel.setVerticalAlignment(SwingConstants.CENTER);
        cameraLabel.setForeground(TEXT_SECONDARY);
        cameraLabel.setFont(new Font("Arial", Font.BOLD, 28));
        cameraLabel.setOpaque(true);
        cameraLabel.setBackground(new Color(9, 12, 18));
        cameraLabel.setBorder(BorderFactory.createLineBorder(new Color(44, 52, 64), 1));

        cameraPanel.add(cameraLabel, BorderLayout.CENTER);
        return cameraPanel;
    }


    private JPanel createBottomPanel() {
        JPanel bottomPanel = new JPanel(new BorderLayout(18, 0));
        bottomPanel.setOpaque(false);

        bottomPanel.add(createInfoCardsPanel(), BorderLayout.CENTER);
        bottomPanel.add(createButtonPanel(), BorderLayout.EAST);
        return bottomPanel;
    }


    private JPanel createInfoCardsPanel() {
        JPanel cardsPanel = new JPanel(new GridLayout(1, 2, 14, 0));
        cardsPanel.setOpaque(false);

        statusValueLabel = new JLabel("Ready");
        statusValueLabel.setForeground(TEXT_PRIMARY);
        statusValueLabel.setFont(new Font("Arial", Font.BOLD, 24));
        cardsPanel.add(createInfoCard(STATUS_PREFIX, statusValueLabel));

        emotionValueLabel = new JLabel("None");
        emotionValueLabel.setForeground(ACCENT_GREEN);
        emotionValueLabel.setFont(new Font("Arial", Font.BOLD, 24));
        cardsPanel.add(createInfoCard(EMOTION_PREFIX, emotionValueLabel));

        return cardsPanel;
    }


    private JPanel createInfoCard(String title, JLabel valueLabel) {
        RoundedPanel card = new RoundedPanel(PANEL_BACKGROUND_LIGHT, 14);
        card.setLayout(new GridBagLayout());
        card.setBorder(new EmptyBorder(14, 18, 14, 18));

        JLabel titleLabel = new JLabel(title);
        titleLabel.setForeground(TEXT_SECONDARY);
        titleLabel.setFont(new Font("Arial", Font.BOLD, 12));

        valueLabel.setFont(new Font("Arial", Font.BOLD, 24));

        GridBagConstraints constraints = new GridBagConstraints();
        constraints.gridx = 0;
        constraints.gridy = 0;
        constraints.anchor = GridBagConstraints.WEST;
        constraints.weightx = 1.0;
        constraints.insets = new Insets(0, 0, 4, 0);
        card.add(titleLabel, constraints);

        constraints.gridy = 1;
        constraints.insets = new Insets(0, 0, 0, 0);
        card.add(valueLabel, constraints);

        return card;
    }


    private JPanel createButtonPanel() {
        JPanel buttonPanel = new JPanel(new GridLayout(1, 2, 10, 0));
        buttonPanel.setOpaque(false);
        buttonPanel.setPreferredSize(new Dimension(340, 72));

        startButton = createButton("Start Camera", ACCENT_GREEN);
        stopButton = createButton("Stop Camera", ACCENT_RED);

        buttonPanel.add(startButton);
        buttonPanel.add(stopButton);
        return buttonPanel;
    }


    private JButton createButton(String text, Color color) {
        JButton button = new JButton(text);
        button.setFocusPainted(false);
        button.setBackground(color);
        button.setForeground(Color.WHITE);
        button.setFont(new Font("Arial", Font.BOLD, 15));
        button.setBorder(new EmptyBorder(10, 14, 10, 14));
        button.setCursor(java.awt.Cursor.getPredefinedCursor(java.awt.Cursor.HAND_CURSOR));
        return button;
    }


    private String formatValue(String value) {
        if (value == null || value.trim().isEmpty()) {
            return "None";
        }
        return value.trim();
    }


    private Color colorForEmotion(String emotion) {
        return switch (formatValue(emotion).toLowerCase()) {
            case "happy" -> new Color(34, 197, 94);
            case "angry" -> new Color(248, 113, 113);
            case "sad" -> new Color(96, 165, 250);
            case "surprise" -> new Color(250, 204, 21);
            case "neutral" -> new Color(226, 232, 240);
            default -> ACCENT_GREEN;
        };
    }


    private static class RoundedPanel extends JPanel {
        private static final long serialVersionUID = 1L;
        private final Color backgroundColor;
        private final int cornerRadius;


        private RoundedPanel(Color backgroundColor, int cornerRadius) {
            this.backgroundColor = backgroundColor;
            this.cornerRadius = cornerRadius;
            setOpaque(false);
        }

        @Override
        protected void paintComponent(Graphics graphics) {
            Graphics2D graphics2D = (Graphics2D) graphics.create();
            graphics2D.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            graphics2D.setColor(backgroundColor);
            graphics2D.fillRoundRect(0, 0, getWidth(), getHeight(), cornerRadius, cornerRadius);
            graphics2D.dispose();
            super.paintComponent(graphics);
        }
    }


    private static class StatusDot extends JPanel {
        private static final long serialVersionUID = 1L;
        private boolean active;


        private StatusDot() {
            setPreferredSize(new Dimension(12, 12));
            setOpaque(false);
        }


        private void setActive(boolean active) {
            this.active = active;
            repaint();
        }

        @Override
        protected void paintComponent(Graphics graphics) {
            Graphics2D graphics2D = (Graphics2D) graphics.create();
            graphics2D.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            graphics2D.setColor(active ? ACCENT_GREEN : TEXT_SECONDARY);
            graphics2D.fillOval(1, 1, 10, 10);
            graphics2D.dispose();
        }
    }
}
