package org.example;

import org.example.service.CameraService;

public class CameraUITest {
    public static void main(String[] args) {
        try {
            CameraService cameraService = new CameraService();
            cameraService.start();
        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}