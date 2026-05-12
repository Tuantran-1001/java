package org.example;

import org.bytedeco.javacv.CanvasFrame;
import org.bytedeco.javacv.Frame;
import org.bytedeco.javacv.OpenCVFrameConverter;
import org.bytedeco.javacv.OpenCVFrameGrabber;
import org.bytedeco.opencv.opencv_core.*;
import org.bytedeco.opencv.opencv_objdetect.CascadeClassifier;
import static org.bytedeco.opencv.global.opencv_imgproc.*;

/**
 * Project: Facial Emotion Recognition System
 * Role: Member 1 - Image Processing & Face Detection
 */
public class Main {
    public static void main(String[] args) {
        // 1. Khai báo bộ nhận diện khuôn mặt (Haar Cascade)
        // Đường dẫn tuyệt đối bạn cung cấp đã được giữ nguyên
        String xmlPath = "/Users/trananhtuan/IdeaProjects/javacuoiki/src/main/resources/haarcascade_frontalface_alt.xml";
        CascadeClassifier faceDetector = new CascadeClassifier(xmlPath);

        if (faceDetector.empty()) {
            System.err.println("Lỗi: Không tìm thấy tệp XML của OpenCV tại đường dẫn đã chỉ định!");
            return;
        }

        // 2. Thiết lập Camera với độ phân giải tối ưu để tránh lag
        OpenCVFrameGrabber grabber = new OpenCVFrameGrabber(0);
        grabber.setImageWidth(640);  // Giới hạn độ rộng khung hình
        grabber.setImageHeight(480); // Giới hạn độ cao khung hình

        OpenCVFrameConverter.ToMat converter = new OpenCVFrameConverter.ToMat();

        // 3. Tạo cửa sổ hiển thị (CanvasFrame)
        CanvasFrame canvas = new CanvasFrame("FER System - Realtime Detection");
        canvas.setDefaultCloseOperation(javax.swing.JFrame.EXIT_ON_CLOSE);

        try {
            grabber.start();
            System.out.println("Hệ thống đang khởi động Camera...");

            // Vòng lặp xử lý Real-time
            while (canvas.isVisible()) {
                Frame frame = grabber.grab();
                if (frame == null) continue;

                // Chuyển Frame từ Camera sang ma trận Mat để OpenCV xử lý
                Mat matFrame = converter.convert(frame);

                // 4. Thực hiện phát hiện khuôn mặt (Face Detection)
                RectVector faces = new RectVector();
                // detectMultiScale: Quét ảnh để tìm các vùng có đặc trưng khuôn mặt
                faceDetector.detectMultiScale(matFrame, faces, 1.1, 3, 0, new Size(30, 30), new Size(500, 500));

                // 5. Duyệt qua các khuôn mặt tìm được và vẽ khung nhận diện
                for (long i = 0; i < faces.size(); i++) {
                    Rect rect = faces.get(i);

                    // Vẽ hình chữ nhật màu xanh quanh mặt (Scalar.GREEN)
                    rectangle(matFrame, rect, Scalar.GREEN, 2, 8, 0);

                    // Ghi chú cho Thành viên 2: Tại đây bạn có thể cắt khuôn mặt (Crop)
                    // và gọi ImageUtils.preprocessForAI(faceOnly) để đưa vào model DL4J
                }

                // Hiển thị kết quả cuối cùng lên màn hình
                canvas.showImage(converter.convert(matFrame));
            }

            // Giải phóng tài nguyên khi đóng cửa sổ
            grabber.stop();
            grabber.release();
            canvas.dispose();
            System.out.println("Hệ thống đã dừng an toàn.");

        } catch (Exception e) {
            System.err.println("Đã xảy ra lỗi trong quá trình thực thi: " + e.getMessage());
            e.printStackTrace();
        }
    }
}