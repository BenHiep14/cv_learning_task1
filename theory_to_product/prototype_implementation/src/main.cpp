#include <iostream>
#include <array>
#include <cmath>
#include <cassert>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

constexpr double PI = 3.14159265358979323846;
constexpr double EPS = 1e-6;

class Vec3 {
private:
    double x_, y_, z_;

public:
    Vec3(double x = 0, double y = 0, double z = 0)
        : x_(x), y_(y), z_(z) {}

    double x() const { return x_; }
    double y() const { return y_; }
    double z() const { return z_; }

    Vec3 operator+(const Vec3& b) const {
        return Vec3(x_ + b.x_, y_ + b.y_, z_ + b.z_);
    }

    Vec3 operator-(const Vec3& b) const {
        return Vec3(x_ - b.x_, y_ - b.y_, z_ - b.z_);
    }

    Vec3 operator*(double s) const {
        return Vec3(x_ * s, y_ * s, z_ * s);
    }

    void print(const std::string& name) const {
        std::cout << name << " = ["
                  << x_ << ", " << y_ << ", " << z_ << "]\n";
    }
};

class Mat3 {
private:
    std::array<double, 9> data_{};

public:
    Mat3() {
        data_.fill(0.0);
    }

    Mat3(std::initializer_list<double> values) {
        data_.fill(0.0);

        int i = 0;
        for (double v : values) {
            if (i < 9) data_[i++] = v;
        }
    }

    double& operator()(int row, int col) {
        return data_[row * 3 + col];
    }

    double operator()(int row, int col) const {
        return data_[row * 3 + col];
    }

    static Mat3 identity() {
        return Mat3{
            1, 0, 0,
            0, 1, 0,
            0, 0, 1
        };
    }

    Mat3 operator*(const Mat3& b) const {
        Mat3 result;

        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                for (int k = 0; k < 3; k++) {
                    result(r, c) += (*this)(r, k) * b(k, c);
                }
            }
        }

        return result;
    }

    Vec3 operator*(const Vec3& v) const {
        return Vec3(
            (*this)(0,0) * v.x() + (*this)(0,1) * v.y() + (*this)(0,2) * v.z(),
            (*this)(1,0) * v.x() + (*this)(1,1) * v.y() + (*this)(1,2) * v.z(),
            (*this)(2,0) * v.x() + (*this)(2,1) * v.y() + (*this)(2,2) * v.z()
        );
    }

    Mat3 transpose() const {
        Mat3 result;

        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                result(r, c) = (*this)(c, r);
            }
        }

        return result;
    }

    double determinant() const {
        return
            (*this)(0,0) * ((*this)(1,1) * (*this)(2,2) - (*this)(1,2) * (*this)(2,1))
          - (*this)(0,1) * ((*this)(1,0) * (*this)(2,2) - (*this)(1,2) * (*this)(2,0))
          + (*this)(0,2) * ((*this)(1,0) * (*this)(2,1) - (*this)(1,1) * (*this)(2,0));
    }

    bool isRotationMatrix() const {
        Mat3 RtR = this->transpose() * (*this);
        Mat3 I = Mat3::identity();

        double error = 0.0;

        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                error += std::abs(RtR(r, c) - I(r, c));
            }
        }

        return error < EPS && std::abs(determinant() - 1.0) < EPS;
    }

    void print(const std::string& name) const {
        std::cout << name << ":\n";

        for (int r = 0; r < 3; r++) {
            std::cout << "[ ";
            for (int c = 0; c < 3; c++) {
                std::cout << (*this)(r, c) << " ";
            }
            std::cout << "]\n";
        }

        std::cout << "\n";
    }
};

class Rotation {
private:
    static double deg2rad(double deg) {
        return deg * PI / 180.0;
    }

public:
    static Mat3 Rx(double deg) {
        double t = deg2rad(deg);
        double c = std::cos(t);
        double s = std::sin(t);

        return Mat3{
            1, 0, 0,
            0, c, -s,
            0, s, c
        };
    }

    static Mat3 Ry(double deg) {
        double t = deg2rad(deg);
        double c = std::cos(t);
        double s = std::sin(t);

        return Mat3{
            c, 0, s,
            0, 1, 0,
            -s, 0, c
        };
    }

    static Mat3 Rz(double deg) {
        double t = deg2rad(deg);
        double c = std::cos(t);
        double s = std::sin(t);

        return Mat3{
            c, -s, 0,
            s, c, 0,
            0, 0, 1
        };
    }
};

class Transform {
private:
    Mat3 R_;
    Vec3 t_;

public:
    Transform(const Mat3& R, const Vec3& t)
        : R_(R), t_(t) {}

    Vec3 apply(const Vec3& p) const {
        return R_ * p + t_;
    }

    const Mat3& rotation() const {
        return R_;
    }

    const Vec3& translation() const {
        return t_;
    }

    void print(const std::string& name) const {
        std::cout << "=== " << name << " ===\n";
        R_.print("Rotation");
        t_.print("Translation");
        std::cout << "\n";
    }

    bool isValidRigidTransform() const {
        return R_.isRotationMatrix();
    }
};

class StereoCameraModel {
private:
    double fx_;
    double fy_;
    double cx_;
    double cy_;
    double baseline_;

public:
    StereoCameraModel(
        double fx,
        double fy,
        double cx,
        double cy,
        double baseline
    )
        : fx_(fx), fy_(fy), cx_(cx), cy_(cy), baseline_(baseline) {}

    double disparityToDepth(double disparity) const {
        if (disparity <= EPS) {
            return -1.0;
        }

        return fx_ * baseline_ / disparity;
    }

    Vec3 pixelToCameraFrame(double u, double v, double depth) const {
        double X = (u - cx_) * depth / fx_;
        double Y = (v - cy_) * depth / fy_;
        double Z = depth;

        return Vec3(X, Y, Z);
    }
};

class GreenObjectDetector {
private:
    cv::Scalar lowerGreen_;
    cv::Scalar upperGreen_;
    double minArea_;

public:
    GreenObjectDetector()
        : lowerGreen_(35, 80, 80),
          upperGreen_(85, 255, 255),
          minArea_(500.0) {}

    bool detect(const cv::Mat& image, cv::Point2d& center, cv::Mat& mask) {
        if (image.empty()) {
            return false;
        }

        cv::Mat hsv;
        cv::cvtColor(image, hsv, cv::COLOR_BGR2HSV);

        cv::inRange(hsv, lowerGreen_, upperGreen_, mask);

        cv::erode(mask, mask, cv::Mat(), cv::Point(-1, -1), 1);
        cv::dilate(mask, mask, cv::Mat(), cv::Point(-1, -1), 2);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(
            mask,
            contours,
            cv::RETR_EXTERNAL,
            cv::CHAIN_APPROX_SIMPLE
        );

        if (contours.empty()) {
            return false;
        }

        int largestIndex = 0;
        double largestArea = 0.0;

        for (int i = 0; i < static_cast<int>(contours.size()); i++) {
            double area = cv::contourArea(contours[i]);

            if (area > largestArea) {
                largestArea = area;
                largestIndex = i;
            }
        }

        if (largestArea < minArea_) {
            return false;
        }

        cv::Moments M = cv::moments(contours[largestIndex]);

        if (M.m00 == 0) {
            return false;
        }

        center = cv::Point2d(M.m10 / M.m00, M.m01 / M.m00);
        return true;
    }
};

class StereoProcessor {
private:
    cv::Ptr<cv::StereoBM> stereoBM_;

public:
    StereoProcessor() {
        int numDisparities = 16 * 6;
        int blockSize = 15;

        stereoBM_ = cv::StereoBM::create(numDisparities, blockSize);
    }

    cv::Mat computeDisparity(const cv::Mat& leftImage, const cv::Mat& rightImage) {
        cv::Mat leftGray;
        cv::Mat rightGray;

        cv::cvtColor(leftImage, leftGray, cv::COLOR_BGR2GRAY);
        cv::cvtColor(rightImage, rightGray, cv::COLOR_BGR2GRAY);

        cv::Mat rawDisparity;
        stereoBM_->compute(leftGray, rightGray, rawDisparity);

        cv::Mat disparityFloat;
        rawDisparity.convertTo(disparityFloat, CV_32F, 1.0 / 16.0);

        return disparityFloat;
    }

    double getDisparityAt(const cv::Mat& disparity, int u, int v) const {
        if (u < 0 || v < 0 || u >= disparity.cols || v >= disparity.rows) {
            return -1.0;
        }

        return disparity.at<float>(v, u);
    }
};

class PrototypeDemo {
private:
    std::string leftPath_;
    std::string rightPath_;

    StereoCameraModel stereoCamera_;
    GreenObjectDetector detector_;
    StereoProcessor stereoProcessor_;

    Transform T_robot_camera_;
    Transform T_world_robot_;

public:
    PrototypeDemo(const std::string& leftPath, const std::string& rightPath)
        : leftPath_(leftPath),
          rightPath_(rightPath),
          stereoCamera_(
              700.0, 700.0,
              320.0, 240.0,
              0.12
          ),
          T_robot_camera_(
              Rotation::Ry(-15),
              Vec3(0.1, 0.0, 0.3)
          ),
          T_world_robot_(
              Rotation::Rz(30),
              Vec3(2.0, 3.0, 0.0)
          ) {}

    void run() {
        std::cout << "=== 6.2 Prototype Implementation OOP - Stereo Camera ===\n\n";

        cv::Mat leftImage = cv::imread(leftPath_);
        cv::Mat rightImage = cv::imread(rightPath_);

        if (leftImage.empty()) {
            std::cerr << "Cannot load left image: " << leftPath_ << "\n";
            return;
        }

        if (rightImage.empty()) {
            std::cerr << "Cannot load right image: " << rightPath_ << "\n";
            return;
        }

        assert(T_robot_camera_.isValidRigidTransform());
        assert(T_world_robot_.isValidRigidTransform());

        printTransforms();

        processStereoImages(leftImage, rightImage);

        std::cout << "\nPrototype completed successfully.\n";
    }

private:
    void printTransforms() const {
        std::cout << "Check T_robot_camera:\n";
        std::cout << "det(R_robot_camera) = "
                  << T_robot_camera_.rotation().determinant()
                  << "\n";
        std::cout << "isRotationMatrix = "
                  << (T_robot_camera_.rotation().isRotationMatrix() ? "true" : "false")
                  << "\n\n";

        std::cout << "Check T_world_robot:\n";
        std::cout << "det(R_world_robot) = "
                  << T_world_robot_.rotation().determinant()
                  << "\n";
        std::cout << "isRotationMatrix = "
                  << (T_world_robot_.rotation().isRotationMatrix() ? "true" : "false")
                  << "\n\n";
    }

    void processStereoImages(cv::Mat& leftImage, cv::Mat& rightImage) {
        cv::Mat mask;
        cv::Point2d center;

        bool found = detector_.detect(leftImage, center, mask);

        if (!found) {
            std::cout << "No green object detected in left image.\n";
            cv::imshow("Left Image", leftImage);
            cv::imshow("Right Image", rightImage);
            cv::imshow("Green Mask", mask);
            cv::waitKey(0);
            return;
        }

        cv::Mat disparity = stereoProcessor_.computeDisparity(leftImage, rightImage);

        int u = static_cast<int>(center.x);
        int v = static_cast<int>(center.y);

        double disparityValue = stereoProcessor_.getDisparityAt(disparity, u, v);
        double depth = stereoCamera_.disparityToDepth(disparityValue);

        if (depth <= 0.0) {
            std::cout << "Invalid depth.\n";
            std::cout << "Pixel center = (" << u << ", " << v << ")\n";
            std::cout << "Disparity = " << disparityValue << "\n";
            return;
        }

        Vec3 p_camera = stereoCamera_.pixelToCameraFrame(u, v, depth);
        Vec3 p_robot = T_robot_camera_.apply(p_camera);
        Vec3 p_world = T_world_robot_.apply(p_robot);

        std::cout << "Detected Object Pixel:\n";
        std::cout << "u = " << u << ", v = " << v << "\n";
        std::cout << "disparity = " << disparityValue << " px\n";
        std::cout << "depth = " << depth << " m\n\n";

        p_camera.print("Point in Camera Frame");
        p_robot.print("Point in Robot Frame");
        p_world.print("Point in World Frame");

        drawResult(leftImage, center, depth, p_world);
        showDisparity(disparity);

        cv::imshow("Left Image - Detection", leftImage);
        cv::imshow("Right Image", rightImage);
        cv::imshow("Green Mask", mask);

        cv::waitKey(0);
    }

    void drawResult(
        cv::Mat& image,
        const cv::Point2d& center,
        double depth,
        const Vec3& p_world
    ) {
        cv::circle(
            image,
            cv::Point(static_cast<int>(center.x), static_cast<int>(center.y)),
            6,
            cv::Scalar(0, 0, 255),
            -1
        );

        std::string text =
            "Z=" + std::to_string(depth).substr(0, 5) +
            "m World=[" +
            std::to_string(p_world.x()).substr(0, 5) + "," +
            std::to_string(p_world.y()).substr(0, 5) + "," +
            std::to_string(p_world.z()).substr(0, 5) + "]";

        cv::putText(
            image,
            text,
            cv::Point(20, 40),
            cv::FONT_HERSHEY_SIMPLEX,
            0.7,
            cv::Scalar(0, 0, 255),
            2
        );
    }

    void showDisparity(const cv::Mat& disparity) {
        cv::Mat normalizedDisparity;

        cv::normalize(
            disparity,
            normalizedDisparity,
            0,
            255,
            cv::NORM_MINMAX,
            CV_8U
        );

        cv::imshow("Disparity Map", normalizedDisparity);
    }
};

int main(int argc, char** argv) {
    std::string leftPath = "stereo/left.png";
    std::string rightPath = "stereo/right.png";

    if (argc >= 3) {
        leftPath = argv[1];
        rightPath = argv[2];
    }

    PrototypeDemo demo(leftPath, rightPath);
    demo.run();

    return 0;
}