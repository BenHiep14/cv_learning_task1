#include <iostream>
#include <vector>
#include <array>
#include <cmath>
#include <cassert>
#include <string>
#include <opencv2/opencv.hpp>

constexpr double PI = 3.14159265358979323846;
constexpr double EPS = 1e-6;

class Vec3 {
public:
    double x, y, z;

    Vec3(double x_ = 0, double y_ = 0, double z_ = 0)
        : x(x_), y(y_), z(z_) {}

    Vec3 operator+(const Vec3& b) const {
        return Vec3(x + b.x, y + b.y, z + b.z);
    }

    Vec3 operator-(const Vec3& b) const {
        return Vec3(x - b.x, y - b.y, z - b.z);
    }

    Vec3 operator*(double s) const {
        return Vec3(x * s, y * s, z * s);
    }

    double squaredNorm() const {
        return x * x + y * y + z * z;
    }

    void print(const std::string& name = "") const {
        if (!name.empty()) std::cout << name << " = ";
        std::cout << "[" << x << ", " << y << ", " << z << "]\n";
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

    double& operator()(int r, int c) {
        return data_[r * 3 + c];
    }

    double operator()(int r, int c) const {
        return data_[r * 3 + c];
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
            (*this)(0, 0) * v.x + (*this)(0, 1) * v.y + (*this)(0, 2) * v.z,
            (*this)(1, 0) * v.x + (*this)(1, 1) * v.y + (*this)(1, 2) * v.z,
            (*this)(2, 0) * v.x + (*this)(2, 1) * v.y + (*this)(2, 2) * v.z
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
            (*this)(0, 0) * ((*this)(1, 1) * (*this)(2, 2) - (*this)(1, 2) * (*this)(2, 1))
          - (*this)(0, 1) * ((*this)(1, 0) * (*this)(2, 2) - (*this)(1, 2) * (*this)(2, 0))
          + (*this)(0, 2) * ((*this)(1, 0) * (*this)(2, 1) - (*this)(1, 1) * (*this)(2, 0));
    }

    double identityError() const {
        Mat3 I = Mat3::identity();
        double error = 0.0;

        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                error += std::abs((*this)(r, c) - I(r, c));
            }
        }

        return error;
    }

    bool isRotationMatrix() const {
        Mat3 RtR = this->transpose() * (*this);
        double error = RtR.identityError();
        double det = determinant();

        return error < EPS && std::abs(det - 1.0) < EPS;
    }
};

class Rotation {
private:
    static double deg2rad(double deg) {
        return deg * PI / 180.0;
    }

public:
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
            s,  c, 0,
            0,  0, 1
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

    bool isValid() const {
        return R_.isRotationMatrix();
    }
};

class StereoCameraModel {
private:
    double fx_, fy_, cx_, cy_;
    double baseline_;

public:
    StereoCameraModel(double fx, double fy, double cx, double cy, double baseline)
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

    bool detect(const cv::Mat& frame, cv::Point2d& center, cv::Mat& mask) {
        cv::Mat hsv;
        cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);

        cv::inRange(hsv, lowerGreen_, upperGreen_, mask);

        cv::erode(mask, mask, cv::Mat(), cv::Point(-1, -1), 1);
        cv::dilate(mask, mask, cv::Mat(), cv::Point(-1, -1), 2);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        if (contours.empty()) return false;

        int largestIndex = 0;
        double largestArea = 0.0;

        for (int i = 0; i < static_cast<int>(contours.size()); i++) {
            double area = cv::contourArea(contours[i]);

            if (area > largestArea) {
                largestArea = area;
                largestIndex = i;
            }
        }

        if (largestArea < minArea_) return false;

        cv::Moments M = cv::moments(contours[largestIndex]);
        if (M.m00 == 0) return false;

        center = cv::Point2d(M.m10 / M.m00, M.m01 / M.m00);
        return true;
    }
};

class StereoScientificVerifier {
private:
    std::string leftPath_;
    std::string rightPath_;

    StereoCameraModel stereoCamera_;
    StereoProcessor stereoProcessor_;
    GreenObjectDetector detector_;

    Transform T_robot_camera_;

public:
    StereoScientificVerifier(const std::string& leftPath, const std::string& rightPath)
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
          ) {}

    void run() {
        std::cout << "=== Stereo Camera Scientific Verification ===\n\n";

        verifySO3();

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

        verifyStereoPipeline(leftImage, rightImage);

        std::cout << "\nStereo verification completed.\n";
    }

private:
    void verifySO3() {
        std::cout << "Verification 1: SO(3) Check\n";

        double det = T_robot_camera_.rotation().determinant();
        bool valid = T_robot_camera_.isValid();

        std::cout << "det(R) = " << det << "\n";
        std::cout << "isRotationMatrix = "
                  << (valid ? "true" : "false")
                  << "\n\n";

        assert(valid);
    }

    void verifyStereoPipeline(cv::Mat& leftImage, cv::Mat& rightImage) {
        cv::Mat mask;
        cv::Point2d center;

        bool found = detector_.detect(leftImage, center, mask);

        if (!found) {
            std::cout << "No green object detected in left image.\n";

            cv::imshow("Left Image", leftImage);
            cv::imshow("Right Image", rightImage);
            cv::imshow("Mask", mask);
            cv::waitKey(0);
            return;
        }

        cv::Mat disparity = stereoProcessor_.computeDisparity(leftImage, rightImage);

        int u = static_cast<int>(center.x);
        int v = static_cast<int>(center.y);

        double disparityValue = stereoProcessor_.getDisparityAt(disparity, u, v);
        double depth = stereoCamera_.disparityToDepth(disparityValue);

        if (depth <= 0.0) {
            std::cout << "Invalid disparity/depth at detected object.\n";
            std::cout << "u = " << u << ", v = " << v << "\n";
            std::cout << "disparity = " << disparityValue << "\n";
            return;
        }

        Vec3 p_camera = stereoCamera_.pixelToCameraFrame(u, v, depth);
        Vec3 p_robot = T_robot_camera_.apply(p_camera);

        std::cout << "Verification 2: Stereo Depth Estimation\n";
        std::cout << "Detected pixel center: (" << u << ", " << v << ")\n";
        std::cout << "Disparity = " << disparityValue << " px\n";
        std::cout << "Depth Z = " << depth << " meters\n\n";

        std::cout << "Verification 3: Camera Frame to Robot Frame\n";
        p_camera.print("Camera Point");
        p_robot.print("Robot Point");

        drawResult(leftImage, center, depth, p_robot);
        showDisparity(disparity);

        cv::imshow("Left Image - Detected Object", leftImage);
        cv::imshow("Right Image", rightImage);
        cv::imshow("Green Mask", mask);

        cv::waitKey(0);
    }

    void drawResult(
        cv::Mat& image,
        const cv::Point2d& center,
        double depth,
        const Vec3& p_robot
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
            "m Robot=[" +
            std::to_string(p_robot.x).substr(0, 5) + "," +
            std::to_string(p_robot.y).substr(0, 5) + "," +
            std::to_string(p_robot.z).substr(0, 5) + "]";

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

    StereoScientificVerifier verifier(leftPath, rightPath);
    verifier.run();

    return 0;
}