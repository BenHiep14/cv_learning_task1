#include <iostream>
#include <cmath>
#include <vector>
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

    void print(const std::string& name) const {
        std::cout << name << " = ["
                  << x << ", " << y << ", " << z << "]\n";
    }
};

class Mat3 {
private:
    double m_[3][3]{};

public:
    Mat3() = default;

    Mat3(std::initializer_list<std::initializer_list<double>> values) {
        int r = 0;
        for (auto row : values) {
            int c = 0;
            for (double v : row) {
                if (r < 3 && c < 3) {
                    m_[r][c] = v;
                }
                c++;
            }
            r++;
        }
    }

    Vec3 operator*(const Vec3& v) const {
        return Vec3(
            m_[0][0] * v.x + m_[0][1] * v.y + m_[0][2] * v.z,
            m_[1][0] * v.x + m_[1][1] * v.y + m_[1][2] * v.z,
            m_[2][0] * v.x + m_[2][1] * v.y + m_[2][2] * v.z
        );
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
            { c, 0, s },
            { 0, 1, 0 },
            {-s, 0, c }
        };
    }

    static Mat3 Rz(double deg) {
        double t = deg2rad(deg);
        double c = std::cos(t);
        double s = std::sin(t);

        return Mat3{
            { c, -s, 0 },
            { s,  c, 0 },
            { 0,  0, 1 }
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

class StereoProcessor {
private:
    cv::Ptr<cv::StereoBM> stereoBM_;

public:
    StereoProcessor() {
        int numDisparities = 16 * 6;
        int blockSize = 15;

        stereoBM_ = cv::StereoBM::create(numDisparities, blockSize);
    }

    cv::Mat computeDisparity(
        const cv::Mat& leftImage,
        const cv::Mat& rightImage
    ) {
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
        if (frame.empty()) {
            return false;
        }

        cv::Mat hsv;
        cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);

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

class StereoImageIntegrationApp {
private:
    std::string leftPath_;
    std::string rightPath_;

    StereoCameraModel stereoCamera_;
    StereoProcessor stereoProcessor_;
    GreenObjectDetector detector_;

    Transform T_robot_camera_;
    Transform T_world_robot_;

public:
    StereoImageIntegrationApp(
        const std::string& leftPath,
        const std::string& rightPath
    )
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

        if (leftImage.size() != rightImage.size()) {
            std::cerr << "Left and right images must have same size.\n";
            return;
        }

        processStereoImages(leftImage, rightImage);

        cv::waitKey(0);
        cv::destroyAllWindows();
    }

private:
    void processStereoImages(cv::Mat& leftImage, cv::Mat& rightImage) {
        cv::Mat mask;
        cv::Point2d center;

        bool found = detector_.detect(leftImage, center, mask);

        if (!found) {
            std::cout << "No green object detected in left image.\n";

            cv::imshow("Left Image", leftImage);
            cv::imshow("Right Image", rightImage);
            cv::imshow("Green Mask", mask);
            return;
        }

        cv::Mat disparity = stereoProcessor_.computeDisparity(
            leftImage,
            rightImage
        );

        int u = static_cast<int>(center.x);
        int v = static_cast<int>(center.y);

        double disparityValue = stereoProcessor_.getDisparityAt(
            disparity,
            u,
            v
        );

        double depth = stereoCamera_.disparityToDepth(disparityValue);

        if (depth <= 0.0) {
            std::cout << "Invalid depth.\n";
            std::cout << "Pixel center = (" << u << ", " << v << ")\n";
            std::cout << "Disparity = " << disparityValue << "\n";

            showDisparity(disparity);
            cv::imshow("Left Image", leftImage);
            cv::imshow("Right Image", rightImage);
            cv::imshow("Green Mask", mask);
            return;
        }

        Vec3 p_camera = stereoCamera_.pixelToCameraFrame(u, v, depth);
        Vec3 p_robot = T_robot_camera_.apply(p_camera);
        Vec3 p_world = T_world_robot_.apply(p_robot);

        drawResult(leftImage, center, depth, p_world);
        printResult(p_camera, p_robot, p_world, disparityValue, depth);

        showDisparity(disparity);

        cv::imshow("Left Image - Real World Data Integration", leftImage);
        cv::imshow("Right Image", rightImage);
        cv::imshow("Green Mask", mask);
    }

    void drawResult(
        cv::Mat& frame,
        const cv::Point2d& center,
        double depth,
        const Vec3& p_world
    ) {
        cv::circle(
            frame,
            cv::Point(static_cast<int>(center.x), static_cast<int>(center.y)),
            6,
            cv::Scalar(0, 0, 255),
            -1
        );

        std::string text =
            "Z=" + std::to_string(depth).substr(0, 5) +
            "m World=[" +
            std::to_string(p_world.x).substr(0, 5) + "," +
            std::to_string(p_world.y).substr(0, 5) + "," +
            std::to_string(p_world.z).substr(0, 5) + "]";

        cv::putText(
            frame,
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

    void printResult(
        const Vec3& p_camera,
        const Vec3& p_robot,
        const Vec3& p_world,
        double disparity,
        double depth
    ) {
        std::cout << "\nDetected object:\n";
        std::cout << "Disparity = " << disparity << " px\n";
        std::cout << "Depth = " << depth << " m\n";

        p_camera.print("Camera Frame");
        p_robot.print("Robot Frame");
        p_world.print("World Frame");
    }
};

int main(int argc, char** argv) {
    std::string leftPath = "stereo/left.png";
    std::string rightPath = "stereo/right.png";

    if (argc >= 3) {
        leftPath = argv[1];
        rightPath = argv[2];
    }

    StereoImageIntegrationApp app(leftPath, rightPath);
    app.run();

    return 0;
}