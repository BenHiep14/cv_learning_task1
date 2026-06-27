#include <iostream>
#include <cmath>
#include <string>
#include <opencv2/opencv.hpp>

class RotationMatrix {
private:
    cv::Matx33d R_;

    static double deg2rad(double degree) {
        return degree * CV_PI / 180.0;
    }

public:
    RotationMatrix()
        : R_(cv::Matx33d::eye()) {}

    explicit RotationMatrix(const cv::Matx33d& R)
        : R_(R) {}

    static RotationMatrix Rx(double degree) {
        double theta = deg2rad(degree);
        double c = std::cos(theta);
        double s = std::sin(theta);

        return RotationMatrix(cv::Matx33d(
            1, 0, 0,
            0, c, -s,
            0, s, c
        ));
    }

    static RotationMatrix Ry(double degree) {
        double theta = deg2rad(degree);
        double c = std::cos(theta);
        double s = std::sin(theta);

        return RotationMatrix(cv::Matx33d(
            c, 0, s,
            0, 1, 0,
            -s, 0, c
        ));
    }

    static RotationMatrix Rz(double degree) {
        double theta = deg2rad(degree);
        double c = std::cos(theta);
        double s = std::sin(theta);

        return RotationMatrix(cv::Matx33d(
            c, -s, 0,
            s, c, 0,
            0, 0, 1
        ));
    }

    RotationMatrix operator*(const RotationMatrix& other) const {
        return RotationMatrix(R_ * other.R_);
    }

    cv::Vec3d operator*(const cv::Vec3d& point) const {
        return R_ * point;
    }

    RotationMatrix inverse() const {
        return RotationMatrix(R_.t());
    }

    bool isValidSO3(double eps = 1e-6) const {
        cv::Matx33d shouldBeIdentity = R_.t() * R_;
        cv::Matx33d I = cv::Matx33d::eye();

        double error =
            cv::norm(
                cv::Mat(shouldBeIdentity),
                cv::Mat(I)
            );

        double det =
            cv::determinant(cv::Mat(R_));

        std::cout << "R^T * R error = " << error << "\n";
        std::cout << "det(R) = " << det << "\n";

        return error < eps && std::abs(det - 1.0) < eps;
    }

    void print(const std::string& name) const {
        std::cout << name << " =\n";
        std::cout << cv::Mat(R_) << "\n\n";
    }

    const cv::Matx33d& data() const {
        return R_;
    }
};

int main() {
    std::cout << "=== SO(3) Rotation Matrix OOP Demo ===\n\n";

    RotationMatrix R_roll  = RotationMatrix::Rx(30);
    RotationMatrix R_pitch = RotationMatrix::Ry(20);
    RotationMatrix R_yaw   = RotationMatrix::Rz(45);

    R_roll.print("Rx(30 degrees)");
    R_pitch.print("Ry(20 degrees)");
    R_yaw.print("Rz(45 degrees)");

    RotationMatrix R =
        R_yaw * R_pitch * R_roll;

    R.print("R = Rz * Ry * Rx");

    std::cout << "Check if R is a valid rotation matrix:\n";

    if (R.isValidSO3()) {
        std::cout << "Result: R is a valid SO(3) rotation matrix.\n\n";
    } else {
        std::cout << "Result: R is NOT a valid rotation matrix.\n\n";
    }

    cv::Vec3d p_camera(1.0, 0.0, 2.0);

    cv::Vec3d p_rotated = R * p_camera;

    std::cout << "Original point in Camera Frame:\n";
    std::cout << p_camera << "\n\n";

    std::cout << "Rotated point:\n";
    std::cout << p_rotated << "\n\n";

    RotationMatrix R_inverse = R.inverse();

    cv::Vec3d p_recovered = R_inverse * p_rotated;

    std::cout << "Recovered point using R^T:\n";
    std::cout << p_recovered << "\n\n";

    std::cout << "=== Example: Camera Frame to Robot Frame ===\n";

    cv::Vec3d point_camera(0.5, 0.2, 2.0);

    RotationMatrix R_robot_camera =
        RotationMatrix::Ry(-15);

    cv::Vec3d point_robot =
        R_robot_camera * point_camera;

    std::cout << "Point in Camera Frame:\n";
    std::cout << point_camera << "\n\n";

    R_robot_camera.print("R_robot_camera = Ry(-15 degrees)");

    std::cout << "Point in Robot Frame after rotation:\n";
    std::cout << point_robot << "\n\n";

    return 0;
}