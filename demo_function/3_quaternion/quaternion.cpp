#include <iostream>
#include <cmath>
#include <string>
#include <stdexcept>

constexpr double PI = 3.14159265358979323846;
constexpr double EPS = 1e-9;

class Vec3 {
private:
    double x_, y_, z_;

public:
    Vec3(double x = 0, double y = 0, double z = 0)
        : x_(x), y_(y), z_(z) {}

    double x() const { return x_; }
    double y() const { return y_; }
    double z() const { return z_; }

    double norm() const {
        return std::sqrt(x_ * x_ + y_ * y_ + z_ * z_);
    }

    Vec3 normalized() const {
        double n = norm();

        if (n < EPS) {
            throw std::runtime_error("Cannot normalize zero vector");
        }

        return Vec3(x_ / n, y_ / n, z_ / n);
    }

    void print(const std::string& name) const {
        std::cout << name << " = ["
                  << x_ << ", " << y_ << ", " << z_ << "]\n";
    }
};

class Mat3 {
private:
    double m_[3][3];

public:
    Mat3() {
        setIdentity();
    }

    Mat3(const double values[3][3]) {
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                m_[r][c] = values[r][c];
            }
        }
    }

    Mat3(std::initializer_list<std::initializer_list<double>> values) {
        if (values.size() != 3) {
            throw std::runtime_error("Mat3 must have exactly 3 rows");
        }

        int r = 0;
        for (const auto& row : values) {
            if (row.size() != 3) {
                throw std::runtime_error("Each Mat3 row must have exactly 3 columns");
            }

            int c = 0;
            for (double v : row) {
                m_[r][c] = v;
                c++;
            }

            r++;
        }
    }

    void setIdentity() {
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                m_[r][c] = (r == c) ? 1.0 : 0.0;
            }
        }
    }

    double operator()(int r, int c) const {
        return m_[r][c];
    }

    double& operator()(int r, int c) {
        return m_[r][c];
    }

    void print(const std::string& name) const {
        std::cout << name << ":\n";

        for (int r = 0; r < 3; r++) {
            std::cout << "[ ";

            for (int c = 0; c < 3; c++) {
                std::cout << m_[r][c] << " ";
            }

            std::cout << "]\n";
        }

        std::cout << "\n";
    }
};

class Quaternion {
private:
    double w_, x_, y_, z_;

    static double deg2rad(double degree) {
        return degree * PI / 180.0;
    }

public:
    Quaternion(double w = 1, double x = 0, double y = 0, double z = 0)
        : w_(w), x_(x), y_(y), z_(z) {}

    double w() const { return w_; }
    double x() const { return x_; }
    double y() const { return y_; }
    double z() const { return z_; }

    double norm() const {
        return std::sqrt(
            w_ * w_ +
            x_ * x_ +
            y_ * y_ +
            z_ * z_
        );
    }

    Quaternion normalized() const {
        double n = norm();

        if (n < EPS) {
            throw std::runtime_error("Cannot normalize zero quaternion");
        }

        return Quaternion(
            w_ / n,
            x_ / n,
            y_ / n,
            z_ / n
        );
    }

    Quaternion conjugate() const {
        return Quaternion(w_, -x_, -y_, -z_);
    }

    Quaternion operator*(const Quaternion& q) const {
        return Quaternion(
            w_ * q.w_ - x_ * q.x_ - y_ * q.y_ - z_ * q.z_,
            w_ * q.x_ + x_ * q.w_ + y_ * q.z_ - z_ * q.y_,
            w_ * q.y_ - x_ * q.z_ + y_ * q.w_ + z_ * q.x_,
            w_ * q.z_ + x_ * q.y_ - y_ * q.x_ + z_ * q.w_
        );
    }

    static Quaternion fromAxisAngle(const Vec3& axis, double degree) {
        Vec3 u = axis.normalized();

        double theta = deg2rad(degree);
        double half = theta / 2.0;

        return Quaternion(
            std::cos(half),
            u.x() * std::sin(half),
            u.y() * std::sin(half),
            u.z() * std::sin(half)
        ).normalized();
    }

    Mat3 toRotationMatrix() const {
        Quaternion q = this->normalized();

        double w = q.w_;
        double x = q.x_;
        double y = q.y_;
        double z = q.z_;

        return Mat3{
            {
                1 - 2 * (y * y + z * z),
                2 * (x * y - w * z),
                2 * (x * z + w * y)
            },
            {
                2 * (x * y + w * z),
                1 - 2 * (x * x + z * z),
                2 * (y * z - w * x)
            },
            {
                2 * (x * z - w * y),
                2 * (y * z + w * x),
                1 - 2 * (x * x + y * y)
            }
        };
    }

    void print(const std::string& name) const {
        std::cout << name << " = ["
                  << w_ << ", "
                  << x_ << ", "
                  << y_ << ", "
                  << z_ << "]\n";
    }
};

class QuaternionDemoApp {
public:
    void run() {
        std::cout << "=== Quaternion Demo OOP ===\n\n";

        Quaternion q_yaw =
            Quaternion::fromAxisAngle(Vec3(0, 0, 1), 90);

        q_yaw.print("Quaternion yaw 90 deg around Z");

        std::cout << "Norm(q_yaw) = "
                  << q_yaw.norm()
                  << "\n\n";

        Mat3 R_yaw = q_yaw.toRotationMatrix();
        R_yaw.print("Rotation Matrix from q_yaw");

        Quaternion q_pitch =
            Quaternion::fromAxisAngle(Vec3(0, 1, 0), 30);

        q_pitch.print("Quaternion pitch 30 deg around Y");

        Quaternion q_combined = q_yaw * q_pitch;
        q_combined.print("Combined Quaternion q_yaw * q_pitch");

        std::cout << "Norm(q_combined) = "
                  << q_combined.norm()
                  << "\n\n";

        Mat3 R_combined = q_combined.toRotationMatrix();
        R_combined.print("Rotation Matrix Combined");
    }
};

int main() {
    try {
        QuaternionDemoApp app;
        app.run();
    }
    catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}