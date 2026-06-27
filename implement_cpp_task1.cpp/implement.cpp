#include <iostream>
#include <array>
#include <cmath>
#include <cassert>
#include <stdexcept>
#include <chrono>
#include <string>

constexpr double EPS = 1e-9;
constexpr double PI = 3.14159265358979323846;

class Vec3 {
private:
    double x_, y_, z_;

public:
    Vec3(double x = 0, double y = 0, double z = 0)
        : x_(x), y_(y), z_(z) {}

    double x() const { return x_; }
    double y() const { return y_; }
    double z() const { return z_; }

    double& operator[](int i) {
        if (i == 0) return x_;
        if (i == 1) return y_;
        if (i == 2) return z_;
        throw std::out_of_range("Vec3 index out of range");
    }

    double operator[](int i) const {
        if (i == 0) return x_;
        if (i == 1) return y_;
        if (i == 2) return z_;
        throw std::out_of_range("Vec3 index out of range");
    }

    Vec3 operator+(const Vec3& other) const {
        return Vec3(x_ + other.x_, y_ + other.y_, z_ + other.z_);
    }

    Vec3 operator-(const Vec3& other) const {
        return Vec3(x_ - other.x_, y_ - other.y_, z_ - other.z_);
    }

    Vec3 operator*(double s) const {
        return Vec3(x_ * s, y_ * s, z_ * s);
    }

    double dot(const Vec3& other) const {
        return x_ * other.x_ + y_ * other.y_ + z_ * other.z_;
    }

    double norm() const {
        return std::sqrt(dot(*this));
    }

    void print(const std::string& name) const {
        std::cout << name << " = ["
                  << x_ << ", " << y_ << ", " << z_ << "]\n";
    }
};

class Mat3 {
private:
    std::array<double, 9> data_;

    static double deg2rad(double degree) {
        return degree * PI / 180.0;
    }

public:
    Mat3() {
        data_.fill(0.0);
    }

    Mat3(std::initializer_list<double> values) {
        if (values.size() != 9) {
            throw std::runtime_error("Mat3 must have exactly 9 values");
        }

        int i = 0;
        for (double v : values) {
            data_[i++] = v;
        }
    }

    static Mat3 identity() {
        return Mat3{
            1, 0, 0,
            0, 1, 0,
            0, 0, 1
        };
    }

    static Mat3 Rx(double degree) {
        double t = deg2rad(degree);
        double c = std::cos(t);
        double s = std::sin(t);

        return Mat3{
            1, 0, 0,
            0, c, -s,
            0, s, c
        };
    }

    static Mat3 Ry(double degree) {
        double t = deg2rad(degree);
        double c = std::cos(t);
        double s = std::sin(t);

        return Mat3{
            c, 0, s,
            0, 1, 0,
            -s, 0, c
        };
    }

    static Mat3 Rz(double degree) {
        double t = deg2rad(degree);
        double c = std::cos(t);
        double s = std::sin(t);

        return Mat3{
            c, -s, 0,
            s, c, 0,
            0, 0, 1
        };
    }

    static Mat3 fromRPY(double rollDeg, double pitchDeg, double yawDeg) {
        return Rz(yawDeg) * Ry(pitchDeg) * Rx(rollDeg);
    }

    double& operator()(int row, int col) {
        return data_[row * 3 + col];
    }

    double operator()(int row, int col) const {
        return data_[row * 3 + col];
    }

    Mat3 operator*(const Mat3& B) const {
        Mat3 C;

        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                double sum = 0.0;

                for (int k = 0; k < 3; k++) {
                    sum += (*this)(r, k) * B(k, c);
                }

                C(r, c) = sum;
            }
        }

        return C;
    }

    Vec3 operator*(const Vec3& v) const {
        return Vec3(
            (*this)(0,0) * v.x() + (*this)(0,1) * v.y() + (*this)(0,2) * v.z(),
            (*this)(1,0) * v.x() + (*this)(1,1) * v.y() + (*this)(1,2) * v.z(),
            (*this)(2,0) * v.x() + (*this)(2,1) * v.y() + (*this)(2,2) * v.z()
        );
    }

    Mat3 transpose() const {
        Mat3 T;

        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                T(r, c) = (*this)(c, r);
            }
        }

        return T;
    }

    double determinant() const {
        double a = (*this)(0,0), b = (*this)(0,1), c = (*this)(0,2);
        double d = (*this)(1,0), e = (*this)(1,1), f = (*this)(1,2);
        double g = (*this)(2,0), h = (*this)(2,1), i = (*this)(2,2);

        return a * (e*i - f*h)
             - b * (d*i - f*g)
             + c * (d*h - e*g);
    }

    bool isApproxIdentity(double eps = 1e-6) const {
        Mat3 I = Mat3::identity();

        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                if (std::abs((*this)(r, c) - I(r, c)) > eps) {
                    return false;
                }
            }
        }

        return true;
    }

    bool isRotationMatrix() const {
        Mat3 RtR = this->transpose() * (*this);
        double det = this->determinant();

        return RtR.isApproxIdentity() && std::abs(det - 1.0) < 1e-6;
    }

    void print(const std::string& name) const {
        std::cout << name << " =\n";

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

class SO3Tester {
public:
    static void run() {
        std::cout << "Running unit tests...\n";

        Mat3 I = Mat3::identity();
        assert(I.isApproxIdentity());

        Vec3 v(1, 2, 3);
        Vec3 result = I * v;

        assert(std::abs(result.x() - 1) < EPS);
        assert(std::abs(result.y() - 2) < EPS);
        assert(std::abs(result.z() - 3) < EPS);

        Mat3 R = Mat3::Rz(90);
        assert(R.isRotationMatrix());

        Vec3 x_axis(1, 0, 0);
        Vec3 rotated = R * x_axis;

        assert(std::abs(rotated.x() - 0) < 1e-6);
        assert(std::abs(rotated.y() - 1) < 1e-6);
        assert(std::abs(rotated.z() - 0) < 1e-6);

        std::cout << "All tests passed.\n\n";
    }
};

class MatrixProfiler {
public:
    static void profileMultiplication() {
        Mat3 R = Mat3::fromRPY(10, 20, 45);

        auto start = std::chrono::high_resolution_clock::now();

        Mat3 result = Mat3::identity();

        for (int i = 0; i < 1000000; i++) {
            result = result * R;
        }

        auto end = std::chrono::high_resolution_clock::now();

        auto duration =
            std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

        std::cout << "Profiling result: "
                  << duration.count()
                  << " ms for 1,000,000 matrix multiplications\n\n";
    }
};

class SO3DemoApp {
public:
    void run() {
        std::cout << "=== C++ Engineering for SO(3) OOP ===\n\n";

        SO3Tester::run();

        Mat3 R_roll  = Mat3::Rx(30);
        Mat3 R_pitch = Mat3::Ry(20);
        Mat3 R_yaw   = Mat3::Rz(45);

        R_roll.print("Rx(30)");
        R_pitch.print("Ry(20)");
        R_yaw.print("Rz(45)");

        Mat3 R = Mat3::fromRPY(30, 20, 45);

        R.print("R = Rz * Ry * Rx");

        std::cout << "det(R) = " << R.determinant() << "\n";
        std::cout << "Is R valid SO(3)? "
                  << (R.isRotationMatrix() ? "YES" : "NO")
                  << "\n\n";

        Vec3 point_camera(0.5, 0.2, 2.0);
        Vec3 point_robot = R * point_camera;

        point_camera.print("Point in Camera Frame");
        point_robot.print("Point after Rotation");

        testExceptionHandling(point_camera);

        MatrixProfiler::profileMultiplication();

        std::cout << "Program finished successfully.\n";
    }

private:
    void testExceptionHandling(const Vec3& point) {
        std::cout << "\nTesting exception handling:\n";

        try {
            std::cout << point[5] << "\n";
        } catch (const std::exception& e) {
            std::cerr << "Caught exception: " << e.what() << "\n\n";
        }
    }
};

int main() {
    try {
        SO3DemoApp app;
        app.run();
    }
    catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}