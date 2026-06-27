#include <iostream>
#include <cmath>
#include <string>
#include <stdexcept>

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

    Vec3 operator+(const Vec3& b) const {
        return Vec3(x_ + b.x_, y_ + b.y_, z_ + b.z_);
    }

    Vec3 operator-(const Vec3& b) const {
        return Vec3(x_ - b.x_, y_ - b.y_, z_ - b.z_);
    }

    Vec3 operator*(double s) const {
        return Vec3(x_ * s, y_ * s, z_ * s);
    }

    double dot(const Vec3& b) const {
        return x_ * b.x_ + y_ * b.y_ + z_ * b.z_;
    }

    Vec3 cross(const Vec3& b) const {
        return Vec3(
            y_ * b.z_ - z_ * b.y_,
            z_ * b.x_ - x_ * b.z_,
            x_ * b.y_ - y_ * b.x_
        );
    }

    double norm() const {
        return std::sqrt(this->dot(*this));
    }

    Vec3 normalized() const {
        double n = norm();

        if (n < EPS) {
            throw std::runtime_error("Cannot normalize zero vector");
        }

        return (*this) * (1.0 / n);
    }

    void print(const std::string& name) const {
        std::cout << name << " = ["
                  << x_ << ", " << y_ << ", " << z_ << "]\n";
    }
};

class Mat3 {
private:
    Vec3 c1_, c2_, c3_; // columns

public:
    Mat3(
        const Vec3& col1 = Vec3(1, 0, 0),
        const Vec3& col2 = Vec3(0, 1, 0),
        const Vec3& col3 = Vec3(0, 0, 1)
    ) : c1_(col1), c2_(col2), c3_(col3) {}

    const Vec3& c1() const { return c1_; }
    const Vec3& c2() const { return c2_; }
    const Vec3& c3() const { return c3_; }

    double determinant() const {
        return c1_.dot(c2_.cross(c3_));
    }

    Mat3 orthonormalized() const {
        Vec3 v1 = c1_;
        Vec3 v2 = c2_;

        Vec3 e1 = v1.normalized();

        Vec3 projection_v2_on_e1 = e1 * v2.dot(e1);

        Vec3 u2 = v2 - projection_v2_on_e1;

        Vec3 e2 = u2.normalized();

        Vec3 e3 = e1.cross(e2).normalized();

        return Mat3(e1, e2, e3);
    }

    void checkOrthonormality(const std::string& title) const {
        std::cout << "=== " << title << " ===\n";

        std::cout << "||c1|| = " << c1_.norm() << "\n";
        std::cout << "||c2|| = " << c2_.norm() << "\n";
        std::cout << "||c3|| = " << c3_.norm() << "\n";

        std::cout << "c1 dot c2 = " << c1_.dot(c2_) << "\n";
        std::cout << "c1 dot c3 = " << c1_.dot(c3_) << "\n";
        std::cout << "c2 dot c3 = " << c2_.dot(c3_) << "\n";

        std::cout << "det(R) = " << determinant() << "\n\n";
    }

    void print(const std::string& name) const {
        std::cout << name << ":\n";

        std::cout << "[ " << c1_.x() << " " << c2_.x() << " " << c3_.x() << " ]\n";
        std::cout << "[ " << c1_.y() << " " << c2_.y() << " " << c3_.y() << " ]\n";
        std::cout << "[ " << c1_.z() << " " << c2_.z() << " " << c3_.z() << " ]\n\n";
    }
};

int main() {
    std::cout << "=== 3.3 Orthonormalization Demo OOP ===\n\n";

    Mat3 R_drifted(
        Vec3(1.000, 0.010, 0.000),
        Vec3(0.020, 0.990, 0.030),
        Vec3(0.000, 0.020, 1.010)
    );

    R_drifted.print("Drifted Rotation Matrix");
    R_drifted.checkOrthonormality("Before Gram-Schmidt");

    Mat3 R_fixed = R_drifted.orthonormalized();

    R_fixed.print("Fixed Rotation Matrix");
    R_fixed.checkOrthonormality("After Gram-Schmidt");

    std::cout << "Meaning:\n";
    std::cout << "Numerical drift makes matrix columns non-unit and non-perpendicular.\n";
    std::cout << "Gram-Schmidt repairs the matrix so it becomes a valid SO(3)-like rotation basis.\n";

    return 0;
}