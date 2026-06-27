#include <iostream>
#include <cmath>
#include <string>

constexpr double PI = 3.14159265358979323846;

class Vector3 {
private:
    double x_, y_, z_;

public:
    Vector3(double x = 0, double y = 0, double z = 0)
        : x_(x), y_(y), z_(z) {}

    double x() const { return x_; }
    double y() const { return y_; }
    double z() const { return z_; }

    void print(const std::string& name) const {
        std::cout << name << " = ["
                  << x_ << ", " << y_ << ", " << z_ << "]\n";
    }
};

class Vector4 {
private:
    double x_, y_, z_, w_;

public:
    Vector4(double x = 0, double y = 0, double z = 0, double w = 1)
        : x_(x), y_(y), z_(z), w_(w) {}

    static Vector4 fromPoint(const Vector3& p) {
        return Vector4(p.x(), p.y(), p.z(), 1.0);
    }

    static Vector4 fromDirection(const Vector3& v) {
        return Vector4(v.x(), v.y(), v.z(), 0.0);
    }

    double x() const { return x_; }
    double y() const { return y_; }
    double z() const { return z_; }
    double w() const { return w_; }

    void print(const std::string& name) const {
        std::cout << name << " = ["
                  << x_ << ", " << y_ << ", "
                  << z_ << ", " << w_ << "]\n";
    }
};

class TransformSE3 {
private:
    double m_[4][4];

    static double deg2rad(double deg) {
        return deg * PI / 180.0;
    }

public:
    TransformSE3() {
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                m_[r][c] = (r == c) ? 1.0 : 0.0;
            }
        }
    }

    static TransformSE3 fromZRotationTranslation(double yawDeg,
                                                 const Vector3& t) {
        TransformSE3 T;

        double theta = deg2rad(yawDeg);
        double c = std::cos(theta);
        double s = std::sin(theta);

        T.m_[0][0] = c;   T.m_[0][1] = -s;  T.m_[0][2] = 0;  T.m_[0][3] = t.x();
        T.m_[1][0] = s;   T.m_[1][1] =  c;  T.m_[1][2] = 0;  T.m_[1][3] = t.y();
        T.m_[2][0] = 0;   T.m_[2][1] =  0;  T.m_[2][2] = 1;  T.m_[2][3] = t.z();
        T.m_[3][0] = 0;   T.m_[3][1] =  0;  T.m_[3][2] = 0;  T.m_[3][3] = 1;

        return T;
    }

    Vector4 transform(const Vector4& v) const {
        return Vector4(
            m_[0][0]*v.x() + m_[0][1]*v.y() + m_[0][2]*v.z() + m_[0][3]*v.w(),
            m_[1][0]*v.x() + m_[1][1]*v.y() + m_[1][2]*v.z() + m_[1][3]*v.w(),
            m_[2][0]*v.x() + m_[2][1]*v.y() + m_[2][2]*v.z() + m_[2][3]*v.w(),
            m_[3][0]*v.x() + m_[3][1]*v.y() + m_[3][2]*v.z() + m_[3][3]*v.w()
        );
    }

    Vector4 operator*(const Vector4& v) const {
        return transform(v);
    }

    void print(const std::string& name) const {
        std::cout << name << ":\n";
        for (int r = 0; r < 4; r++) {
            std::cout << "[ ";
            for (int c = 0; c < 4; c++) {
                std::cout << m_[r][c] << " ";
            }
            std::cout << "]\n";
        }
        std::cout << "\n";
    }
};

int main() {
    std::cout << "=== Homogeneous Coordinates SE(3) OOP ===\n\n";

    Vector3 point3D(1, 0, 2);
    Vector4 pointH = Vector4::fromPoint(point3D);

    Vector3 direction3D(1, 0, 0);
    Vector4 directionH = Vector4::fromDirection(direction3D);

    point3D.print("3D Point");
    pointH.print("Homogeneous Point");

    direction3D.print("3D Direction");
    directionH.print("Homogeneous Direction");

    TransformSE3 T =
        TransformSE3::fromZRotationTranslation(
            90,
            Vector3(2, 3, 1)
        );

    T.print("T = [R t; 0 1]");

    Vector4 transformedPoint = T * pointH;
    Vector4 transformedDirection = T * directionH;

    transformedPoint.print("Transformed Point");
    transformedDirection.print("Transformed Direction");

    std::cout << "\nNotice:\n";
    std::cout << "Point has w = 1, so translation affects it.\n";
    std::cout << "Direction has w = 0, so translation does NOT affect it.\n";

    return 0;
}