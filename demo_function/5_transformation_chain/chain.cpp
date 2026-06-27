#include <iostream>
#include <cmath>
#include <string>

constexpr double PI = 3.14159265358979323846;

class Vector4 {
private:
    double x_, y_, z_, w_;

public:
    Vector4(double x = 0, double y = 0, double z = 0, double w = 1)
        : x_(x), y_(y), z_(z), w_(w) {}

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
        setIdentity();
    }

    void setIdentity() {
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                m_[r][c] = (r == c) ? 1.0 : 0.0;
            }
        }
    }

    static TransformSE3 identity() {
        return TransformSE3();
    }

    static TransformSE3 fromZRotationTranslation(
        double yawDeg,
        double tx,
        double ty,
        double tz
    ) {
        TransformSE3 T;

        double theta = deg2rad(yawDeg);
        double c = std::cos(theta);
        double s = std::sin(theta);

        T.m_[0][0] = c;   T.m_[0][1] = -s;  T.m_[0][2] = 0;  T.m_[0][3] = tx;
        T.m_[1][0] = s;   T.m_[1][1] =  c;  T.m_[1][2] = 0;  T.m_[1][3] = ty;
        T.m_[2][0] = 0;   T.m_[2][1] =  0;  T.m_[2][2] = 1;  T.m_[2][3] = tz;
        T.m_[3][0] = 0;   T.m_[3][1] =  0;  T.m_[3][2] = 0;  T.m_[3][3] = 1;

        return T;
    }

    static TransformSE3 fromYRotationTranslation(
        double pitchDeg,
        double tx,
        double ty,
        double tz
    ) {
        TransformSE3 T;

        double theta = deg2rad(pitchDeg);
        double c = std::cos(theta);
        double s = std::sin(theta);

        T.m_[0][0] = c;   T.m_[0][1] = 0;   T.m_[0][2] = s;   T.m_[0][3] = tx;
        T.m_[1][0] = 0;   T.m_[1][1] = 1;   T.m_[1][2] = 0;   T.m_[1][3] = ty;
        T.m_[2][0] = -s;  T.m_[2][1] = 0;   T.m_[2][2] = c;   T.m_[2][3] = tz;
        T.m_[3][0] = 0;   T.m_[3][1] = 0;   T.m_[3][2] = 0;   T.m_[3][3] = 1;

        return T;
    }

    TransformSE3 operator*(const TransformSE3& B) const {
        TransformSE3 C;

        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                C.m_[r][c] = 0.0;

                for (int k = 0; k < 4; k++) {
                    C.m_[r][c] += m_[r][k] * B.m_[k][c];
                }
            }
        }

        return C;
    }

    Vector4 operator*(const Vector4& v) const {
        return Vector4(
            m_[0][0]*v.x() + m_[0][1]*v.y() + m_[0][2]*v.z() + m_[0][3]*v.w(),
            m_[1][0]*v.x() + m_[1][1]*v.y() + m_[1][2]*v.z() + m_[1][3]*v.w(),
            m_[2][0]*v.x() + m_[2][1]*v.y() + m_[2][2]*v.z() + m_[2][3]*v.w(),
            m_[3][0]*v.x() + m_[3][1]*v.y() + m_[3][2]*v.z() + m_[3][3]*v.w()
        );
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
    std::cout << "=== Transformation Chain OOP ===\n\n";

    TransformSE3 T_world_robot =
        TransformSE3::fromZRotationTranslation(
            30,
            2.0, 3.0, 0.0
        );

    TransformSE3 T_robot_camera =
        TransformSE3::fromYRotationTranslation(
            -15,
            0.1, 0.0, 0.3
        );

    Vector4 p_camera(0.5, 0.2, 2.0, 1.0);

    TransformSE3 T_world_camera =
        T_world_robot * T_robot_camera;

    Vector4 p_robot =
        T_robot_camera * p_camera;

    Vector4 p_world =
        T_world_camera * p_camera;

    T_world_robot.print("T_world_robot");
    T_robot_camera.print("T_robot_camera");
    T_world_camera.print("T_world_camera = T_world_robot * T_robot_camera");

    p_camera.print("Point in Camera Frame");
    p_robot.print("Point in Robot Frame");
    p_world.print("Point in World Frame");

    std::cout << "\nMeaning:\n";
    std::cout << "p_world = T_world_robot * T_robot_camera * p_camera\n";
    std::cout << "Rightmost transform acts first.\n";

    return 0;
}