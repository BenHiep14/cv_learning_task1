#include <iostream>
#include <iomanip>
#include <cmath>

class Vec3 {
    private :
        double x, y, z;
        
    public :
        Vec3(double x = 0, double y = 0, double z = 0) {
            this->x = x;
            this->y = y;
            this->z = z;
        }
        
        Vec3 operator+(const Vec3& b) {
            return Vec3(x + b.x, y + b.y, z + b.z);
        }
        
        Vec3 operator-(const Vec3& b) {
            return Vec3(x - b.x,
                        y - b.y,
                        z - b.z);
        }
        
        Vec3 operator*(double s) {
            return Vec3(x*s, y*s, z*s);
        }
        
        double norm() const {
            return std::sqrt(x*x + y*y + z*z);
        }
        
        void print(const std::string& name) {
            std::cout << name << " = [" << x << ", " << y << ", " << z <<"]\n";
        }
};

int main() {
    std::cout << "<=========== Translation Vector ===========>\n";
    
    Vec3 P(3, 1, 0);
    Vec3 t1(1, 2, 1);
    Vec3 t2(2, 2, 2);
    
    Vec3 P_after_t1 = P + t1;
    Vec3 total_t = t1 + t2;
    Vec3 P_after_all = P + total_t;
    
    P.print("Original Position");
    t1.print("Translation t1");
    P_after_t1.print("P + t1");
    
    std::cout << "<=========== Sequential Translation ===========>\n";
    t2.print("Translation t2");
    total_t.print("Total Translation t1 + t2");
    P_after_all.print("Final Position");
    
    std::cout << "Distance Length = " << std::fixed << std::setprecision(2) <<  total_t.norm() << ".\n";
}