// Vertical separation of the tyre mesh and finite, near-horizontal CAD facets.
// Clip both meshes' XY overlap; on each overlap the vertical separation is affine.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

struct Point { double x, y, z; };
struct Face { int a, b, c; };
struct Road {
    Point a, b, c;
    double gx, gy, orientation;
    int index;
    double height(const Point &p) const { return a.z + gx*(p.x-a.x) + gy*(p.y-a.y); }
};
static double side(Point a, Point b, Point p) {
    return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);
}
static Point between(Point a, Point b, double u) {
    return {a.x+u*(b.x-a.x), a.y+u*(b.y-a.y), a.z+u*(b.z-a.z)};
}
static int clip(const Point *in, int count, Point *out, Point a, Point b, double orientation) {
    int size=0;
    if (!count) return 0;
    Point last=in[count-1];
    double from=orientation*side(a,b,last);
    for (int i=0; i<count; ++i) {
        double to=orientation*side(a,b,in[i]);
        if ((from>=0)!=(to>=0)) out[size++]=between(last,in[i],from/(from-to));
        if (to>=0) out[size++]=in[i];
        last=in[i]; from=to;
    }
    return size;
}

extern "C" void replay_gaps(int frames, int nv, int nf, int nt, const Point *vertices,
        const Face *faces, const Point *triangles, const Point *centres, const double *rotations,
        double *gaps, int *winning) {
    std::vector<Road> roads;
    for (int j=0; j<nt; ++j) {
        Point a=triangles[3*j], b=triangles[3*j+1], c=triangles[3*j+2];
        double det=side(a,b,c);
        if (std::abs(det)<1.e-14) continue;
        double gx=((b.z-a.z)*(c.y-a.y)-(b.y-a.y)*(c.z-a.z))/det;
        double gy=((b.x-a.x)*(c.z-a.z)-(b.z-a.z)*(c.x-a.x))/det;
        if (1./std::sqrt(1+gx*gx+gy*gy)<.1) continue;
        roads.push_back({a,b,c,gx,gy,std::copysign(1.,det),j});
    }
    std::vector<Point> world(nv);
    std::vector<double> distance(nv);
    double radius=0;
    for (int k=0;k<nv;++k) radius=std::max(radius,std::hypot(std::hypot(vertices[k].x,vertices[k].y),vertices[k].z));
    for (int i=0;i<frames;++i) {
        Point centre=centres[i];
        const double *r=rotations+9*i;
        for (int k=0;k<nv;++k) {
            Point p=vertices[k];
            world[k]={centre.x+r[0]*p.x+r[1]*p.y+r[2]*p.z,
                      centre.y+r[3]*p.x+r[4]*p.y+r[5]*p.z,
                      centre.z+r[6]*p.x+r[7]*p.y+r[8]*p.z};
        }
        double best=std::numeric_limits<double>::infinity();
        int winner=-1;
        for (const auto &s : roads) {
            if (std::min({s.a.x,s.b.x,s.c.x})>centre.x+radius || std::max({s.a.x,s.b.x,s.c.x})<centre.x-radius ||
                std::min({s.a.y,s.b.y,s.c.y})>centre.y+radius || std::max({s.a.y,s.b.y,s.c.y})<centre.y-radius) continue;
            // Restrict the static query to support below the axle.
            double h=s.height(centre), dh=radius*std::hypot(s.gx,s.gy);
            if (h-dh>centre.z || centre.z-radius-(h+dh)>=best) continue;
            int low=0;
            for (int k=0;k<nv;++k) {
                distance[k]=world[k].z-s.height(world[k]);
                if (distance[k]<distance[low]) low=k;
            }
            if (distance[low]>=best) continue;
            Point p=world[low];
            if (s.orientation*side(s.a,s.b,p)>=0 && s.orientation*side(s.b,s.c,p)>=0 &&
                s.orientation*side(s.c,s.a,p)>=0 && s.height(p)<=centre.z) {
                best=distance[low]; winner=s.index; continue;
            }
            for (int k=0;k<nf;++k) {
                Face f=faces[k];
                if (std::min({distance[f.a],distance[f.b],distance[f.c]})>=best) continue;
                Point a[8]={world[f.a],world[f.b],world[f.c]}, b[8];
                int count=clip(a,3,b,s.a,s.b,s.orientation);
                count=clip(b,count,a,s.b,s.c,s.orientation);
                count=clip(a,count,b,s.c,s.a,s.orientation);
                for (int n=0;n<count;++n) {
                    double z=s.height(b[n]), gap=b[n].z-z;
                    if (z<=centre.z && gap<best) { best=gap; winner=s.index; }
                }
            }
        }
        gaps[i]=best; winning[i]=winner;
    }
}
