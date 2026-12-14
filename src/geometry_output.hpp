#pragma once
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>
#include <Eigen/Geometry>
#include "curve_types.hpp"
#include "mesh_io.hpp"

namespace tpp
{
inline void validateSourcePoint(const CurvePoint& point, int source,
    const pcl::PointCloud<pcl::PointNormal>& cloud, const MeshTriangles& triangles)
{
  if (source < 0 || static_cast<std::size_t>(source) >= triangles.size())
    throw std::runtime_error("Invalid source triangle");
  const auto& tri = triangles[source];
  const CurvePoint a = cloud[tri[0]].getVector3fMap().cast<double>();
  const CurvePoint u = cloud[tri[1]].getVector3fMap().cast<double>() - a;
  const CurvePoint v = cloud[tri[2]].getVector3fMap().cast<double>() - a;
  const CurvePoint n = u.cross(v), d = point - a;
  const double n2 = n.squaredNorm();
  if (!(n2 > 1e-28)) throw std::runtime_error("Degenerate source triangle");
  const double b = d.cross(v).dot(n) / n2, c = u.cross(d).dot(n) / n2;
  if (!point.allFinite() || std::fabs(d.dot(n)) > 1e-8 * std::sqrt(n2) ||
      b < -1e-7 || c < -1e-7 || b+c > 1+1e-7)
    throw std::runtime_error("Point outside source triangle");
}

inline void writeLinePly(const std::filesystem::path& path,
    const std::vector<std::array<CurvePoint, 2>>& lines,
    const std::array<int,3>& color,
    const std::vector<std::array<int,3>>* colors=nullptr)
{
  if(colors && colors->size()!=lines.size()) throw std::runtime_error("Line color count mismatch");
  std::ofstream out(path);
  out << "ply\nformat ascii 1.0\nelement vertex " << lines.size()*2
      << "\nproperty double x\nproperty double y\nproperty double z\nelement edge " << lines.size()
      << "\nproperty int vertex1\nproperty int vertex2\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
      << std::setprecision(17);
  for (const auto& line : lines)
    for (const auto& p : line) out << p.x() << ' ' << p.y() << ' ' << p.z() << '\n';
  for (std::size_t i=0; i<lines.size(); ++i) {
    const auto& rgb=colors?(*colors)[i]:color;
    out << 2*i << ' ' << 2*i+1 << ' ' << rgb[0] << ' ' << rgb[1] << ' ' << rgb[2] << '\n';
  }
  out.close();
  if (!out) throw std::runtime_error("Cannot write " + path.string());
}
// A flat, uniformly coloured triangle mesh such as an arrow glyph.
inline void writeTrianglePly(const std::filesystem::path& path,
    const std::vector<CurvePoint>& vertices,
    const std::vector<std::array<int,3>>& faces,
    const std::array<int,3>& color)
{
  std::ofstream out(path);
  out << "ply\nformat ascii 1.0\nelement vertex " << vertices.size()
      << "\nproperty double x\nproperty double y\nproperty double z\n"
      << "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face " << faces.size()
      << "\nproperty list uchar int vertex_indices\nend_header\n" << std::setprecision(17);
  for (const auto& p : vertices)
    out << p.x() << ' ' << p.y() << ' ' << p.z() << ' ' << color[0] << ' ' << color[1] << ' ' << color[2] << '\n';
  for (const auto& f : faces) out << "3 " << f[0] << ' ' << f[1] << ' ' << f[2] << '\n';
  out.close();
  if (!out) throw std::runtime_error("Cannot write " + path.string());
}
}  // namespace tpp
