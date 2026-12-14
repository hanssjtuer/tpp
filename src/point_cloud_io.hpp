// Read the same ordered vertices in every stage, including float64 PLY coordinates/normals.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>

#include <pcl/PCLPointCloud2.h>
#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace tpp
{
inline bool cloudFromBlob(const pcl::PCLPointCloud2& blob,
                          pcl::PointCloud<pcl::PointNormal>& cloud)
{
  const std::array<std::string, 7> names =
      {"x", "y", "z", "normal_x", "normal_y", "normal_z", "curvature"};
  std::array<const pcl::PCLPointField*, 7> fields{};
  for (std::size_t i = 0; i < names.size(); ++i)
  {
    for (const auto& f : blob.fields)
      if (f.name == names[i])
        fields[i] = &f;
    if (!fields[i] && i < 6)
    {
      std::cerr << "Missing point field: " << names[i] << '\n';
      return false;
    }
    if (fields[i])
    {
      const auto& f = *fields[i];
      const std::size_t bytes = f.datatype == pcl::PCLPointField::FLOAT32 ? 4 :
                                f.datatype == pcl::PCLPointField::FLOAT64 ? 8 : 0;
      if (bytes == 0 || f.count != 1 || f.offset + bytes > blob.point_step)
      {
        std::cerr << "Unsupported point field: " << names[i] << '\n';
        return false;
      }
    }
  }
  const std::size_t n = static_cast<std::size_t>(blob.width) * blob.height;
  const std::size_t row_bytes = static_cast<std::size_t>(blob.width) * blob.point_step;
  if (n == 0 || blob.row_step < row_bytes ||
      (static_cast<std::size_t>(blob.height) - 1) * blob.row_step + row_bytes > blob.data.size())
  {
    std::cerr << "Empty or truncated point cloud\n";
    return false;
  }
  const std::uint16_t endian_probe = 1;
  const bool host_bigendian = *reinterpret_cast<const std::uint8_t*>(&endian_probe) == 0;
  cloud.resize(n);
  for (std::size_t i = 0; i < n; ++i)
  {
    const auto* src = blob.data.data() + (i / blob.width) * blob.row_step +
                      (i % blob.width) * blob.point_step;
    auto& p = cloud.points[i];
    const std::array<float*, 7> dst =
        {&p.x, &p.y, &p.z, &p.normal_x, &p.normal_y, &p.normal_z, &p.curvature};
    for (std::size_t j = 0; j < fields.size(); ++j)
    {
      *dst[j] = 0.0f;
      if (!fields[j])
        continue;
      const auto& f = *fields[j];
      const std::size_t bytes = f.datatype == pcl::PCLPointField::FLOAT32 ? 4 : 8;
      std::array<std::uint8_t, 8> value{};
      for (std::size_t b = 0; b < bytes; ++b)
        value[b] = src[f.offset + (blob.is_bigendian == host_bigendian ? b : bytes - 1 - b)];
      if (bytes == 4)
        std::memcpy(dst[j], value.data(), 4);
      else
      {
        double v;
        std::memcpy(&v, value.data(), 8);
        *dst[j] = static_cast<float>(v);
      }
    }
    const double normal_sq = static_cast<double>(p.normal_x) * p.normal_x +
                             static_cast<double>(p.normal_y) * p.normal_y +
                             static_cast<double>(p.normal_z) * p.normal_z;
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
        !std::isfinite(normal_sq) || normal_sq < 1e-12 || !std::isfinite(p.curvature))
    {
      std::cerr << "Invalid position, normal or curvature at point " << i << '\n';
      return false;
    }
  }
  return true;
}

inline bool loadPointNormals(const std::string& path,
                             pcl::PointCloud<pcl::PointNormal>& cloud)
{
  pcl::PCLPointCloud2 blob;
  const bool is_pcd = path.size() > 4 && path.compare(path.size() - 4, 4, ".pcd") == 0;
  const int code = is_pcd ? pcl::io::loadPCDFile(path, blob) : pcl::io::loadPLYFile(path, blob);
  if (code < 0)
  {
    std::cerr << "Failed to load point cloud: " << path << '\n';
    return false;
  }
  return cloudFromBlob(blob, cloud);
}
}  // namespace tpp
