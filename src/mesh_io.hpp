// Shared mesh loading: keep original vertex indices for the saved labels and triangle topology.
#pragma once

#include <array>
#include <iostream>
#include <string>
#include <vector>

#include <pcl/PolygonMesh.h>

#include "point_cloud_io.hpp"

namespace tpp
{
using MeshTriangles = std::vector<std::array<int, 3>>;

inline bool loadTriangleMesh(const std::string& path,
                             pcl::PointCloud<pcl::PointNormal>& cloud,
                             MeshTriangles& triangles)
{
  if (path.size() < 4 || path.compare(path.size() - 4, 4, ".ply") != 0)
  {
    std::cerr << "A PLY mesh with faces is required for mesh-edge bands: " << path << '\n';
    return false;
  }
  pcl::PolygonMesh mesh;
  if (pcl::io::loadPLYFile(path, mesh) < 0 || !cloudFromBlob(mesh.cloud, cloud))
  {
    std::cerr << "Failed to load PLY mesh: " << path << '\n';
    return false;
  }
  triangles.clear();
  triangles.reserve(mesh.polygons.size());
  for (const auto& polygon : mesh.polygons)
  {
    const auto& v = polygon.vertices;
    if (v.size() < 3)
    {
      std::cerr << "Mesh face has fewer than three vertices: " << path << '\n';
      return false;
    }
    for (auto index : v)
      if (static_cast<std::size_t>(index) >= cloud.size())
      {
        std::cerr << "Mesh face vertex index out of range: " << path << '\n';
        return false;
      }
    for (std::size_t k = 2; k < v.size(); ++k)
    {
      const std::array<int, 3> tri = {static_cast<int>(v[0]), static_cast<int>(v[k - 1]),
                                     static_cast<int>(v[k])};
      if (tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0])
      {
        std::cerr << "Mesh face has repeated vertex indices: " << path << '\n';
        return false;
      }
      triangles.push_back(tri);
    }
  }
  if (triangles.empty())
  {
    std::cerr << "A PLY mesh with faces is required for mesh-edge bands: " << path << '\n';
    return false;
  }
  std::cout << "Loaded mesh: " << path << "  vertices=" << cloud.size()
            << "  triangles=" << triangles.size() << '\n';
  return true;
}
}  // namespace tpp
