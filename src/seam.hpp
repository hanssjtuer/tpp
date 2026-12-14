// Mesh cross bands: different-label edge endpoints seed a pair-specific band. Multi-source
// Dijkstra expands it along actual triangle edges up to a physical distance, restricted to the
// pair's two labels. The expanded band is split by mesh connectivity before downstream walking.
// Nearby sheets without connecting mesh edges cannot create a boundary or join two components.
//
// Used by band_regions to export the seed fitting surface.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "mesh_io.hpp"

namespace tpp
{
// One connected component of the expanded strip between patches (A,B).
struct SeamBand
{
  std::size_t id = 0;                   // global ID, retained when consumers sort for display
  std::pair<int, int> pair;
  std::size_t component = 0;            // component within the pair, ordered by minimum vertex index
  std::vector<int> points;               // cloud indices that form the band
  std::vector<std::pair<int, int>> boundary_edges;  // unique different-label mesh edges
  Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
  double extent = 0.0;                   // box diagonal, a rough band size
};

inline std::vector<SeamBand> findCrossBands(
    const pcl::PointCloud<pcl::PointNormal>::Ptr& cloud,
    const std::vector<int>& labels,
    const MeshTriangles& triangles,
    double radius = 0.005,
    int min_points = 4)
{
  if (labels.size() != cloud->size() || !std::isfinite(radius) || radius < 0.0)
    throw std::invalid_argument("Mesh bands require one label per vertex and a finite, nonnegative radius");
  for (int label : labels)
    if (label < 0)
      throw std::invalid_argument("Mesh bands require fully assigned labels");

  // Undirected graph of actual mesh edges, deduplicated where triangles share an edge.
  std::vector<std::vector<int>> adjacency(cloud->size());
  for (const auto& tri : triangles)
  {
    for (int vertex : tri)
      if (vertex < 0 || static_cast<std::size_t>(vertex) >= cloud->size())
        throw std::invalid_argument("Mesh triangle vertex index out of range");
    for (int e = 0; e < 3; ++e)
    {
      const int a = tri[e], b = tri[(e + 1) % 3];
      if (a != b)
      {
        adjacency[a].push_back(b);
        adjacency[b].push_back(a);
      }
    }
  }
  for (auto& neighbours : adjacency)
  {
    std::sort(neighbours.begin(), neighbours.end());
    neighbours.erase(std::unique(neighbours.begin(), neighbours.end()), neighbours.end());
  }

  // A pair exists only if a mesh edge directly connects its two labels. No pair combinations
  // are inferred from a neighbourhood containing a third label.
  std::map<std::pair<int, int>, SeamBand> bands;
  for (std::size_t i = 0; i < cloud->size(); ++i)
    for (int j : adjacency[i])
      if (i < static_cast<std::size_t>(j) && labels[i] != labels[j])
        bands[{std::min(labels[i], labels[j]), std::max(labels[i], labels[j])}]
            .boundary_edges.emplace_back(static_cast<int>(i), j);

  std::vector<SeamBand> out;
  // Reuse distances, clearing only the touched vertices between pairs.
  const double infinity = std::numeric_limits<double>::infinity();
  std::vector<double> distance(cloud->size(), infinity);
  std::vector<int> component_of(cloud->size(), -1);
  for (auto& entry : bands)
  {
    auto& band = entry.second;
    band.pair = entry.first;
    using Node = std::pair<double, int>;
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> queue;
    const auto seed = [&](int vertex) {
      if (distance[vertex] == infinity)
      {
        distance[vertex] = 0.0;
        band.points.push_back(vertex);
        queue.emplace(0.0, vertex);
      }
    };
    for (const auto& edge : band.boundary_edges)
    {
      seed(edge.first);
      seed(edge.second);
    }
    while (!queue.empty())
    {
      const auto [dist, vertex] = queue.top();
      queue.pop();
      if (dist > distance[vertex])
        continue;
      // A zero radius means boundary endpoints only, even for coincident connected vertices.
      if (radius == 0.0)
        continue;
      for (int neighbour : adjacency[vertex])
      {
        if (labels[neighbour] != band.pair.first && labels[neighbour] != band.pair.second)
          continue;
        const double length = (cloud->points[vertex].getVector3fMap().cast<double>() -
                               cloud->points[neighbour].getVector3fMap().cast<double>()).norm();
        const double candidate = dist + length;
        if (candidate <= radius && candidate < distance[neighbour])
        {
          if (distance[neighbour] == infinity)
            band.points.push_back(neighbour);
          distance[neighbour] = candidate;
          queue.emplace(candidate, neighbour);
        }
      }
    }
    std::sort(band.points.begin(), band.points.end());

    // Connected components of the graph INDUCED by this pair's expanded band. Paths through
    // vertices outside the band must not join otherwise separate junctions on the same mesh.
    std::vector<SeamBand> components;
    for (int root : band.points)
    {
      if (component_of[root] >= 0)
        continue;
      const int ci = static_cast<int>(components.size());
      components.emplace_back();
      auto& part = components.back();
      part.pair = band.pair;
      part.component = static_cast<std::size_t>(ci);
      part.points.push_back(root);
      component_of[root] = ci;
      for (std::size_t head = 0; head < part.points.size(); ++head)
        for (int neighbour : adjacency[part.points[head]])
          if (distance[neighbour] != infinity && component_of[neighbour] < 0)
          {
            component_of[neighbour] = ci;
            part.points.push_back(neighbour);
          }
    }
    for (const auto& edge : band.boundary_edges)
      components[component_of[edge.first]].boundary_edges.push_back(edge);
    for (int vertex : band.points)
    {
      distance[vertex] = infinity;
      component_of[vertex] = -1;
    }
    for (auto& part : components)
    {
      // Filter components individually: separated tiny fragments must not pool their sizes.
      if (static_cast<int>(part.points.size()) < min_points)
        continue;
      std::sort(part.points.begin(), part.points.end());
      Eigen::Vector3d mn = Eigen::Vector3d::Constant(std::numeric_limits<double>::max());
      Eigen::Vector3d mx = Eigen::Vector3d::Constant(std::numeric_limits<double>::lowest());
      Eigen::Vector3d sum = Eigen::Vector3d::Zero();
      for (int p : part.points)
      {
        const Eigen::Vector3d q(cloud->points[p].x, cloud->points[p].y, cloud->points[p].z);
        sum += q;
        mn = mn.cwiseMin(q);
        mx = mx.cwiseMax(q);
      }
      part.centroid = sum / static_cast<double>(part.points.size());
      part.extent = (mx - mn).norm();
      part.id = out.size();
      out.push_back(std::move(part));
    }
  }
  return out;
}

}  // namespace tpp
