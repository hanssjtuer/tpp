// Shared helpers for the patch-segmentation pipeline.
//
// Everything here is a thin binding around the official PCL implementation:
//   - environment-variable parsing for the tunable parameters,
//   - one single call site for pcl::RegionGrowing (Rabbani et al., 2006).
// No segmentation algorithm is implemented in this file.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <vector>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/region_growing.h>

namespace tpp
{
inline double env_d(const char* name, double def)
{
  const char* v = std::getenv(name);
  return v ? std::atof(v) : def;
}

inline int env_i(const char* name, int def)
{
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : def;
}

inline pcl::uindex_t env_u(const char* name, pcl::uindex_t def)
{
  const char* v = std::getenv(name);
  return v ? static_cast<pcl::uindex_t>(std::strtoul(v, nullptr, 10)) : def;
}

// Turn PCL clusters into one label per vertex (-1 = unassigned).
inline std::vector<int> buildLabels(const std::vector<pcl::PointIndices>& clusters, std::size_t n)
{
  std::vector<int> labels(n, -1);
  for (std::size_t c = 0; c < clusters.size(); ++c)
    for (int idx : clusters[c].indices)
      labels[idx] = static_cast<int>(c);
  return labels;
}

// Run the official pcl::RegionGrowing for one smoothness threshold and return the clusters.
// This is the only place the segmentation parameters are bound; every program in the pipeline
// goes through it.
inline std::vector<pcl::PointIndices> runRegionGrowing(const pcl::PointCloud<pcl::PointNormal>::Ptr& cloud,
                                                       const pcl::PointCloud<pcl::Normal>::Ptr& normals,
                                                       const pcl::search::KdTree<pcl::PointNormal>::Ptr& tree,
                                                       int neighbor_k,
                                                       double smoothness_deg,
                                                       double curvature_threshold,
                                                       int min_cluster_size,
                                                       pcl::uindex_t max_cluster_size,
                                                       pcl::PointCloud<pcl::PointXYZRGB>::Ptr* colored_out = nullptr)
{
  pcl::RegionGrowing<pcl::PointNormal, pcl::Normal> rg;
  rg.setMinClusterSize(min_cluster_size);
  rg.setMaxClusterSize(max_cluster_size);
  rg.setSearchMethod(tree);
  rg.setNumberOfNeighbours(neighbor_k);
  rg.setInputCloud(cloud);
  rg.setInputNormals(normals);
  rg.setSmoothnessThreshold(static_cast<float>(smoothness_deg / 180.0 * M_PI));
  rg.setCurvatureThreshold(static_cast<float>(curvature_threshold));

  std::vector<pcl::PointIndices> clusters;
  rg.extract(clusters);
  if (colored_out)
    *colored_out = rg.getColoredCloud();
  return clusters;
}
}  // namespace tpp
