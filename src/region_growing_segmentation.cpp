// Surface patch segmentation with the official PCL region growing algorithm.
//
// This program does NOT implement any segmentation algorithm itself. It only:
//   1. loads a point cloud WITH normals (.pcd or .ply),
//   2. runs pcl::RegionGrowing (Rabbani et al., 2006) to split the cloud into smooth patches,
//   3. prints statistics and writes a colored point cloud (one color per patch).
//
// Normals vs. curvature:
//   - The normals are read from the input file and used as-is for the smoothness test; they
//     are NOT replaced by estimated ones.
//   - pcl::RegionGrowing also uses a per-point curvature for its seed test. A PLY file
//     normally carries no curvature, so when the file does not provide one, the curvature is
//     estimated with pcl::NormalEstimation while the file normals are kept (only the curvature
//     is taken from the estimator).
//
// Note: the PCL PLY reader only supports 32-bit float coordinates. A PLY file written with
// double coordinates (e.g. by Open3D) is loaded as all zeros, which yields 0 clusters. Convert
// such files to .pcd (float32) first, keeping the normals, e.g. with Open3D:
//   o3d.io.write_point_cloud("part.pcd", o3d.io.read_point_cloud("part.ply"))
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <pcl/common/common.h>
#include <pcl/common/point_tests.h>
#include <pcl/console/time.h>
#include <pcl/features/normal_3d.h>
#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/region_growing.h>

namespace
{
double env_d(const char* name, double def)
{
  const char* v = std::getenv(name);
  return v ? std::atof(v) : def;
}

int env_i(const char* name, int def)
{
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : def;
}

// Run the official pcl::RegionGrowing for one smoothness threshold and return the clusters.
// This is the only place the segmentation parameters are bound; both the single run and the
// smoothness sweep go through it.
std::vector<pcl::PointIndices> runRegionGrowing(const pcl::PointCloud<pcl::PointNormal>::Ptr& cloud,
                                                const pcl::PointCloud<pcl::Normal>::Ptr& normals,
                                                const pcl::search::KdTree<pcl::PointNormal>::Ptr& tree,
                                                int neighbor_k,
                                                double smoothness_deg,
                                                double curvature_threshold,
                                                int min_cluster_size,
                                                int max_cluster_size,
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
}  // namespace

int main(int argc, char** argv)
{
  const std::string in_path =
      (argc > 1) ? argv[1]
                 : "/home/matrix/SingTrixAI/bbairobot/build/scandata-evaluation/part/part-original-base.ply";
  const std::string out_path = (argc > 2) ? argv[2] : "/home/matrix/SingTrixAI/tpp/output/segmented.ply";

  // Parameters (overridable through environment variables).
  const int neighbor_k = env_i("NEIGHBOR_K", 30);
  const double smoothness_deg = env_d("SMOOTH_DEG", 5.0);
  const double curvature_threshold = env_d("CURV_THRESH", 0.05);
  const int min_cluster_size = env_i("MIN_CLUSTER", 100);
  const int max_cluster_size = env_i("MAX_CLUSTER", 1000000);

  // 1) Load the point cloud WITH normals (.pcd or .ply). Normals are read, not estimated.
  pcl::PointCloud<pcl::PointNormal>::Ptr cloud(new pcl::PointCloud<pcl::PointNormal>);
  const bool is_pcd = in_path.size() > 4 && in_path.compare(in_path.size() - 4, 4, ".pcd") == 0;
  const int rcode = is_pcd ? pcl::io::loadPCDFile<pcl::PointNormal>(in_path, *cloud)
                           : pcl::io::loadPLYFile<pcl::PointNormal>(in_path, *cloud);
  if (rcode < 0 || cloud->empty())
  {
    std::cerr << "Failed to load point cloud: " << in_path << std::endl;
    return 1;
  }
  std::cout << "Loaded point cloud: " << in_path << "  points=" << cloud->size() << std::endl;

  // Debug: first point, bounding box and non-finite count.
  {
    pcl::PointNormal lo, hi;
    pcl::getMinMax3D(*cloud, lo, hi);
    int nan_cnt = 0;
    for (const auto& p : cloud->points)
      if (!pcl::isFinite(p))
        ++nan_cnt;
    std::cout << "First point: (" << cloud->points[0].x << ", " << cloud->points[0].y << ", "
              << cloud->points[0].z << ")" << std::endl;
    std::cout << "First normal: (" << cloud->points[0].normal_x << ", " << cloud->points[0].normal_y << ", "
              << cloud->points[0].normal_z << ")" << std::endl;
    std::cout << "Bounding box: [" << lo.x << "," << lo.y << "," << lo.z << "] - [" << hi.x << "," << hi.y << ","
              << hi.z << "]" << std::endl;
    std::cout << "Non-finite points=" << nan_cnt << std::endl;
    if (hi.x <= lo.x && hi.y <= lo.y && hi.z <= lo.z)
      std::cerr << "Warning: degenerate bounding box (all coordinates are zero). The PLY file probably uses "
                   "double coordinates, which the PCL PLY reader does not support. Convert it to .pcd first.\n";
  }
  if (std::getenv("EARLY_EXIT"))
    return 0;

  // Split the loaded normals out, and check that the file actually carried usable normals
  // and whether it carried any curvature.
  pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);
  normals->resize(cloud->size());
  std::size_t bad_normals = 0;
  bool has_curvature = false;
  for (std::size_t i = 0; i < cloud->size(); ++i)
  {
    const pcl::PointNormal& sp = cloud->points[i];
    pcl::Normal& n = normals->points[i];
    n.normal_x = sp.normal_x;
    n.normal_y = sp.normal_y;
    n.normal_z = sp.normal_z;
    n.curvature = sp.curvature;
    const float sq = n.normal_x * n.normal_x + n.normal_y * n.normal_y + n.normal_z * n.normal_z;
    if (!pcl::isFinite(sp) || !std::isfinite(sq) || sq < 1e-12f)
      ++bad_normals;
    if (sp.curvature != 0.0f)
      has_curvature = true;
  }
  if (bad_normals > 0)
  {
    std::cerr << "Error: " << bad_normals << " point(s) have a missing/degenerate normal. The input must contain "
                 "normals (fields x, y, z, normal_x, normal_y, normal_z).\n";
    return 1;
  }

  pcl::search::KdTree<pcl::PointNormal>::Ptr tree(new pcl::search::KdTree<pcl::PointNormal>);

  // Curvature: use the file's value if present, otherwise estimate it with pcl::NormalEstimation
  // and keep only the curvature (the file normals are preserved).
  if (!has_curvature)
  {
    pcl::NormalEstimation<pcl::PointNormal, pcl::Normal> ne;
    ne.setInputCloud(cloud);
    ne.setSearchMethod(tree);
    ne.setKSearch(neighbor_k);
    pcl::PointCloud<pcl::Normal>::Ptr estimated(new pcl::PointCloud<pcl::Normal>);
    ne.compute(*estimated);
    for (std::size_t i = 0; i < normals->size(); ++i)
      normals->points[i].curvature = estimated->points[i].curvature;
  }
  std::cout << "Normals: from file.  curvature: " << (has_curvature ? "from file" : "estimated")
            << std::endl;

  // 2) Region growing segmentation with pcl::RegionGrowing.
  //
  // Optional smoothness sweep. It is OFF by default: only when the environment variable
  // SWEEP_SMOOTH is set does the program run the segmentation over a list of smoothness
  // thresholds and print a comparison table (instead of writing a single segmentation). This is
  // meant for picking a value by hand: the cluster count is stable over the range where the
  // threshold sits between the within-patch normal noise and the angle across a real boundary.
  //   SWEEP_SMOOTH=1                  -> built-in list around the default (2..30 deg)
  //   SWEEP_SMOOTH="3 4 5 6 7 8"      -> custom list (space or comma separated)
  if (const char* sweep_env = std::getenv("SWEEP_SMOOTH"))
  {
    std::vector<double> degrees;
    std::string text(sweep_env);
    std::replace(text.begin(), text.end(), ',', ' ');
    std::istringstream iss(text);
    double deg = 0.0;
    while (iss >> deg)
      degrees.push_back(deg);
    if (degrees.empty())
      degrees = {2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 20.0, 30.0};

    std::cout << "Smoothness sweep (curvature_threshold=" << curvature_threshold
              << " min_cluster=" << min_cluster_size << " neighbor_k=" << neighbor_k << ")" << std::endl;
    std::cout << std::setw(14) << "smooth(deg)" << std::setw(11) << "clusters" << std::setw(11) << "assigned"
              << std::setw(13) << "unassigned" << std::setw(11) << "largest" << std::endl;
    for (double d : degrees)
    {
      const std::vector<pcl::PointIndices> clusters =
          runRegionGrowing(cloud, normals, tree, neighbor_k, d, curvature_threshold, min_cluster_size, max_cluster_size);
      std::size_t assigned = 0, largest = 0;
      for (const auto& c : clusters)
      {
        assigned += c.indices.size();
        largest = std::max(largest, c.indices.size());
      }
      std::cout << std::setw(14) << d << std::setw(11) << clusters.size() << std::setw(11) << assigned
                << std::setw(13) << (cloud->size() - assigned) << std::setw(11) << largest
                << (d == smoothness_deg ? "  <- default" : "") << std::endl;
    }
    return 0;
  }

  pcl::console::TicToc tt;
  tt.tic();
  pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored;
  const std::vector<pcl::PointIndices> clusters = runRegionGrowing(
      cloud, normals, tree, neighbor_k, smoothness_deg, curvature_threshold, min_cluster_size, max_cluster_size, &colored);
  std::cout << "Region growing done, time " << tt.toc() << " ms" << std::endl;

  // 3) Statistics.
  std::size_t assigned = 0;
  for (const auto& c : clusters)
    assigned += c.indices.size();
  std::cout << "Parameters: neighbor_k=" << neighbor_k << " smoothness=" << smoothness_deg
            << "deg curvature_threshold=" << curvature_threshold << " min_cluster=" << min_cluster_size
            << std::endl;
  std::cout << "clusters=" << clusters.size() << "  assigned=" << assigned
            << "  unassigned=" << (cloud->size() - assigned) << std::endl;

  std::vector<std::size_t> sizes;
  sizes.reserve(clusters.size());
  for (const auto& c : clusters)
    sizes.push_back(c.indices.size());
  std::sort(sizes.rbegin(), sizes.rend());
  std::cout << "Largest 10 clusters: ";
  for (std::size_t i = 0; i < sizes.size() && i < 10; ++i)
    std::cout << sizes[i] << (i + 1 < sizes.size() && i + 1 < 10 ? " " : "");
  std::cout << std::endl;

  // 4) Write the colored point cloud (one color per patch).
  if (colored && !colored->empty())
  {
    pcl::io::savePLYFileBinary(out_path, *colored);
    std::cout << "Saved colored segmentation: " << out_path << std::endl;
  }
  return 0;
}
