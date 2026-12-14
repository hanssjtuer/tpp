// Persist final per-vertex labels once; downstream stages never run segmentation.
#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace tpp
{
inline std::string defaultLabelsPath()
{
  return "/home/matrix/SingTrixAI/tpp/output/segmented.labels";
}

inline std::string labelsPathFor(const std::string& colored_path)
{
  auto path = std::filesystem::path(colored_path);
  path.replace_extension(".labels");
  return path.string();
}

// FNV-1a over ordered float32 positions and normals, excluding padding and curvature. PCD and
// float64 PLY exports of the same vertices have the same identity after the shared conversion.
inline std::uint64_t cloudFingerprint(const pcl::PointCloud<pcl::PointNormal>& cloud)
{
  std::uint64_t hash = 14695981039346656037ULL;
  for (const auto& p : cloud.points)
    for (float value : {p.x, p.y, p.z, p.normal_x, p.normal_y, p.normal_z})
    {
      if (value == 0.0f)
        value = 0.0f;  // canonicalise negative zero
      std::uint32_t bits;
      std::memcpy(&bits, &value, sizeof(bits));
      for (int shift = 0; shift < 32; shift += 8)
      {
        hash ^= (bits >> shift) & 0xff;
        hash *= 1099511628211ULL;
      }
    }
  return hash;
}

// Text format: magic/version, point count/cluster count/vertex fingerprint, then one label per
// vertex. Diagnostic segmentations may contain -1; pipeline consumers require complete labels.
inline bool saveSegmentationLabels(const std::string& path,
                                    const pcl::PointCloud<pcl::PointNormal>& cloud,
                                    const std::vector<int>& labels, int clusters)
{
  if (labels.size() != cloud.size() || clusters <= 0)
    return false;
  for (int label : labels)
    if (label < -1 || label >= clusters)
      return false;
  // Publish only a complete file, so an interrupted write cannot leave partial labels behind.
  const std::string tmp = path + ".tmp";
  std::ofstream out(tmp);
  out << "TPP_LABELS 1\n" << labels.size() << ' ' << clusters << ' '
      << cloudFingerprint(cloud) << '\n';
  for (int label : labels)
    out << label << '\n';
  out.close();
  if (!out)
  {
    std::cerr << "Cannot write labels: " << path << '\n';
    std::error_code ignored;
    std::filesystem::remove(tmp, ignored);
    return false;
  }
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (ec)
  {
    std::cerr << "Cannot publish labels: " << path << ": " << ec.message() << '\n';
    std::error_code ignored;
    std::filesystem::remove(tmp, ignored);
    return false;
  }
  std::cout << "Saved segmentation labels: " << path << '\n';
  return true;
}

inline bool loadSegmentationLabels(const std::string& path,
                                    const pcl::PointCloud<pcl::PointNormal>& cloud,
                                    std::vector<int>& labels)
{
  const auto fail = [&](const std::string& reason) {
    std::cerr << "Cannot use segmentation labels " << path << ": " << reason
              << ". Run region_growing_segmentation on this model with REASSIGN=1 "
                 "REASSIGN_CONF=0 first, then pass its .labels file.\n";
    return false;
  };
  std::ifstream in(path);
  if (!in)
    return fail("file not found");
  std::string magic;
  int version = 0, clusters = 0;
  std::size_t count = 0;
  std::uint64_t fingerprint = 0;
  if (!(in >> magic >> version >> count >> clusters >> fingerprint) ||
      magic != "TPP_LABELS" || version != 1 || clusters <= 0 ||
      static_cast<std::size_t>(clusters) > count)
    return fail("invalid header");
  if (count != cloud.size() || fingerprint != cloudFingerprint(cloud))
    return fail("model vertices, normals or point order do not match");
  std::vector<int> loaded(count);
  for (std::size_t i = 0; i < count; ++i)
  {
    if (!(in >> loaded[i]))
      return fail("truncated or invalid label at point " + std::to_string(i));
    if (loaded[i] < 0 || loaded[i] >= clusters)
      return fail("unassigned or out-of-range label at point " + std::to_string(i));
  }
  in >> std::ws;
  if (!in.eof())
    return fail("unexpected trailing data");
  labels.swap(loaded);
  std::cout << "Loaded segmentation labels: " << path << "  points=" << count
            << "  clusters=" << clusters << "  unassigned=0\n";
  return true;
}
}  // namespace tpp
