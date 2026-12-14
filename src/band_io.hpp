#pragma once
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include "pipeline_csv.hpp"
#include "mesh_io.hpp"
#include "segmentation_labels.hpp"

namespace tpp
{
inline std::string manifestField(const std::string& text, const std::string& key)
{
  std::size_t p = text.find('"' + key + '"');
  if (p == std::string::npos) throw std::runtime_error("Missing manifest field: " + key);
  p = text.find(':', p + key.size() + 2);
  if (p == std::string::npos) throw std::runtime_error("Invalid manifest");
  do { ++p; } while (p < text.size() && std::isspace(static_cast<unsigned char>(text[p])));
  if (p == text.size()) throw std::runtime_error("Invalid manifest");
  if (text[p] == '"') {
    std::istringstream value(text.substr(p));
    std::string result;
    if (!(value >> std::quoted(result))) throw std::runtime_error("Invalid manifest string");
    return result;
  }
  const auto end = text.find_first_of(",}\r\n \t", p);
  return text.substr(p, end - p);
}

inline void validateBandManifest(const std::filesystem::path& path, const std::string& model,
                                const pcl::PointCloud<pcl::PointNormal>& cloud,
                                const MeshTriangles& triangles)
{
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("Cannot read " + path.string());
  std::stringstream buffer; buffer << stream.rdbuf();
  const auto text = buffer.str();
  if (std::filesystem::weakly_canonical(manifestField(text, "model")) !=
      std::filesystem::weakly_canonical(model) ||
      std::stoull(manifestField(text, "vertex_count")) != cloud.size() ||
      std::stoull(manifestField(text, "triangle_count")) != triangles.size() ||
      manifestField(text, "fingerprint") != std::to_string(cloudFingerprint(cloud)))
    throw std::runtime_error("Band manifest does not match source mesh");
}

}  // namespace tpp
