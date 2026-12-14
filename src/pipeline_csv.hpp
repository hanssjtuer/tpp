#pragma once
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <Eigen/Core>

namespace tpp
{
// Pipeline-generated CSV has no quoted fields. Preserve headers when extending section rows.
struct CsvTable
{
  std::ifstream file;
  std::map<std::string, std::size_t> columns;
  std::vector<std::string> names, row;
  std::string path;
  explicit CsvTable(const std::string& name) : file(name), path(name)
  {
    if (!file || !next()) throw std::runtime_error("Cannot read " + name);
    names = row;
    for (std::size_t i = 0; i < row.size(); ++i)
      if (!columns.emplace(row[i], i).second) throw std::runtime_error("Duplicate column in " + name);
  }
  bool next()
  {
    std::string line;
    if (!std::getline(file, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    row.clear(); std::stringstream stream(line);
    for (std::string value; std::getline(stream, value, ',');) row.push_back(value);
    if (!columns.empty() && row.size() != columns.size()) throw std::runtime_error("Bad row in " + path);
    return true;
  }
  const std::string& get(const std::string& name) const { return row.at(columns.at(name)); }
  double number(const std::string& name) const
  {
    const auto& value = get(name); std::size_t used = 0;
    const double x = std::stod(value, &used);
    if (!std::isfinite(x) || used != value.size()) throw std::runtime_error("Bad number in " + path);
    return x;
  }
  int integer(const std::string& name) const
  {
    const double n = number(name);
    if (n < 0 || n > std::numeric_limits<int>::max() || std::floor(n) != n)
      throw std::runtime_error("Bad index in " + path);
    return static_cast<int>(n);
  }
  std::tuple<int, int, int> key() const { return {integer("band"), integer("curve"), integer("station")}; }
  Eigen::Vector3d xyz(const std::string& suffix = "") const
  { return Eigen::Vector3d(number("x" + suffix), number("y" + suffix), number("z" + suffix)); }
};
}  // namespace tpp
