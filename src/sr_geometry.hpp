#pragma once
// Shared surface-ribbon (SR) geometry for the C++ cross-section pipeline: interface endcap
// support, intrinsic strip coordinates, joint normal-transition fitting and selection, contour
// crossing, corridor tracking, anchors and station sampling. Every helper mirrors the reference
// Python semantics; the only documented replacement is the local cubic tangent (see directionAt).
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include "mesh_io.hpp"
#include "pipeline_csv.hpp"

namespace tpp::sr
{
using tpp::MeshTriangles;

// Reference constants (metres) shared with the Python stage.
inline constexpr double kEndRadiusM = .010;
inline constexpr double kDisplayStep = .0006;
inline constexpr int kScreenIterations = 30;
inline constexpr int kFullIterations = 90;
inline constexpr double kScreenMargin = 0.0;
inline constexpr double kDefaultBoundRadiusM = .010;

// ---------------------------------------------------------------------------------------------
// Ordered JSON output for fitted models, support reports and run summaries.
struct Json
{
  enum class Kind { Null, Bool, Integer, Number, String, Array, Object } kind = Kind::Null;
  bool boolean = false;
  long long integer_value = 0;
  double number = 0.0;
  std::string text;
  std::vector<Json> items;
  std::vector<std::pair<std::string, Json>> fields;


};

inline Json jsonBool(bool value)
{
  Json json;
  json.kind = Json::Kind::Bool;
  json.boolean = value;
  return json;
}
inline Json jsonInt(long long value)
{
  Json json;
  json.kind = Json::Kind::Integer;
  json.integer_value = value;
  return json;
}
inline Json jsonNumber(double value)
{
  Json json;
  json.kind = Json::Kind::Number;
  json.number = value;
  return json;
}
inline Json jsonString(std::string value)
{
  Json json;
  json.kind = Json::Kind::String;
  json.text = std::move(value);
  return json;
}
inline Json jsonArray()
{
  Json json;
  json.kind = Json::Kind::Array;
  return json;
}
inline Json jsonObject()
{
  Json json;
  json.kind = Json::Kind::Object;
  return json;
}
inline Json jsonNumbers(const std::vector<double>& values)
{
  Json json = jsonArray();
  json.items.reserve(values.size());
  for (double value : values) json.items.push_back(jsonNumber(value));
  return json;
}
inline Json& addField(Json& object, const std::string& key, Json value)
{
  object.fields.emplace_back(key, std::move(value));
  return object;
}

inline std::string jsonQuote(const std::string& value)
{
  std::string out = "\"";
  for (unsigned char c : value)
  {
    switch (c)
    {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20)
        {
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
          out += buffer;
        }
        else
        {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out += '"';
  return out;
}

inline void dumpJson(const Json& value, std::ostream& out, int width = 2, int level = 0)
{
  const std::string pad(static_cast<std::size_t>(width * level), ' ');
  const std::string child(static_cast<std::size_t>(width * (level + 1)), ' ');
  switch (value.kind)
  {
    case Json::Kind::Null: out << "null"; return;
    case Json::Kind::Bool: out << (value.boolean ? "true" : "false"); return;
    case Json::Kind::Integer: out << value.integer_value; return;
    case Json::Kind::Number:
      if (!std::isfinite(value.number)) throw std::runtime_error("Non-finite JSON number");
      out << std::setprecision(17) << value.number;
      return;
    case Json::Kind::String: out << jsonQuote(value.text); return;
    case Json::Kind::Array:
      if (value.items.empty())
      {
        out << "[]";
        return;
      }
      out << "[\n";
      for (std::size_t i = 0; i < value.items.size(); ++i)
      {
        out << child;
        dumpJson(value.items[i], out, width, level + 1);
        out << (i + 1 == value.items.size() ? "\n" : ",\n");
      }
      out << pad << ']';
      return;
    case Json::Kind::Object:
      if (value.fields.empty())
      {
        out << "{}";
        return;
      }
      out << "{\n";
      for (std::size_t i = 0; i < value.fields.size(); ++i)
      {
        out << child << jsonQuote(value.fields[i].first) << ": ";
        dumpJson(value.fields[i].second, out, width, level + 1);
        out << (i + 1 == value.fields.size() ? "\n" : ",\n");
      }
      out << pad << '}';
      return;
  }
}

// Raw token of one top-level manifest field; integer fingerprints exceed double precision.
inline std::string manifestField(const std::string& text, const std::string& key)
{
  const std::string tagged = "\"" + key + "\"";
  std::size_t position = text.find(tagged);
  if (position == std::string::npos) return {};
  position = text.find(':', position + tagged.size());
  if (position == std::string::npos) return {};
  ++position;
  while (position < text.size() && std::isspace(static_cast<unsigned char>(text[position]))) ++position;
  if (position >= text.size()) return {};
  if (text[position] == '"')
  {
    const std::size_t start = ++position;
    while (position < text.size() && text[position] != '"') ++position;
    return text.substr(start, position - start);
  }
  const std::size_t start = position;
  while (position < text.size() && text[position] != ',' && text[position] != '}' &&
         !std::isspace(static_cast<unsigned char>(text[position])))
    ++position;
  return text.substr(start, position - start);
}

// ---------------------------------------------------------------------------------------------
// Jointly fitted and selected normal-transition model.
struct Model
{
  int band = 0;
  int component = 0;
  std::string family;
  int basis = 1;
  int smooth_degree = 0;
  std::vector<double> parameters;
  std::vector<double> coefficients;
  double score = 0.0;
  double rss = 0.0;
  int parameter_count = 0;
  double effective_faces = 0.0;
  double resolution = 0.0;
  bool optimizer_success = false;
  double smooth_score = 0.0;
  double fold_score = 0.0;
};

// Clamped B-spline basis identical to the fitting stage's basis(s, k).
inline std::vector<double> bsplineBasis(double s, int k)
{
  s = std::clamp(s, 0.0, 1.0);
  std::vector<double> basis(static_cast<std::size_t>(k), 0.0);
  if (k == 1)
  {
    basis[0] = 1.0;
    return basis;
  }
  const int degree = std::min(3, k - 1);
  std::vector<double> knots;
  knots.reserve(static_cast<std::size_t>(k + degree + 1));
  for (int i = 0; i <= degree; ++i) knots.push_back(0.0);
  const int internal = k - degree - 1;
  for (int i = 1; i <= internal; ++i)
    knots.push_back(static_cast<double>(i) / static_cast<double>(internal + 1));
  for (int i = 0; i <= degree; ++i) knots.push_back(1.0);
  const int count = k + degree;
  std::vector<double> values(static_cast<std::size_t>(count), 0.0);
  for (int i = 0; i < count; ++i)
  {
    const double low = knots[static_cast<std::size_t>(i)], high = knots[static_cast<std::size_t>(i + 1)];
    values[static_cast<std::size_t>(i)] =
      (i == count - 1) ? (s >= low && s <= high) : (s >= low && s < high);
  }
  for (int step = 1; step <= degree; ++step)
  {
    std::vector<double> next(static_cast<std::size_t>(count - step), 0.0);
    for (std::size_t i = 0; i < next.size(); ++i)
    {
      const double left = (knots[i + static_cast<std::size_t>(step)] - knots[i] > 0)
        ? (s - knots[i]) / (knots[i + static_cast<std::size_t>(step)] - knots[i]) * values[i]
        : 0.0;
      const double right = (knots[i + static_cast<std::size_t>(step) + 1] - knots[i + 1] > 0)
        ? (knots[i + static_cast<std::size_t>(step) + 1] - s) /
            (knots[i + static_cast<std::size_t>(step) + 1] - knots[i + 1]) * values[i + 1]
        : 0.0;
      next[i] = left + right;
    }
    values.swap(next);
  }
  for (int i = 0; i < k; ++i) basis[static_cast<std::size_t>(i)] = values[static_cast<std::size_t>(i)];
  return basis;
}

inline double expit(double value) { return 1.0 / (1.0 + std::exp(-value)); }
inline double logit(double value) { return std::log(value / (1.0 - value)); }

// Saved transition centre r=c(s); the width parameter of the round family only shifts it.
inline double centerAt(const Model& model, double s)
{
  const auto basis = bsplineBasis(s, model.basis);
  double logit_value = 0.0;
  for (int i = 0; i < model.basis; ++i)
    logit_value += basis[static_cast<std::size_t>(i)] * model.parameters[static_cast<std::size_t>(i)];
  double center = expit(logit_value);
  if (model.family == "round")
  {
    const double width = expit(model.parameters.back());
    center = width / 2 + (1 - width) * center;
  }
  return center;
}

// The fit models each face normal n by its sign-free director (n n^T without its trace), as the
// 5 components used in fitJoint. The normal of a fitted director is its principal axis; the sign
// is lost by construction and must come from the mesh.
inline Eigen::Vector3d directorAxis(const double y[5])
{
  const double zz = (1 - std::sqrt(6.0) * y[1]) / 3;
  const double xx_plus_yy = 1 - zz, xx_minus_yy = std::sqrt(2.0) * y[0];
  Eigen::Matrix3d m;
  m(0, 0) = (xx_plus_yy + xx_minus_yy) / 2;
  m(1, 1) = (xx_plus_yy - xx_minus_yy) / 2;
  m(2, 2) = zz;
  m(0, 1) = m(1, 0) = y[2] / std::sqrt(2.0);
  m(0, 2) = m(2, 0) = y[3] / std::sqrt(2.0);
  m(1, 2) = m(2, 1) = y[4] / std::sqrt(2.0);
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(m);
  return solver.eigenvectors().col(2).normalized();
}

// Fitted normal axes of both sides of a sharp or round transition at longitudinal s in [0, 1]:
// side a is h = 0 (r below the centre), side b is h = 1. The h(1-h) term of the round family is
// zero on both sides. Returns false for a smooth model, which has no sides.
inline bool flankAxes(const Model& model, double s, Eigen::Vector3d& a, Eigen::Vector3d& b)
{
  const int features = model.family == "sharp" ? 2 : model.family == "round" ? 3 : 0;
  if (!features || model.coefficients.size() != static_cast<std::size_t>(model.basis * features * 5))
    return false;
  const auto basis = bsplineBasis(s, model.basis);
  double ya[5] = {0, 0, 0, 0, 0}, yb[5] = {0, 0, 0, 0, 0};
  for (int k = 0; k < model.basis; ++k)
    for (int c = 0; c < 5; ++c)
    {
      const double constant = model.coefficients[static_cast<std::size_t>((k * features) * 5 + c)];
      const double step = model.coefficients[static_cast<std::size_t>((k * features + 1) * 5 + c)];
      ya[c] += basis[static_cast<std::size_t>(k)] * constant;
      yb[c] += basis[static_cast<std::size_t>(k)] * (constant + step);
    }
  a = directorAxis(ya);
  b = directorAxis(yb);
  return a.allFinite() && b.allFinite();
}

// ---------------------------------------------------------------------------------------------
struct Edge
{
  int u = 0;
  int v = 0;
  std::vector<int> faces;
};

struct Strip
{
  std::vector<int> ids;
  std::vector<Eigen::Vector3d> p;
  std::vector<std::array<int, 3>> faces;
  std::vector<int> original;
  std::vector<int> labels;
  std::vector<Edge> edges;
  std::unordered_map<long long, int> edge_index;
  std::vector<std::vector<std::pair<int, int>>> adj;
  std::vector<std::vector<std::pair<int, double>>> graph;
  std::vector<double> s;
  double span = 0.0;
  std::vector<double> face_min;
  std::vector<double> face_max;
  std::unordered_map<int, int> face_local;
  std::vector<char> active;
  std::vector<Eigen::Vector3d> normals;
  std::vector<double> area;
};

inline long long edgeKey(int a, int b)
{
  if (a > b) std::swap(a, b);
  return (static_cast<long long>(a) << 32) | static_cast<unsigned int>(b);
}

inline Strip buildStrip(const pcl::PointCloud<pcl::PointNormal>& cloud,
                        const MeshTriangles& triangles, const std::vector<int>& labels,
                        const std::map<int, int>& roles, const std::vector<int>& global_faces)
{
  Strip strip;
  std::vector<char> used(cloud.size(), 0);
  for (int face : global_faces)
    for (int vertex : triangles[static_cast<std::size_t>(face)])
      used[static_cast<std::size_t>(vertex)] = 1;
  for (std::size_t v = 0; v < used.size(); ++v)
    if (used[v]) strip.ids.push_back(static_cast<int>(v));
  std::unordered_map<int, int> inverse;
  inverse.reserve(strip.ids.size() * 2);
  for (std::size_t i = 0; i < strip.ids.size(); ++i) inverse.emplace(strip.ids[i], static_cast<int>(i));
  strip.p.reserve(strip.ids.size());
  strip.labels.reserve(strip.ids.size());
  for (int id : strip.ids)
  {
    const auto& point = cloud.points[static_cast<std::size_t>(id)];
    strip.p.emplace_back(static_cast<double>(point.x), static_cast<double>(point.y),
                         static_cast<double>(point.z));
    const auto role = roles.find(id);
    strip.labels.push_back(role == roles.end() ? labels[static_cast<std::size_t>(id)] : role->second);
  }
  strip.faces.reserve(global_faces.size());
  strip.original = global_faces;
  for (std::size_t f = 0; f < global_faces.size(); ++f)
  {
    const auto& triangle = triangles[static_cast<std::size_t>(global_faces[f])];
    strip.faces.push_back({inverse.at(triangle[0]), inverse.at(triangle[1]), inverse.at(triangle[2])});
    strip.face_local.emplace(global_faces[f], static_cast<int>(f));
  }
  // Insertion order matches the Python edge dictionary: faces ascending, edges rolled.
  for (std::size_t f = 0; f < strip.faces.size(); ++f)
    for (int k = 0; k < 3; ++k)
    {
      const int a = strip.faces[f][static_cast<std::size_t>(k)];
      const int b = strip.faces[f][static_cast<std::size_t>((k + 1) % 3)];
      const long long key = edgeKey(a, b);
      auto [it, inserted] = strip.edge_index.emplace(key, static_cast<int>(strip.edges.size()));
      if (inserted)
      {
        Edge edge;
        edge.u = std::min(a, b);
        edge.v = std::max(a, b);
        strip.edges.push_back(edge);
      }
      strip.edges[static_cast<std::size_t>(it->second)].faces.push_back(static_cast<int>(f));
    }
  strip.adj.resize(strip.faces.size());
  strip.graph.resize(strip.p.size());
  for (std::size_t e = 0; e < strip.edges.size(); ++e)
  {
    const Edge& edge = strip.edges[e];
    const double length = (strip.p[static_cast<std::size_t>(edge.u)] -
                           strip.p[static_cast<std::size_t>(edge.v)]).norm();
    strip.graph[static_cast<std::size_t>(edge.u)].emplace_back(edge.v, length);
    strip.graph[static_cast<std::size_t>(edge.v)].emplace_back(edge.u, length);
    if (edge.faces.size() == 2)
    {
      const int a = edge.faces[0], b = edge.faces[1];
      strip.adj[static_cast<std::size_t>(a)].emplace_back(b, static_cast<int>(e));
      strip.adj[static_cast<std::size_t>(b)].emplace_back(a, static_cast<int>(e));
    }
  }
  strip.active.assign(strip.p.size(), 0);
  for (const auto& face : strip.faces)
    for (int vertex : face) strip.active[static_cast<std::size_t>(vertex)] = 1;
  strip.face_min.resize(strip.faces.size());
  strip.face_max.resize(strip.faces.size());
  strip.normals.resize(strip.faces.size());
  strip.area.resize(strip.faces.size());
  for (std::size_t f = 0; f < strip.faces.size(); ++f)
  {
    const auto& triangle = strip.faces[f];
    const Eigen::Vector3d& a = strip.p[static_cast<std::size_t>(triangle[0])];
    const Eigen::Vector3d normal =
      (strip.p[static_cast<std::size_t>(triangle[1])] - a)
        .cross(strip.p[static_cast<std::size_t>(triangle[2])] - a);
    const double size = normal.norm();
    strip.normals[f] = size > 0 ? Eigen::Vector3d(normal / size) : Eigen::Vector3d::Zero();
    strip.area[f] = size / 2;
  }
  return strip;
}

inline std::vector<double> dijkstra(const Strip& strip, int source)
{
  const double infinity = std::numeric_limits<double>::infinity();
  std::vector<double> distance(strip.p.size(), infinity);
  using Item = std::pair<double, int>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
  distance[static_cast<std::size_t>(source)] = 0.0;
  queue.emplace(0.0, source);
  while (!queue.empty())
  {
    const auto [d, vertex] = queue.top();
    queue.pop();
    if (d > distance[static_cast<std::size_t>(vertex)]) continue;
    for (const auto& [next, length] : strip.graph[static_cast<std::size_t>(vertex)])
    {
      const double candidate = d + length;
      if (candidate < distance[static_cast<std::size_t>(next)])
      {
        distance[static_cast<std::size_t>(next)] = candidate;
        queue.emplace(candidate, next);
      }
    }
  }
  return distance;
}

// Intrinsic longitudinal coordinate s and the two-end graph distances, as in BandStrip.
inline void computeLongitudinal(Strip& strip)
{
  std::vector<int> active;
  for (std::size_t v = 0; v < strip.active.size(); ++v)
    if (strip.active[v]) active.push_back(static_cast<int>(v));
  if (active.empty()) throw std::runtime_error("empty_surface");
  const auto from_first = dijkstra(strip, active.front());
  for (int vertex : active)
    if (!std::isfinite(from_first[static_cast<std::size_t>(vertex)]))
      throw std::runtime_error("disconnected_surface");
  int first = active.front();
  for (int vertex : active)
    if (from_first[static_cast<std::size_t>(vertex)] > from_first[static_cast<std::size_t>(first)])
      first = vertex;
  const auto from_start = dijkstra(strip, first);
  int last = active.front();
  for (int vertex : active)
    if (from_start[static_cast<std::size_t>(vertex)] > from_start[static_cast<std::size_t>(last)])
      last = vertex;
  const auto from_end = dijkstra(strip, last);
  strip.span = from_start[static_cast<std::size_t>(last)];
  strip.s.assign(strip.p.size(), 0.0);
  for (std::size_t v = 0; v < strip.s.size(); ++v)
  {
    const double value = (from_start[v] - from_end[v] + strip.span) / 2;
    strip.s[v] = std::isfinite(value) ? value : 0.0;
  }
  for (std::size_t f = 0; f < strip.faces.size(); ++f)
  {
    strip.face_min[f] = std::min({strip.s[static_cast<std::size_t>(strip.faces[f][0])],
                                  strip.s[static_cast<std::size_t>(strip.faces[f][1])],
                                  strip.s[static_cast<std::size_t>(strip.faces[f][2])]});
    strip.face_max[f] = std::max({strip.s[static_cast<std::size_t>(strip.faces[f][0])],
                                  strip.s[static_cast<std::size_t>(strip.faces[f][1])],
                                  strip.s[static_cast<std::size_t>(strip.faces[f][2])]});
  }
}

// Harmonic transverse coordinate between the two labelled outer boundaries.
inline std::vector<double> harmonicTransverse(const Strip& strip, std::pair<int, int> pair)
{
  std::vector<char> boundary(strip.p.size(), 0);
  for (const auto& edge : strip.edges)
    if (edge.faces.size() == 1)
    {
      boundary[static_cast<std::size_t>(edge.u)] = 1;
      boundary[static_cast<std::size_t>(edge.v)] = 1;
    }
  std::vector<int> a, b;
  for (std::size_t v = 0; v < boundary.size(); ++v)
    if (boundary[v])
    {
      if (strip.labels[v] == pair.first) a.push_back(static_cast<int>(v));
      if (strip.labels[v] == pair.second) b.push_back(static_cast<int>(v));
    }
  if (a.empty() || b.empty()) throw std::runtime_error("missing_opposite_boundaries");
  std::vector<char> fixed(strip.p.size(), 0);
  for (int vertex : a) fixed[static_cast<std::size_t>(vertex)] = 1;
  for (int vertex : b) fixed[static_cast<std::size_t>(vertex)] = 1;
  std::vector<int> free_index(strip.p.size(), -1);
  std::vector<int> free_vertices;
  for (std::size_t v = 0; v < strip.p.size(); ++v)
    if (strip.active[v] && !fixed[v])
    {
      free_index[v] = static_cast<int>(free_vertices.size());
      free_vertices.push_back(static_cast<int>(v));
    }
  std::vector<char> on_b(strip.p.size(), 0);
  for (int vertex : b) on_b[static_cast<std::size_t>(vertex)] = 1;
  std::vector<double> r(strip.p.size(), 0.0);
  for (int vertex : b) r[static_cast<std::size_t>(vertex)] = 1.0;
  if (!free_vertices.empty())
  {
    const double epsilon = std::numeric_limits<double>::epsilon();
    std::vector<Eigen::Triplet<double>> triplets;
    std::vector<double> rhs(free_vertices.size(), 0.0);
    for (const auto& edge : strip.edges)
    {
      const double length = (strip.p[static_cast<std::size_t>(edge.u)] -
                             strip.p[static_cast<std::size_t>(edge.v)]).norm();
      const double weight = 1.0 / std::max(length, epsilon);
      const int fu = free_index[static_cast<std::size_t>(edge.u)];
      const int fv = free_index[static_cast<std::size_t>(edge.v)];
      if (fu >= 0)
      {
        triplets.emplace_back(fu, fu, weight);
        if (fv >= 0) triplets.emplace_back(fu, fv, -weight);
        if (on_b[static_cast<std::size_t>(edge.v)]) rhs[static_cast<std::size_t>(fu)] += weight;
      }
      if (fv >= 0)
      {
        triplets.emplace_back(fv, fv, weight);
        if (fu >= 0) triplets.emplace_back(fv, fu, -weight);
        if (on_b[static_cast<std::size_t>(edge.u)]) rhs[static_cast<std::size_t>(fv)] += weight;
      }
    }
    Eigen::SparseMatrix<double> matrix(static_cast<Eigen::Index>(free_vertices.size()),
                                       static_cast<Eigen::Index>(free_vertices.size()));
    matrix.setFromTriplets(triplets.begin(), triplets.end());
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
    solver.compute(matrix);
    if (solver.info() != Eigen::Success) throw std::runtime_error("invalid_harmonic_coordinates");
    const Eigen::VectorXd solution = solver.solve(
      Eigen::Map<const Eigen::VectorXd>(rhs.data(), static_cast<Eigen::Index>(rhs.size())));
    if (solver.info() != Eigen::Success) throw std::runtime_error("invalid_harmonic_coordinates");
    for (std::size_t i = 0; i < free_vertices.size(); ++i)
    {
      const double value = solution[static_cast<Eigen::Index>(i)];
      if (!std::isfinite(value)) throw std::runtime_error("invalid_harmonic_coordinates");
      r[static_cast<std::size_t>(free_vertices[i])] = std::clamp(value, 0.0, 1.0);
    }
  }
  return r;
}

// ---------------------------------------------------------------------------------------------
struct Row
{
  double level = 0.0;
  std::vector<Eigen::Vector3d> points;
  std::vector<int> faces;
  std::vector<double> arc;
};

// Scalar contours of s. The fitting/extraction stage passes (0, 1, false) exactly like Python's
// contours(level, min_length=0, min_segments=1, require_pair=False).
inline std::vector<Row> contours(const Strip& strip, double level, double min_length = .0025,
                                 int min_segments = 3, bool require_pair = true)
{
  for (double value : strip.s)
    if (value == level)
    {
      level = std::nextafter(level, std::numeric_limits<double>::infinity());
      break;
    }
  std::vector<Row> rows;
  std::map<std::pair<int, int>, std::vector<std::pair<std::pair<int, int>, int>>> links;
  std::map<std::pair<int, int>, Eigen::Vector3d> points;
  for (std::size_t f = 0; f < strip.faces.size(); ++f)
  {
    if (!(strip.face_min[f] < level && strip.face_max[f] > level)) continue;
    std::vector<std::pair<int, int>> hits;
    for (int k = 0; k < 3; ++k)
    {
      const int a = strip.faces[f][static_cast<std::size_t>(k)];
      const int b = strip.faces[f][static_cast<std::size_t>((k + 1) % 3)];
      if ((strip.s[static_cast<std::size_t>(a)] < level) ==
          (strip.s[static_cast<std::size_t>(b)] < level))
        continue;
      const std::pair<int, int> edge(std::min(a, b), std::max(a, b));
      const double sa = strip.s[static_cast<std::size_t>(a)], sb = strip.s[static_cast<std::size_t>(b)];
      points[edge] = strip.p[static_cast<std::size_t>(a)] +
                     (level - sa) / (sb - sa) *
                       (strip.p[static_cast<std::size_t>(b)] - strip.p[static_cast<std::size_t>(a)]);
      hits.push_back(edge);
    }
    if (hits.size() == 2)
    {
      links[hits[0]].emplace_back(hits[1], static_cast<int>(f));
      links[hits[1]].emplace_back(hits[0], static_cast<int>(f));
    }
  }
  std::map<std::pair<int, int>, char> seen;
  for (const auto& entry : links)
  {
    if (seen[entry.first]) continue;
    std::vector<std::pair<int, int>> queue{entry.first};
    seen[entry.first] = 1;
    for (std::size_t q = 0; q < queue.size(); ++q)
      for (const auto& [next, face] : links.at(queue[q]))
        if (!seen[next])
        {
          seen[next] = 1;
          queue.push_back(next);
        }
    std::vector<std::pair<int, int>> ends;
    bool valid = true;
    for (const auto& node : queue)
    {
      const auto degree = links.at(node).size();
      if (degree == 1) ends.push_back(node);
      if (degree > 2) valid = false;
    }
    if (!valid || ends.size() != 2) continue;
    std::pair<int, int> current = std::min(ends[0], ends[1]), previous;
    std::vector<Eigen::Vector3d> chain{points.at(current)};
    std::vector<int> chain_faces;
    while (true)
    {
      std::optional<std::pair<std::pair<int, int>, int>> option;
      for (const auto& link : links.at(current))
        if (!(link.first == previous))
        {
          option = link;
          break;
        }
      if (!option) break;
      chain_faces.push_back(option->second);
      chain.push_back(points.at(option->first));
      previous = current;
      current = option->first;
    }
    if (static_cast<int>(chain_faces.size()) < min_segments) continue;
    if (require_pair)
    {
      std::set<int> labels;
      for (int f : chain_faces)
        for (int vertex : strip.faces[static_cast<std::size_t>(f)])
          labels.insert(strip.labels[static_cast<std::size_t>(vertex)]);
      if (labels.size() < 2) continue;
    }
    Row row;
    row.level = level;
    row.points = chain;
    row.faces = chain_faces;
    row.arc.assign(chain.size(), 0.0);
    for (std::size_t i = 1; i < chain.size(); ++i)
      row.arc[i] = row.arc[i - 1] + (chain[i] - chain[i - 1]).norm();
    if (row.arc.back() < min_length) continue;
    rows.push_back(row);
  }
  return rows;
}

// Solve the two barycentric offsets of a point that lies on the triangle plane.
inline Eigen::Vector2d planeCoordinates(const Eigen::Vector3d& p, const Eigen::Vector3d& a,
                                        const Eigen::Vector3d& u, const Eigen::Vector3d& v)
{
  const double uu = u.dot(u), uv = u.dot(v), vv = v.dot(v);
  const double determinant = uu * vv - uv * uv;
  if (!(std::fabs(determinant) > 1e-28)) return Eigen::Vector2d::Zero();
  const Eigen::Vector3d d = p - a;
  const double du = d.dot(u), dv = d.dot(v);
  return Eigen::Vector2d((du * vv - dv * uv) / determinant, (dv * uu - du * uv) / determinant);
}

struct Hit
{
  Eigen::Vector3d point;
  int face = 0;
  double level = 0.0;
  double arc = 0.0;
  std::shared_ptr<const Row> row;
};

inline std::vector<Hit> transverseCrossing(const Strip& strip, const Row& row,
                                           const std::vector<double>& r, double target)
{
  std::vector<Hit> hits;
  const auto shared = std::make_shared<const Row>(row);
  for (std::size_t i = 0; i < row.faces.size(); ++i)
  {
    const int f = row.faces[i];
    const auto& triangle = strip.faces[static_cast<std::size_t>(f)];
    const Eigen::Vector3d& origin = strip.p[static_cast<std::size_t>(triangle[0])];
    const Eigen::Vector3d u = strip.p[static_cast<std::size_t>(triangle[1])] - origin;
    const Eigen::Vector3d v = strip.p[static_cast<std::size_t>(triangle[2])] - origin;
    const double rv[3] = {r[static_cast<std::size_t>(triangle[0])],
                          r[static_cast<std::size_t>(triangle[1])],
                          r[static_cast<std::size_t>(triangle[2])]};
    const Eigen::Vector2d first = planeCoordinates(row.points[i], origin, u, v);
    const Eigen::Vector2d second = planeCoordinates(row.points[i + 1], origin, u, v);
    const double value_first = rv[0] + first.x() * (rv[1] - rv[0]) + first.y() * (rv[2] - rv[0]);
    const double value_second = rv[0] + second.x() * (rv[1] - rv[0]) + second.y() * (rv[2] - rv[0]);
    if (std::fabs(value_second - value_first) < 1e-14) continue;
    double alpha = (target - value_first) / (value_second - value_first);
    if (alpha < -1e-10 || alpha > 1 + 1e-10) continue;
    alpha = std::clamp(alpha, 0.0, 1.0);
    const Eigen::Vector3d point = row.points[i] * (1 - alpha) + row.points[i + 1] * alpha;
    if (!hits.empty() && (point - hits.back().point).norm() <= 1e-9) continue;
    Hit hit;
    hit.point = point;
    hit.face = f;
    hit.level = row.level;
    hit.arc = row.arc[i] + alpha * (row.arc[i + 1] - row.arc[i]);
    hit.row = shared;
    hits.push_back(hit);
  }
  return hits;
}

// ---------------------------------------------------------------------------------------------
struct Corridor
{
  std::vector<Eigen::Vector3d> path;
  std::vector<int> faces;
};

inline std::optional<Corridor> corridor(const Strip& strip, const Hit& a, const Hit& b)
{
  const double lo = a.level, hi = b.level;
  const int source = a.face, target = b.face;
  std::vector<int> parent(strip.faces.size(), -2);
  std::vector<int> portal(strip.faces.size(), -1);
  parent[static_cast<std::size_t>(source)] = -1;
  std::deque<int> queue{source};
  while (!queue.empty() && parent[static_cast<std::size_t>(target)] == -2)
  {
    const int f = queue.front();
    queue.pop_front();
    for (const auto& [next, edge_id] : strip.adj[static_cast<std::size_t>(f)])
    {
      if (parent[static_cast<std::size_t>(next)] != -2) continue;
      const Edge& edge = strip.edges[static_cast<std::size_t>(edge_id)];
      if (std::max(strip.s[static_cast<std::size_t>(edge.u)],
                   strip.s[static_cast<std::size_t>(edge.v)]) < lo ||
          std::min(strip.s[static_cast<std::size_t>(edge.u)],
                   strip.s[static_cast<std::size_t>(edge.v)]) > hi)
        continue;
      if (strip.face_max[static_cast<std::size_t>(next)] < lo ||
          strip.face_min[static_cast<std::size_t>(next)] > hi)
        continue;
      parent[static_cast<std::size_t>(next)] = f;
      portal[static_cast<std::size_t>(next)] = edge_id;
      queue.push_back(next);
    }
  }
  if (parent[static_cast<std::size_t>(target)] == -2) return std::nullopt;
  std::vector<int> route;
  for (int face = target; parent[static_cast<std::size_t>(face)] != -1;
       face = parent[static_cast<std::size_t>(face)])
    route.push_back(face);
  std::reverse(route.begin(), route.end());
  Corridor result;
  result.path.push_back(a.point);
  Eigen::Vector3d direction = b.point - a.point;
  direction /= std::max(direction.norm(), 1e-20);
  for (int face : route)
  {
    const Edge& edge = strip.edges[static_cast<std::size_t>(portal[static_cast<std::size_t>(face)])];
    const Eigen::Vector3d start = strip.p[static_cast<std::size_t>(edge.u)];
    const Eigen::Vector3d delta = strip.p[static_cast<std::size_t>(edge.v)] - start;
    const Eigen::Vector3d perpendicular = delta - direction * delta.dot(direction);
    double fraction = (a.point - start).dot(perpendicular) /
                      std::max(perpendicular.squaredNorm(), 1e-30);
    const double ds = strip.s[static_cast<std::size_t>(edge.v)] -
                      strip.s[static_cast<std::size_t>(edge.u)];
    double bound[2] = {0.0, 1.0};
    if (ds != 0.0)
    {
      const double one = (lo - strip.s[static_cast<std::size_t>(edge.u)]) / ds;
      const double two = (hi - strip.s[static_cast<std::size_t>(edge.u)]) / ds;
      bound[0] = std::min(one, two);
      bound[1] = std::max(one, two);
    }
    fraction = std::clamp(fraction, std::max(0.0, bound[0]), std::min(1.0, bound[1]));
    const Eigen::Vector3d point = start + fraction * delta;
    if ((point - result.path.back()).norm() > 1e-12)
    {
      result.path.push_back(point);
      result.faces.push_back(strip.original[static_cast<std::size_t>(
        parent[static_cast<std::size_t>(face)])]);
    }
  }
  if ((b.point - result.path.back()).norm() > 1e-12)
  {
    result.path.push_back(b.point);
    result.faces.push_back(strip.original[static_cast<std::size_t>(target)]);
  }
  return result;
}

// Keep an ambiguous run only when exactly one mesh route joins both unique anchors.
inline void resolveBoundedBranches(const Strip& strip, std::vector<std::vector<Hit>>& candidates)
{
  std::size_t index = 0;
  while (index < candidates.size())
  {
    if (candidates[index].size() < 2)
    {
      ++index;
      continue;
    }
    const std::size_t start = index;
    while (index < candidates.size() && candidates[index].size() > 1) ++index;
    if (start == 0 || index == candidates.size()) continue;
    if (candidates[start - 1].size() != 1 || candidates[index].size() != 1) continue;
    struct Route
    {
      Hit hit;
      int count = 0;
      std::vector<Hit> path;
    };
    std::vector<Route> routes{{candidates[start - 1].front(), 1, {}}};
    for (std::size_t level = start; level <= index; ++level)
    {
      std::vector<Route> next;
      for (const Hit& hit : candidates[level])
      {
        int count = 0;
        std::vector<Hit> path;
        for (const Route& previous : routes)
        {
          if ((previous.hit.point - hit.point).norm() > .0015) continue;
          if (!corridor(strip, previous.hit, hit)) continue;
          if (count == 0) path = previous.path;
          count = std::min(2, count + previous.count);
        }
        if (count)
        {
          path.push_back(hit);
          next.push_back({hit, count, path});
        }
      }
      routes.swap(next);
    }
    if (!routes.empty() && routes.front().count == 1)
    {
      const auto& path = routes.front().path;
      for (std::size_t level = start; level < index && level - start < path.size(); ++level)
        candidates[level] = {path[level - start]};
    }
  }
}

// Locally fitted cubic derivative of the on-mesh track: the replacement for the Python GCV
// spline derivative. Only the derivative is used; stations themselves stay on the mesh.
inline Eigen::Vector3d directionAt(const std::vector<Hit>& chosen, double level)
{
  const std::size_t take = std::min<std::size_t>(chosen.size(), 9);
  if (take < 2) return Eigen::Vector3d::Zero();
  std::vector<std::size_t> order(chosen.size());
  std::iota(order.begin(), order.end(), 0);
  if (order.size() > take)
  {
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(take), order.end(),
                      [&](std::size_t x, std::size_t y) {
                        return std::fabs(chosen[x].level - level) < std::fabs(chosen[y].level - level);
                      });
    order.resize(take);
  }
  double scale = 0.0;
  for (std::size_t i = 0; i < take; ++i)
    scale = std::max(scale, std::fabs(chosen[order[i]].level - level));
  if (!(scale > 1e-12)) return Eigen::Vector3d::Zero();
  const int degree = std::min<int>(3, static_cast<int>(take) - 1);
  Eigen::MatrixXd design(static_cast<Eigen::Index>(take), degree + 1);
  Eigen::MatrixXd values(static_cast<Eigen::Index>(take), 3);
  for (std::size_t i = 0; i < take; ++i)
  {
    const double u = (chosen[order[i]].level - level) / scale;
    double power = 1.0;
    for (int p = 0; p <= degree; ++p)
    {
      design(static_cast<Eigen::Index>(i), p) = power;
      power *= u;
    }
    values.row(static_cast<Eigen::Index>(i)) = chosen[order[i]].point.transpose();
  }
  Eigen::LDLT<Eigen::MatrixXd> solver(design.transpose() * design);
  if (solver.info() != Eigen::Success) return Eigen::Vector3d::Zero();
  const Eigen::MatrixXd coefficients = solver.solve(design.transpose() * values);
  if (solver.info() != Eigen::Success) return Eigen::Vector3d::Zero();
  Eigen::Vector3d derivative = coefficients.row(1).transpose() / scale;
  return derivative.allFinite() ? derivative : Eigen::Vector3d::Zero();
}

// ---------------------------------------------------------------------------------------------
struct StationRow
{
  int band = 0, curve = 0, station = 0, source_triangle = 0;
  double arc = 0.0;
  Eigen::Vector3d point, direction;
  // Fitted (sign-free) normal axes of the two sides of the transition at this station.
  Eigen::Vector3d normal_a = Eigen::Vector3d::Zero(), normal_b = Eigen::Vector3d::Zero();
};

struct PathRow
{
  int band = 0, curve = 0, segment = 0, pair_a = 0, pair_b = 0, source_triangle = 0;
  Eigen::Vector3d start, end;
};

struct AnchorRow
{
  int band = 0, curve = 0, station = 0, source_triangle = 0;
  double level = 0.0;
  Eigen::Vector3d point;
  std::string model;
};

struct RegionRow
{
  int band = 0, curve = 0, station = 0, source_triangle = 0;
  Eigen::Vector3d start, end;
};

struct BandOutput
{
  std::vector<PathRow> paths;
  std::vector<StationRow> stations;
  std::vector<AnchorRow> anchors;
  std::vector<RegionRow> regions;
};

struct Position
{
  Eigen::Vector3d point;
  int face = 0;
};

inline Position position(const Row& row, double arc)
{
  const auto upper = std::upper_bound(row.arc.begin(), row.arc.end(), arc);
  std::size_t index = static_cast<std::size_t>(
    std::max<std::ptrdiff_t>(0, (upper - row.arc.begin()) - 1));
  index = std::min(index, row.faces.size() - 1);
  const double fraction = (arc - row.arc[index]) /
                          std::max(row.arc[index + 1] - row.arc[index], 1e-20);
  Position result;
  result.point = row.points[index] * (1 - fraction) + row.points[index + 1] * fraction;
  result.face = row.faces[index];
  return result;
}

// Same display sampling as the fitting stage: 0.6 mm stations along every accepted track, with
// one anchor per chosen level and the transition segments between the model centre offsets.
inline void extractComponent(const Strip& strip, const std::vector<double>& r, const Model& model,
                             int band, std::pair<int, int> pair, int& curve_id,
                             BandOutput& output, int& track_count)
{
  const double step = kDisplayStep;
  std::vector<Hit> chosen;
  const auto finish = [&]() {
    if (chosen.size() < 2)
    {
      chosen.clear();
      return;
    }
    std::vector<Eigen::Vector3d> poly{chosen.front().point};
    std::vector<int> sources;
    std::vector<double> scalar{chosen.front().level};
    for (std::size_t i = 0; i + 1 < chosen.size(); ++i)
    {
      const auto corridor_result = corridor(strip, chosen[i], chosen[i + 1]);
      if (!corridor_result) throw std::runtime_error("corridor_lost");
      for (std::size_t k = 1; k < corridor_result->path.size(); ++k)
      {
        const Eigen::Vector3d& point = corridor_result->path[k];
        const int face = corridor_result->faces[k - 1];
        if ((point - poly.back()).norm() <= 1e-12) continue;
        const auto local_face = strip.face_local.at(face);
        const auto& triangle = strip.faces[static_cast<std::size_t>(local_face)];
        const Eigen::Vector3d& origin = strip.p[static_cast<std::size_t>(triangle[0])];
        const Eigen::Vector3d u = strip.p[static_cast<std::size_t>(triangle[1])] - origin;
        const Eigen::Vector3d v = strip.p[static_cast<std::size_t>(triangle[2])] - origin;
        const Eigen::Vector2d uv = planeCoordinates(point, origin, u, v);
        const double sv[3] = {strip.s[static_cast<std::size_t>(triangle[0])],
                              strip.s[static_cast<std::size_t>(triangle[1])],
                              strip.s[static_cast<std::size_t>(triangle[2])]};
        poly.push_back(point);
        sources.push_back(face);
        scalar.push_back(sv[0] + uv.x() * (sv[1] - sv[0]) + uv.y() * (sv[2] - sv[0]));
      }
    }
    if (sources.empty())
    {
      chosen.clear();
      return;
    }
    for (std::size_t i = 0; i < chosen.size(); ++i)
    {
      const Hit& hit = chosen[i];
      AnchorRow anchor;
      anchor.band = band;
      anchor.curve = curve_id;
      anchor.station = static_cast<int>(i);
      anchor.level = hit.level;
      anchor.source_triangle = strip.original[static_cast<std::size_t>(hit.face)];
      anchor.point = hit.point;
      anchor.model = model.family;
      output.anchors.push_back(anchor);
      if (!hit.row) continue;
      const double width = model.family == "round" ? expit(model.parameters.back()) : 0.0;
      const double center = centerAt(model, hit.level / strip.span);
      const auto lo = transverseCrossing(strip, *hit.row, r, std::max(0.0, center - width / 2));
      const auto hi = transverseCrossing(strip, *hit.row, r, std::min(1.0, center + width / 2));
      if (lo.size() != 1 || hi.size() != 1) continue;
      const double a = std::min(lo.front().arc, hi.front().arc);
      const double b = std::max(lo.front().arc, hi.front().arc);
      std::vector<double> cuts{a};
      for (double value : hit.row->arc)
        if (value > a && value < b) cuts.push_back(value);
      cuts.push_back(b);
      for (std::size_t k = 0; k + 1 < cuts.size(); ++k)
      {
        const Position start = position(*hit.row, cuts[k]);
        const Position end = position(*hit.row, cuts[k + 1]);
        const Position middle = position(*hit.row, (cuts[k] + cuts[k + 1]) / 2);
        RegionRow region;
        region.band = band;
        region.curve = curve_id;
        region.station = static_cast<int>(i);
        region.source_triangle = strip.original[static_cast<std::size_t>(middle.face)];
        region.start = start.point;
        region.end = end.point;
        output.regions.push_back(region);
      }
    }
    for (std::size_t i = 0; i < sources.size(); ++i)
    {
      PathRow row;
      row.band = band;
      row.curve = curve_id;
      row.segment = static_cast<int>(i);
      row.pair_a = pair.first;
      row.pair_b = pair.second;
      row.source_triangle = sources[i];
      row.start = poly[i];
      row.end = poly[i + 1];
      output.paths.push_back(row);
    }
    std::vector<double> arc(poly.size(), 0.0);
    for (std::size_t i = 1; i < poly.size(); ++i)
      arc[i] = arc[i - 1] + (poly[i] - poly[i - 1]).norm();
    std::vector<double> samples;
    for (int index = 0;; ++index)
    {
      const double value = index * step;
      if (!(value < arc.back())) break;
      samples.push_back(value);
    }
    if (samples.empty() || samples.back() != arc.back()) samples.push_back(arc.back());
    for (std::size_t station = 0; station < samples.size(); ++station)
    {
      const double value = samples[station];
      const auto upper = std::upper_bound(arc.begin(), arc.end(), value);
      std::size_t segment = static_cast<std::size_t>(
        std::max<std::ptrdiff_t>(0, (upper - arc.begin()) - 1));
      segment = std::min(segment, sources.size() - 1);
      const double fraction = (value - arc[segment]) /
                              std::max(arc[segment + 1] - arc[segment], 1e-20);
      const Eigen::Vector3d point = poly[segment] * (1 - fraction) + poly[segment + 1] * fraction;
      const double level = scalar[segment] * (1 - fraction) + scalar[segment + 1] * fraction;
      Eigen::Vector3d direction = directionAt(chosen, level);
      if (direction.norm() < 1e-12) direction = poly[segment + 1] - poly[segment];
      direction.normalize();
      if (direction.dot(poly[segment + 1] - poly[segment]) < 0) direction = -direction;
      StationRow row;
      row.band = band;
      row.curve = curve_id;
      row.station = static_cast<int>(station);
      row.arc = value;
      row.source_triangle = sources[segment];
      row.point = point;
      row.direction = direction;
      flankAxes(model, std::clamp(level / strip.span, 0.0, 1.0), row.normal_a, row.normal_b);
      output.stations.push_back(row);
    }
    ++track_count;
    ++curve_id;
    chosen.clear();
  };
  std::vector<std::vector<Hit>> candidates;
  for (int index = 0;; ++index)
  {
    const double level = step * 0.5 + index * step;
    if (level >= strip.span) break;
    const double target = centerAt(model, level / strip.span);
    std::vector<Hit> hits;
    for (const Row& row : contours(strip, level, 0.0, 1, false))
    {
      const auto crossing = transverseCrossing(strip, row, r, target);
      hits.insert(hits.end(), crossing.begin(), crossing.end());
    }
    candidates.push_back(std::move(hits));
  }
  resolveBoundedBranches(strip, candidates);
  for (std::size_t index = 0; index < candidates.size(); ++index)
  {
    const auto& hits = candidates[index];
    if (hits.size() != 1)
    {
      finish();
      continue;
    }
    if (!chosen.empty() && !corridor(strip, chosen.back(), hits.front())) finish();
    chosen.push_back(hits.front());
  }
  finish();
}

// Connected components of a face list; members are indices into that list, ascending.
inline std::vector<std::vector<int>> faceComponents(const std::vector<int>& faces,
                                                    const MeshTriangles& triangles)
{
  std::map<long long, std::vector<int>> edges;
  for (std::size_t i = 0; i < faces.size(); ++i)
    for (int k = 0; k < 3; ++k)
    {
      const int a = triangles[static_cast<std::size_t>(faces[i])][static_cast<std::size_t>(k)];
      const int b = triangles[static_cast<std::size_t>(faces[i])][static_cast<std::size_t>((k + 1) % 3)];
      edges[edgeKey(a, b)].push_back(static_cast<int>(i));
    }
  std::vector<std::vector<int>> graph(faces.size());
  for (const auto& entry : edges)
    if (entry.second.size() == 2)
    {
      graph[static_cast<std::size_t>(entry.second[0])].push_back(entry.second[1]);
      graph[static_cast<std::size_t>(entry.second[1])].push_back(entry.second[0]);
    }
  std::vector<int> label(faces.size(), -1);
  int count = 0;
  for (std::size_t start = 0; start < faces.size(); ++start)
  {
    if (label[start] >= 0) continue;
    std::vector<int> queue{static_cast<int>(start)};
    label[start] = count;
    for (std::size_t q = 0; q < queue.size(); ++q)
      for (int next : graph[static_cast<std::size_t>(queue[q])])
        if (label[static_cast<std::size_t>(next)] < 0)
        {
          label[static_cast<std::size_t>(next)] = count;
          queue.push_back(next);
        }
    ++count;
  }
  std::vector<std::vector<int>> component(static_cast<std::size_t>(count));
  for (std::size_t i = 0; i < faces.size(); ++i)
    component[static_cast<std::size_t>(label[i])].push_back(static_cast<int>(i));
  return component;
}

// ---------------------------------------------------------------------------------------------
// Interface support: the seed band body plus mesh-distance endcaps at its two open ends.
struct SupportEnd
{
  std::array<int, 2> edge{};
  int third_vertices = 0;
  double max_distance_m = 0.0;
};

struct SupportReport
{
  int core_faces = 0;
  int body_faces = 0;
  double end_radius_m = kEndRadiusM;
  std::vector<SupportEnd> ends;
  std::string topology = "empty";
};

struct SupportResult
{
  std::vector<int> faces;
  std::map<int, int> roles;
  SupportReport report;
};

struct MeshGraph
{
  std::vector<std::vector<std::pair<int, int>>> adjacency;
  std::vector<std::array<int, 2>> edges;
  std::vector<double> length;
};

inline MeshGraph buildMeshGraph(std::size_t vertex_count,
                                const std::vector<std::array<int, 2>>& edges,
                                const std::vector<double>& lengths)
{
  MeshGraph graph;
  graph.adjacency.resize(vertex_count);
  graph.edges = edges;
  graph.length = lengths;
  for (std::size_t e = 0; e < edges.size(); ++e)
  {
    graph.adjacency[static_cast<std::size_t>(edges[e][0])].emplace_back(edges[e][1],
                                                                        static_cast<int>(e));
    graph.adjacency[static_cast<std::size_t>(edges[e][1])].emplace_back(edges[e][0],
                                                                        static_cast<int>(e));
  }
  return graph;
}

inline std::vector<double> dijkstraLimited(const MeshGraph& graph, const std::vector<char>& allowed,
                                           int source, double limit)
{
  const double infinity = std::numeric_limits<double>::infinity();
  std::vector<double> distance(graph.adjacency.size(), infinity);
  using Item = std::pair<double, int>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
  distance[static_cast<std::size_t>(source)] = 0.0;
  queue.emplace(0.0, source);
  while (!queue.empty())
  {
    const auto [d, vertex] = queue.top();
    queue.pop();
    if (d > distance[static_cast<std::size_t>(vertex)]) continue;
    for (const auto& [next, edge] : graph.adjacency[static_cast<std::size_t>(vertex)])
    {
      if (!allowed[static_cast<std::size_t>(edge)]) continue;
      const double candidate = d + graph.length[static_cast<std::size_t>(edge)];
      if (candidate > limit) continue;
      if (candidate < distance[static_cast<std::size_t>(next)])
      {
        distance[static_cast<std::size_t>(next)] = candidate;
        queue.emplace(candidate, next);
      }
    }
  }
  return distance;
}

// Sorted unique mesh edges (a<b lexicographic), matching np.unique(face_edges, axis=0).
inline void meshEdges(const MeshTriangles& triangles, std::vector<std::array<int, 2>>& edges)
{
  edges.clear();
  edges.reserve(triangles.size() * 3);
  for (const auto& triangle : triangles)
    for (int k = 0; k < 3; ++k)
    {
      int a = triangle[static_cast<std::size_t>(k)];
      int b = triangle[static_cast<std::size_t>((k + 1) % 3)];
      if (a > b) std::swap(a, b);
      edges.push_back({a, b});
    }
  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
}

inline SupportResult interfaceSupport(const std::vector<Eigen::Vector3d>& points,
                                      const MeshTriangles& triangles,
                                      const std::vector<int>& labels,
                                      const std::vector<int>& members,
                                      std::vector<int> faces, std::pair<int, int> pair,
                                      const MeshGraph& graph, double reach = kEndRadiusM)
{
  SupportResult result;
  result.report.end_radius_m = reach;
  result.report.body_faces = static_cast<int>(faces.size());
  const auto in_pair = [&](int label) { return label == pair.first || label == pair.second; };
  std::vector<int> core;
  core.reserve(faces.size());
  for (int f : faces)
  {
    const auto& triangle = triangles[static_cast<std::size_t>(f)];
    const int l0 = labels[static_cast<std::size_t>(triangle[0])];
    const int l1 = labels[static_cast<std::size_t>(triangle[1])];
    const int l2 = labels[static_cast<std::size_t>(triangle[2])];
    if (in_pair(l0) && in_pair(l1) && in_pair(l2) && !(l0 == l1 && l1 == l2)) core.push_back(f);
  }
  result.report.core_faces = static_cast<int>(core.size());
  if (core.empty())
  {
    result.faces = std::move(faces);
    return result;
  }
  std::vector<char> selected(triangles.size(), 0);
  for (int f : faces) selected[static_cast<std::size_t>(f)] = 1;

  // Border edges of the core: single-use edges whose endpoint labels differ.
  std::map<std::pair<int, int>, int> counts;
  for (int f : core)
    for (int k = 0; k < 3; ++k)
    {
      int a = triangles[static_cast<std::size_t>(f)][static_cast<std::size_t>(k)];
      int b = triangles[static_cast<std::size_t>(f)][static_cast<std::size_t>((k + 1) % 3)];
      if (a > b) std::swap(a, b);
      ++counts[{a, b}];
    }
  std::vector<std::array<int, 2>> ends;
  for (const auto& entry : counts)
    if (entry.second == 1 &&
        labels[static_cast<std::size_t>(entry.first.first)] !=
          labels[static_cast<std::size_t>(entry.first.second)])
      ends.push_back({entry.first.first, entry.first.second});

  if (faceComponents(core, triangles).size() != 1 || ends.size() != 2)
  {
    result.report.topology = "body_only_no_unique_end_pair";
    for (std::size_t f = 0; f < selected.size(); ++f)
      if (selected[f]) result.faces.push_back(static_cast<int>(f));
    return result;
  }

  result.report.topology = "open";
  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  for (int vertex : members) mean += points[static_cast<std::size_t>(vertex)];
  mean /= static_cast<double>(members.size());
  Eigen::Matrix3d scatter = Eigen::Matrix3d::Zero();
  for (int vertex : members)
  {
    const Eigen::Vector3d offset = points[static_cast<std::size_t>(vertex)] - mean;
    scatter.noalias() += offset * offset.transpose();
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigendecomposition(scatter);
  const Eigen::Vector3d axis = eigendecomposition.eigenvectors().col(2);
  std::vector<double> along(points.size());
  for (std::size_t v = 0; v < points.size(); ++v) along[v] = (points[v] - mean).dot(axis);
  std::sort(ends.begin(), ends.end(), [&](const std::array<int, 2>& x, const std::array<int, 2>& y) {
    return (along[static_cast<std::size_t>(x[0])] + along[static_cast<std::size_t>(x[1])]) <
           (along[static_cast<std::size_t>(y[0])] + along[static_cast<std::size_t>(y[1])]);
  });
  std::map<int, std::pair<double, int>> overrides;
  for (int sign : {-1, 1})
  {
    const std::array<int, 2>& end = ends[sign < 0 ? 0 : 1];
    double threshold = std::numeric_limits<double>::infinity();
    for (int vertex : end)
      threshold = std::min(threshold, sign * along[static_cast<std::size_t>(vertex)]);
    std::vector<char> forward(points.size(), 0);
    for (std::size_t v = 0; v < points.size(); ++v)
      forward[v] = (sign * along[v] >= threshold) ? 1 : 0;
    std::vector<char> allowed(graph.length.size(), 0);
    for (std::size_t e = 0; e < graph.edges.size(); ++e)
      allowed[e] = (forward[static_cast<std::size_t>(graph.edges[e][0])] &&
                    forward[static_cast<std::size_t>(graph.edges[e][1])]) ? 1 : 0;
    std::vector<double> near(points.size(), std::numeric_limits<double>::infinity());
    std::vector<double> from_end[2];
    for (int side = 0; side < 2; ++side)
    {
      from_end[side] = dijkstraLimited(graph, allowed, end[side], reach);
      for (std::size_t v = 0; v < near.size(); ++v)
        near[v] = std::min(near[v], from_end[side][v]);
    }
    // Cap faces lie entirely inside the mesh-distance reach of the end's two vertices.
    std::vector<int> ids;
    for (std::size_t f = 0; f < triangles.size(); ++f)
    {
      const auto& triangle = triangles[f];
      if (!std::isfinite(near[static_cast<std::size_t>(triangle[0])]) ||
          !std::isfinite(near[static_cast<std::size_t>(triangle[1])]) ||
          !std::isfinite(near[static_cast<std::size_t>(triangle[2])]))
        continue;
      selected[f] = 1;
      for (int vertex : triangle) ids.push_back(vertex);
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    int third_vertices = 0;
    double max_distance = 0.0;
    for (int vertex : ids)
    {
      if (!in_pair(labels[static_cast<std::size_t>(vertex)]))
      {
        const int side = from_end[0][static_cast<std::size_t>(vertex)] <=
                           from_end[1][static_cast<std::size_t>(vertex)]
                           ? 0
                           : 1;
        const std::pair<double, int> candidate(near[static_cast<std::size_t>(vertex)],
                                               labels[static_cast<std::size_t>(end[side])]);
        ++third_vertices;
        const auto it = overrides.find(vertex);
        if (it == overrides.end() || candidate < it->second) overrides[vertex] = candidate;
      }
      max_distance = std::max(max_distance, near[static_cast<std::size_t>(vertex)]);
    }
    SupportEnd report;
    report.edge = end;
    report.third_vertices = third_vertices;
    report.max_distance_m = ids.empty() ? 0.0 : max_distance;
    result.report.ends.push_back(report);
  }
  result.faces.clear();
  for (std::size_t f = 0; f < selected.size(); ++f)
    if (selected[f]) result.faces.push_back(static_cast<int>(f));
  for (const auto& entry : overrides) result.roles[entry.first] = entry.second.second;
  return result;
}

// ---------------------------------------------------------------------------------------------
// Joint normal-transition regression with variable projection: tensor coefficients are solved in
// closed form and only the transition geometry is optimized (bounded L-BFGS, scientific parity
// with the reference SciPy call). Model pruning screens every transition candidate and refines
// only those whose screened score is within the slack of the screened incumbent.
// Transverse features and their derivatives. A center parameter a only enters through the
// longitudinal basis column B(:,a), so the derivative of feature c with respect to it is
// center_derivative(i,c) * B(i,a). Storing the shared factor (n x f), instead of one dense
// n x f Jacobian per parameter, makes the gradient O(n f) per parameter instead of O(n k f).
struct FeatureSet
{
  Eigen::MatrixXd values;
  Eigen::MatrixXd center_derivative;  // n x f; empty when the features do not depend on the center
  Eigen::MatrixXd width_derivative;   // n x f; round family only
};

inline FeatureSet transverseFeatures(const Eigen::VectorXd& params, const std::string& family,
                                     int smooth_degree, const Eigen::MatrixXd& B,
                                     const Eigen::VectorXd& r, double resolution, bool hard)
{
  const Eigen::Index n = r.size();
  FeatureSet set;
  if (family == "smooth")
  {
    set.values.resize(n, smooth_degree + 1);
    for (Eigen::Index i = 0; i < n; ++i)
    {
      double power = 1.0;
      for (int d = 0; d <= smooth_degree; ++d)
      {
        set.values(i, d) = power;
        power *= r[i];
      }
    }
    return set;
  }
  const int k = static_cast<int>(B.cols());
  const Eigen::VectorXd center = (B * params.head(k)).unaryExpr([](double value) { return expit(value); });
  if (family == "sharp")
  {
    set.values.resize(n, 2);
    set.values.col(0).setOnes();
    if (hard)
    {
      for (Eigen::Index i = 0; i < n; ++i) set.values(i, 1) = r[i] >= center[i] ? 1.0 : 0.0;
      return set;
    }
    set.center_derivative = Eigen::MatrixXd::Zero(n, 2);
    for (Eigen::Index i = 0; i < n; ++i)
    {
      const double h = expit((r[i] - center[i]) / resolution);
      set.values(i, 1) = h;
      set.center_derivative(i, 1) = -h * (1 - h) * center[i] * (1 - center[i]) / resolution;
    }
    return set;
  }
  const double width = expit(params[k]);
  set.values.resize(n, 3);
  set.center_derivative = Eigen::MatrixXd::Zero(n, 3);
  set.width_derivative = Eigen::MatrixXd::Zero(n, 3);
  for (Eigen::Index i = 0; i < n; ++i)
  {
    const double shifted = width / 2 + (1 - width) * center[i];
    const double t = (r[i] - shifted) / width + 0.5;
    const double h = std::clamp(t, 0.0, 1.0);
    set.values(i, 0) = 1.0;
    set.values(i, 1) = h;
    set.values(i, 2) = h * (1 - h);
    if (!(t > 0 && t < 1)) continue;
    const double inner = (-1.0 / width) * (1 - width) * center[i] * (1 - center[i]);
    const double dh_width = ((-(0.5 - center[i]) - (t - 0.5)) / width) * width * (1 - width);
    set.center_derivative(i, 1) = inner;
    set.center_derivative(i, 2) = (1 - 2 * h) * inner;
    set.width_derivative(i, 1) = dh_width;
    set.width_derivative(i, 2) = (1 - 2 * h) * dh_width;
  }
  return set;
}

struct RegressionResult
{
  double rss = 0.0;
  Eigen::MatrixXd coefficients;
  Eigen::MatrixXd design;
};

inline RegressionResult runRegression(const Eigen::MatrixXd& B, const std::string& family,
                                      int smooth_degree, const Eigen::VectorXd& params,
                                      const Eigen::VectorXd& r, const Eigen::MatrixXd& y,
                                      const Eigen::VectorXd& w, double resolution, bool full,
                                      bool hard, bool need_gradient, Eigen::VectorXd* gradient)
{
  const FeatureSet features =
    transverseFeatures(params, family, smooth_degree, B, r, resolution, hard);
  const Eigen::Index n = r.size();
  const int k = static_cast<int>(B.cols());
  const int f = static_cast<int>(features.values.cols());
  const int p = k * f;
  // Rows scaled by sqrt(w): the Gram matrix is one symmetric rank update and the weighted
  // residual follows without forming any diagonal-weighted copy of the design.
  const Eigen::VectorXd root_w = w.cwiseSqrt();
  Eigen::MatrixXd design(n, p);
  for (int a = 0; a < k; ++a)
    for (int c = 0; c < f; ++c)
      design.col(a * f + c) = B.col(a).cwiseProduct(features.values.col(c));
  const Eigen::MatrixXd scaled = root_w.asDiagonal() * design;
  Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(p, p);
  gram.selfadjointView<Eigen::Lower>().rankUpdate(scaled.transpose());
  gram = gram.selfadjointView<Eigen::Lower>();
  const Eigen::MatrixXd rhs = scaled.transpose() * (root_w.asDiagonal() * y);
  // Machine-precision regularization is numerical conditioning, not geometric smoothing.
  const double ridge = std::numeric_limits<double>::epsilon() * std::max(1.0, gram.trace());
  gram.diagonal().array() += ridge;
  Eigen::LDLT<Eigen::MatrixXd> solver(gram);
  if (solver.info() != Eigen::Success) throw std::runtime_error("singular_normal_equations");
  RegressionResult result;
  result.coefficients = solver.solve(rhs);
  if (solver.info() != Eigen::Success) throw std::runtime_error("singular_normal_equations");
  const Eigen::MatrixXd error = y - design * result.coefficients;
  const Eigen::MatrixXd weighted_error = w.asDiagonal() * error;
  result.rss = weighted_error.cwiseProduct(error).sum();
  if (need_gradient)
  {
    gradient->setZero(params.size());
    if (features.center_derivative.size())
    {
      // fitted_c(i,:) = sum_a B(i,a) coefficients(a*f+c,:), the response carried by feature c.
      Eigen::MatrixXd fitted_derivative = Eigen::MatrixXd::Zero(n, 5);
      Eigen::MatrixXd width_projection;
      if (features.width_derivative.size()) width_projection = Eigen::MatrixXd::Zero(n, 5);
      for (int c = 0; c < f; ++c)
      {
        Eigen::MatrixXd block(k, 5);
        for (int a = 0; a < k; ++a) block.row(a) = result.coefficients.row(a * f + c);
        const Eigen::MatrixXd fitted = B * block;
        fitted_derivative += features.center_derivative.col(c).asDiagonal() * fitted;
        if (width_projection.size())
          width_projection += features.width_derivative.col(c).asDiagonal() * fitted;
      }
      // Golub-Pereyra: the weighted residual is orthogonal to the design columns.
      const Eigen::VectorXd along = weighted_error.cwiseProduct(fitted_derivative).rowwise().sum();
      gradient->head(k) = -2.0 * (B.transpose() * along);
      if (width_projection.size())
        (*gradient)[k] = -2.0 * weighted_error.cwiseProduct(width_projection).sum();
    }
  }
  if (full) result.design = std::move(design);
  return result;
}

struct LbfgsResult
{
  Eigen::VectorXd x;
  double fun = std::numeric_limits<double>::infinity();
  bool success = false;
};

using ValueGradient = std::function<std::pair<double, Eigen::VectorXd>(const Eigen::VectorXd&)>;

// Complete optimizer state. Running m iterations and then resuming for n more gives exactly the
// iterates of one run of m + n iterations, so the refinement continues from the screening.
struct LbfgsState
{
  Eigen::VectorXd x, g;
  double f = std::numeric_limits<double>::infinity();
  std::vector<Eigen::VectorXd> s_history, y_history;
  std::vector<double> rho_history;
  bool started = false, stopped = false, converged = false;
};

inline void lbfgsContinue(const ValueGradient& evaluate, LbfgsState& state, int max_iterations,
                          double ftol, double bound)
{
  Eigen::VectorXd& x = state.x;
  const int n = static_cast<int>(x.size());
  if (!state.started)
  {
    std::tie(state.f, state.g) = evaluate(x);
    state.started = true;
  }
  double& f = state.f;
  Eigen::VectorXd& g = state.g;
  auto& s_history = state.s_history;
  auto& y_history = state.y_history;
  auto& rho_history = state.rho_history;
  for (int iteration = 0; iteration < max_iterations && !state.stopped; ++iteration)
  {
    Eigen::VectorXd projected(n);
    double pgnorm = 0.0;
    for (int i = 0; i < n; ++i)
    {
      projected[i] = x[i] - std::clamp(x[i] - g[i], -bound, bound);
      pgnorm = std::max(pgnorm, std::fabs(projected[i]));
    }
    if (pgnorm <= 1e-10)
    {
      state.converged = state.stopped = true;
      break;
    }
    Eigen::VectorXd direction = -g;
    if (!s_history.empty())
    {
      const int m = static_cast<int>(s_history.size());
      std::vector<double> alpha(static_cast<std::size_t>(m));
      Eigen::VectorXd q = g;
      for (int j = m - 1; j >= 0; --j)
      {
        alpha[static_cast<std::size_t>(j)] = s_history[static_cast<std::size_t>(j)].dot(q) *
                                             rho_history[static_cast<std::size_t>(j)];
        q.noalias() -= alpha[static_cast<std::size_t>(j)] * y_history[static_cast<std::size_t>(j)];
      }
      q *= s_history.back().dot(y_history.back()) / y_history.back().squaredNorm();
      for (int j = 0; j < m; ++j)
      {
        const double beta = y_history[static_cast<std::size_t>(j)].dot(q) *
                            rho_history[static_cast<std::size_t>(j)];
        q.noalias() += (alpha[static_cast<std::size_t>(j)] - beta) *
                       s_history[static_cast<std::size_t>(j)];
      }
      direction = -q;
      for (int i = 0; i < n; ++i)
        if ((x[i] <= -bound + 1e-12 && direction[i] < 0) ||
            (x[i] >= bound - 1e-12 && direction[i] > 0))
          direction[i] = 0;
    }
    if (!(direction.dot(g) < 0)) direction = -projected;
    double directional = direction.dot(g);
    double step = 1.0;
    bool accepted = false;
    Eigen::VectorXd x_new, g_new;
    double f_new = f;
    for (int line = 0; line < 40; ++line)
    {
      x_new = (x + step * direction).cwiseMax(-bound).cwiseMin(bound);
      auto trial = evaluate(x_new);
      if (std::isfinite(trial.first) && trial.first <= f + 1e-4 * step * directional)
      {
        f_new = trial.first;
        g_new = std::move(trial.second);
        accepted = true;
        break;
      }
      step *= 0.5;
    }
    if (!accepted)
    {
      direction = -projected;
      directional = direction.dot(g);
      step = 1.0;
      for (int line = 0; line < 40; ++line)
      {
        x_new = (x + step * direction).cwiseMax(-bound).cwiseMin(bound);
        auto trial = evaluate(x_new);
        if (std::isfinite(trial.first) && trial.first <= f + 1e-4 * step * directional)
        {
          f_new = trial.first;
          g_new = std::move(trial.second);
          accepted = true;
          break;
        }
        step *= 0.5;
      }
      s_history.clear();
      y_history.clear();
      rho_history.clear();
    }
    if (!accepted)
    {
      state.stopped = true;
      break;
    }
    const double change = std::fabs(f - f_new);
    if (change <= ftol * std::max({std::fabs(f), std::fabs(f_new), 1.0}))
    {
      x = std::move(x_new);
      f = f_new;
      state.converged = state.stopped = true;
      break;
    }
    Eigen::VectorXd s_step = x_new - x;
    Eigen::VectorXd y_step = g_new - g;
    const double sy = s_step.dot(y_step);
    if (sy > 1e-12)
    {
      if (static_cast<int>(s_history.size()) == 10)
      {
        s_history.erase(s_history.begin());
        y_history.erase(y_history.begin());
        rho_history.erase(rho_history.begin());
      }
      s_history.push_back(std::move(s_step));
      y_history.push_back(std::move(y_step));
      rho_history.push_back(1.0 / sy);
    }
    x = std::move(x_new);
    f = f_new;
    g = std::move(g_new);
  }
}

inline LbfgsResult lbfgsBounded(const ValueGradient& evaluate, Eigen::VectorXd x,
                                int max_iterations, double ftol, double bound)
{
  LbfgsState state;
  state.x = std::move(x);
  lbfgsContinue(evaluate, state, max_iterations, ftol, bound);
  LbfgsResult result;
  result.x = std::move(state.x);
  result.fun = state.f;
  result.success = state.converged;
  return result;
}

struct FitPlan
{
  int basis = 1;
  std::string family;
  int smooth_degree = 0;
  Eigen::MatrixXd B;
};

struct PlanRecord
{
  std::string family;
  int basis_size = 1;
  int smooth_degree = 0;
  double score = 0.0;
  double rss = 0.0;
  int parameter_count = 0;
  double effective_faces = 0.0;
  bool optimizer_success = false;
};

// Runs fn(0..count-1); the jobs are independent. The default runs them in order. A caller can
// pass an executor that shares them with idle workers: each candidate model is computed by
// exactly the same arithmetic on whichever thread runs it, so the result does not change.
using ParallelFor = std::function<void(std::size_t, const std::function<void(std::size_t)>&)>;

inline void serialFor(std::size_t count, const std::function<void(std::size_t)>& fn)
{
  for (std::size_t i = 0; i < count; ++i) fn(i);
}

struct JointFitResult
{
  Model chosen;
  std::vector<PlanRecord> records;
};

inline JointFitResult fitJoint(const std::vector<double>& s, const std::vector<double>& r_values,
                               const std::vector<Eigen::Vector3d>& normals,
                               const std::vector<double>& areas, double resolution,
                               const std::vector<int>& basis_sizes = {1, 2, 4, 8},
                               int screen_iterations = kScreenIterations,
                               int full_iterations = kFullIterations,
                               double screen_margin = kScreenMargin,
                               const ParallelFor& parallel_for = serialFor)
{
  const Eigen::Index n = static_cast<Eigen::Index>(s.size());
  if (n < 6) throw std::runtime_error("insufficient_surface_samples");
  Eigen::MatrixXd y(n, 5);
  for (Eigen::Index i = 0; i < n; ++i)
  {
    const Eigen::Vector3d& normal = normals[static_cast<std::size_t>(i)];
    const double x = normal.x(), yv = normal.y(), z = normal.z();
    y(i, 0) = (x * x - yv * yv) / std::sqrt(2.0);
    y(i, 1) = (x * x + yv * yv - 2 * z * z) / std::sqrt(6.0);
    y(i, 2) = std::sqrt(2.0) * x * yv;
    y(i, 3) = std::sqrt(2.0) * x * z;
    y(i, 4) = std::sqrt(2.0) * yv * z;
  }
  double area_total = 0.0;
  for (double value : areas) area_total += value;
  if (!(area_total > 0.0)) throw std::runtime_error("degenerate_surface_area");
  Eigen::VectorXd w(n), r(n);
  for (Eigen::Index i = 0; i < n; ++i)
  {
    w[i] = areas[static_cast<std::size_t>(i)] / area_total;
    r[i] = r_values[static_cast<std::size_t>(i)];
  }
  const double effective = 1.0 / w.squaredNorm();
  const double nobs = std::max(6.0, 5.0 * effective);
  // Two-cluster change point initializes optimization; no threshold or re-used model result.
  std::vector<std::size_t> order(static_cast<std::size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b) { return r_values[a] < r_values[b]; });
  std::vector<double> cumulative_weight(static_cast<std::size_t>(n), 0.0);
  Eigen::MatrixXd cumulative_moment = Eigen::MatrixXd::Zero(n, 5);
  for (Eigen::Index i = 0; i < n; ++i)
  {
    const std::size_t index = order[static_cast<std::size_t>(i)];
    cumulative_weight[static_cast<std::size_t>(i)] =
      w[static_cast<Eigen::Index>(index)] +
      (i > 0 ? cumulative_weight[static_cast<std::size_t>(i - 1)] : 0.0);
    const Eigen::RowVectorXd previous =
      i > 0 ? Eigen::RowVectorXd(cumulative_moment.row(i - 1)) : Eigen::RowVectorXd::Zero(5);
    cumulative_moment.row(i) =
      previous + w[static_cast<Eigen::Index>(index)] * y.row(static_cast<Eigen::Index>(index));
  }
  const Eigen::RowVectorXd total = cumulative_moment.row(n - 1);
  double best_cost = -std::numeric_limits<double>::infinity();
  Eigen::Index split = 0;
  for (Eigen::Index i = 0; i < n; ++i)
  {
    const double cw = cumulative_weight[static_cast<std::size_t>(i)];
    if (!(cw > 1e-6 && cw < 1 - 1e-6)) continue;
    const double cost = cumulative_moment.row(i).squaredNorm() / std::max(cw, 1e-15) +
                        (total - cumulative_moment.row(i)).squaredNorm() /
                          std::max(1 - cw, 1e-15);
    if (cost > best_cost)
    {
      best_cost = cost;
      split = i;
    }
  }
  const double initial = std::clamp(r_values[order[static_cast<std::size_t>(split)]], resolution,
                                    1 - resolution);
  std::vector<FitPlan> plans;
  for (int k : basis_sizes)
  {
    if (static_cast<double>(n) < std::max(6.0, 3.0 * k)) continue;
    Eigen::MatrixXd B(n, k);
    for (Eigen::Index i = 0; i < n; ++i)
    {
      const auto basis = bsplineBasis(s[static_cast<std::size_t>(i)], k);
      for (int a = 0; a < k; ++a) B(i, a) = basis[static_cast<std::size_t>(a)];
    }
    for (const auto& entry : {std::pair<const char*, int>{"smooth", 0}, {"smooth", 1},
                              {"smooth", 2}, {"sharp", 0}, {"round", 0}})
    {
      FitPlan plan;
      plan.basis = k;
      plan.family = entry.first;
      plan.smooth_degree = entry.second;
      plan.B = B;
      plans.push_back(std::move(plan));
    }
  }
  if (plans.empty()) throw std::runtime_error("insufficient_surface_samples");

  const auto modelOf = [&](const FitPlan& plan, const Eigen::VectorXd& parameters, bool success) {
    RegressionResult regression = runRegression(plan.B, plan.family, plan.smooth_degree, parameters,
                                                r, y, w, resolution, true,
                                                plan.family == "sharp", false, nullptr);
    // The design's singular values equal those of R in design = QR (p x p instead of n x p).
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(regression.design);
    const Eigen::Index cols = regression.design.cols();
    const Eigen::MatrixXd R = qr.matrixQR().topRows(std::min(cols, regression.design.rows()))
                                .template triangularView<Eigen::Upper>();
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(R);
    const Eigen::VectorXd& singular = svd.singularValues();
    const double tolerance =
      singular.size() ? singular[0] * std::max(regression.design.rows(), regression.design.cols()) *
                          std::numeric_limits<double>::epsilon()
                      : 0.0;
    int rank = 0;
    for (Eigen::Index i = 0; i < singular.size(); ++i)
      if (singular[i] > tolerance) ++rank;
    Model model;
    model.family = plan.family;
    model.basis = plan.basis;
    model.smooth_degree = plan.smooth_degree;
    model.parameters.assign(parameters.data(), parameters.data() + parameters.size());
    const Eigen::Index rows = regression.coefficients.rows();
    model.coefficients.assign(static_cast<std::size_t>(rows * 5), 0.0);
    for (Eigen::Index row = 0; row < rows; ++row)
      for (int c = 0; c < 5; ++c)
        model.coefficients[static_cast<std::size_t>(row * 5 + c)] = regression.coefficients(row, c);
    model.parameter_count = 5 * rank + static_cast<int>(parameters.size());
    model.rss = regression.rss;
    model.score = nobs * std::log(std::max(regression.rss / 5.0, 1e-18)) +
                  model.parameter_count * std::log(nobs);
    model.effective_faces = effective;
    model.resolution = resolution;
    model.optimizer_success = success;
    return model;
  };
  const auto evaluatorFor = [&](const FitPlan& plan) -> ValueGradient {
    return [&](const Eigen::VectorXd& parameters) {
      Eigen::VectorXd gradient(parameters.size());
      const RegressionResult regression = runRegression(plan.B, plan.family, plan.smooth_degree,
                                                        parameters, r, y, w, resolution, false,
                                                        false, true, &gradient);
      return std::make_pair(regression.rss, gradient);
    };
  };
  const auto startsFor = [&](const FitPlan& plan) {
    std::vector<Eigen::VectorXd> out;
    const std::vector<double> centers =
      plan.basis == 1 ? std::vector<double>{initial, .5} : std::vector<double>{initial};
    const std::vector<double> widths =
      (plan.family == "round" && plan.basis == 1) ? std::vector<double>{.15, .5}
                                                  : std::vector<double>{.3};
    for (double center : centers)
      for (double width : widths)
      {
        const double center_logit = logit(std::clamp(center, .001, .999));
        if (plan.family == "round")
        {
          Eigen::VectorXd start(plan.basis + 1);
          start.head(plan.basis).setConstant(center_logit);
          start[plan.basis] = logit(width);
          out.push_back(start);
        }
        else
        {
          out.push_back(Eigen::VectorXd::Constant(plan.basis, center_logit));
        }
      }
    return out;
  };
  // The lowest objective over a plan's starts; the first start wins ties.
  const auto bestOf = [](const std::vector<LbfgsState>& states) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < states.size(); ++i)
      if (states[i].f < states[best].f) best = i;
    LbfgsResult result;
    result.x = states[best].x;
    result.fun = states[best].f;
    result.success = states[best].converged;
    return result;
  };

  std::vector<std::optional<Model>> entries(plans.size());
  std::vector<std::optional<Model>> screened(plans.size());
  // Exceptions from a job are rethrown here in job order, as the serial loop would have.
  const auto forEach = [&](std::size_t count, const std::function<void(std::size_t)>& fn) {
    std::vector<std::exception_ptr> errors(count);
    parallel_for(count, [&](std::size_t job) {
      try { fn(job); }
      catch (...) { errors[job] = std::current_exception(); }
    });
    for (const auto& error : errors)
      if (error) std::rethrow_exception(error);
  };
  std::vector<std::size_t> nonlinear;
  for (std::size_t index = 0; index < plans.size(); ++index)
    if (plans[index].family == "smooth")
      entries[index] = modelOf(plans[index], Eigen::VectorXd(), true);
    else
      nonlinear.push_back(index);
  // One job per (plan, start); costliest plans (more basis functions) first.
  std::stable_sort(nonlinear.begin(), nonlinear.end(),
                   [&](std::size_t a, std::size_t b) { return plans[a].basis > plans[b].basis; });
  std::vector<std::vector<LbfgsState>> states(plans.size());
  std::vector<std::pair<std::size_t, std::size_t>> jobs;
  for (std::size_t index : nonlinear)
  {
    for (auto& start : startsFor(plans[index]))
    {
      LbfgsState state;
      state.x = std::move(start);
      states[index].push_back(std::move(state));
      jobs.emplace_back(index, states[index].size() - 1);
    }
  }
  forEach(jobs.size(), [&](std::size_t job) {
    const auto [index, start] = jobs[job];
    lbfgsContinue(evaluatorFor(plans[index]), states[index][start], screen_iterations, 1e-10, 7.0);
  });
  forEach(nonlinear.size(), [&](std::size_t job) {
    const std::size_t index = nonlinear[job];
    const LbfgsResult trial = bestOf(states[index]);
    screened[index] = modelOf(plans[index], trial.x, trial.success);
  });
  double incumbent = std::numeric_limits<double>::infinity();
  for (const auto& entry : entries)
    if (entry) incumbent = std::min(incumbent, entry->score);
  for (const auto& entry : screened)
    if (entry) incumbent = std::min(incumbent, entry->score);
  std::vector<std::size_t> refine;
  for (std::size_t index : nonlinear)
  {
    if (screened[index]->score <= incumbent + screen_margin) refine.push_back(index);
    else entries[index] = screened[index];
  }
  // Refinement resumes each start where its screening stopped: the same iterates as a fresh
  // run of full_iterations, without repeating the first screen_iterations.
  const bool resume = full_iterations >= screen_iterations;
  jobs.clear();
  for (std::size_t index : refine)
    for (std::size_t start = 0; start < states[index].size(); ++start) jobs.emplace_back(index, start);
  forEach(jobs.size(), [&](std::size_t job) {
    const auto [index, start] = jobs[job];
    LbfgsState& state = states[index][start];
    if (resume)
      lbfgsContinue(evaluatorFor(plans[index]), state, full_iterations - screen_iterations, 1e-10, 7.0);
    else
    {
      LbfgsState restart;
      restart.x = startsFor(plans[index])[start];
      lbfgsContinue(evaluatorFor(plans[index]), restart, full_iterations, 1e-10, 7.0);
      state = std::move(restart);
    }
  });
  forEach(refine.size(), [&](std::size_t job) {
    const std::size_t index = refine[job];
    const LbfgsResult trial = bestOf(states[index]);
    entries[index] = modelOf(plans[index], trial.x, trial.success);
  });
  JointFitResult result;
  double smooth_best = std::numeric_limits<double>::infinity();
  double fold_best = std::numeric_limits<double>::infinity();
  std::size_t chosen_index = 0;
  bool first_entry = true;
  for (std::size_t index = 0; index < plans.size(); ++index)
  {
    const Model& entry = *entries[index];
    PlanRecord record;
    record.family = entry.family;
    record.basis_size = entry.basis;
    record.smooth_degree = entry.smooth_degree;
    record.score = entry.score;
    record.rss = entry.rss;
    record.parameter_count = entry.parameter_count;
    record.effective_faces = entry.effective_faces;
    record.optimizer_success = entry.optimizer_success;
    result.records.push_back(record);
    if (entry.family == "smooth") smooth_best = std::min(smooth_best, entry.score);
    else fold_best = std::min(fold_best, entry.score);
    if (first_entry || entry.score < result.chosen.score)
    {
      result.chosen = entry;
      chosen_index = index;
      first_entry = false;
    }
  }
  (void)chosen_index;
  result.chosen.smooth_score = smooth_best;
  result.chosen.fold_score = fold_best;
  return result;
}
}  // namespace tpp::sr
