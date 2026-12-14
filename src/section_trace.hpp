// A local plane/mesh contour seeded at an interface station. No spatial-neighbour fallback.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include "mesh_io.hpp"
#include "curve_types.hpp"

namespace tpp
{
struct SectionTopology
{
  // Opposite face of each triangle edge: -1 = boundary, -2 = non-manifold.
  std::vector<std::array<int, 3>> across;
};

inline SectionTopology buildSectionTopology(const MeshTriangles& triangles)
{
  SectionTopology topology;
  topology.across.assign(triangles.size(), {-1, -1, -1});
  std::map<std::pair<int, int>, std::vector<std::pair<int, int>>> faces;
  for (std::size_t i = 0; i < triangles.size(); ++i)
    for (int e = 0; e < 3; ++e)
      faces[std::minmax(triangles[i][e], triangles[i][(e + 1) % 3])]
          .emplace_back(static_cast<int>(i), e);
  for (const auto& [edge, incident] : faces)
    if (incident.size() == 2)
    {
      topology.across[incident[0].first][incident[0].second] = incident[1].first;
      topology.across[incident[1].first][incident[1].second] = incident[0].first;
    }
    else if (incident.size() > 2)
      for (const auto& [face, local_edge] : incident)
        topology.across[face][local_edge] = -2;
  return topology;
}

// 0 = original vertex, 1 = crossing of an original edge, 2 = station, 3 = arc-window endpoint.
using SectionNodeKey = std::array<int, 3>;

struct SectionTrace
{
  bool valid = false;
  std::string reason = "no_contour";
  CurvePoint origin = CurvePoint::Zero();
  CurvePoint normal = CurvePoint::Zero();
  bool closed = false;
  std::vector<SectionNodeKey> nodes;
  std::vector<CurvePoint> points;  // ordered; a closed contour repeats its start
  std::vector<int> source_triangles;  // one per ordered segment
  std::vector<char> sides;            // a, b, u (pair transition), o (other labels)
  std::size_t station_index = 0;
  std::size_t visited_triangles = 0;
  double max_plane_error = 0.0;
};

inline SectionTrace traceSection(const pcl::PointCloud<pcl::PointNormal>::Ptr& cloud,
                                 const std::vector<int>& labels, const MeshTriangles& triangles,
                                 const SectionTopology& topology, const CurveStation& station,
                                 std::pair<int, int> pair, double half_length,
                                 bool restrict_labels = true, double tolerance = 1e-10)
{
  SectionTrace result;
  result.origin = station.center;
  if (!station.center.allFinite() || !station.dir.allFinite() || station.dir.norm() < 1e-12 ||
      !std::isfinite(half_length) || half_length <= 0.0 || labels.size() != cloud->size() ||
      topology.across.size() != triangles.size() || !std::isfinite(tolerance) || tolerance <= 0)
  {
    result.reason = "invalid_plane_or_extent";
    return result;
  }
  result.normal = station.dir.normalized();
  if (station.source_triangle < 0 || static_cast<std::size_t>(station.source_triangle) >= triangles.size())
  {
    result.reason = "invalid_source_triangle";
    return result;
  }
  const double eps = tolerance;
  const auto vertex = [&](int v) -> CurvePoint { return cloud->points[v].getVector3fMap().cast<double>(); };
  const auto allowed = [&](int ti) {
    if (!restrict_labels) return true;  // geometry continuation still follows original mesh edges
    for (int v : triangles[ti])
      if (labels[v] != pair.first && labels[v] != pair.second)
        return false;
    return true;
  };
  if (!allowed(station.source_triangle))
  {
    result.reason = "third_label_source";
    return result;
  }
  struct Hit
  {
    // 0 miss, 1 touching vertex, 2 segment, 3 coplanar face.
    int kind = 0;
    std::vector<SectionNodeKey> keys;
    std::vector<CurvePoint> points;
    char side = 'u';
  };
  const auto intersect = [&](int ti) {
    Hit hit;
    const auto& tri = triangles[ti];
    std::array<double, 3> distances;
    int on = 0;
    bool a = false, b = false, other = false;
    std::map<SectionNodeKey, CurvePoint> crossings;
    for (int i = 0; i < 3; ++i)
    {
      distances[i] = (vertex(tri[i]) - result.origin).dot(result.normal);
      a |= labels[tri[i]] == pair.first;
      b |= labels[tri[i]] == pair.second;
      other |= labels[tri[i]] != pair.first && labels[tri[i]] != pair.second;
      if (std::fabs(distances[i]) <= eps)
      {
        ++on;
        crossings.emplace(SectionNodeKey{0, tri[i], -1}, vertex(tri[i]) - distances[i] * result.normal);
      }
    }
    hit.side = other ? 'o' : a && b ? 'u' : a ? 'a' : 'b';
    if (on == 3)
    {
      hit.kind = 3;
      return hit;
    }
    for (int i = 0; i < 3; ++i)
    {
      const int j = (i + 1) % 3;
      if (std::fabs(distances[i]) <= eps || std::fabs(distances[j]) <= eps)
        continue;
      if ((distances[i] < 0.0) != (distances[j] < 0.0))
      {
        const auto edge = std::minmax(tri[i], tri[j]);
        const CurvePoint va = vertex(edge.first), vb = vertex(edge.second);
        const double da = (va - result.origin).dot(result.normal);
        const double db = (vb - result.origin).dot(result.normal);
        crossings.emplace(SectionNodeKey{1, edge.first, edge.second}, va + da / (da - db) * (vb - va));
      }
    }
    for (const auto& [key, point] : crossings)
    {
      hit.keys.push_back(key);
      hit.points.push_back(point);
    }
    hit.kind = static_cast<int>(hit.keys.size());
    // When the plane lies on a mesh edge, both incident faces contribute the same segment.
    // Classify that segment by its edge labels so the duplicate faces agree.
    if (on == 2 && hit.kind == 2)
    {
      const int la = labels[hit.keys[0][1]], lb = labels[hit.keys[1][1]];
      hit.side = (la != pair.first && la != pair.second) ||
                 (lb != pair.first && lb != pair.second) ? 'o' :
                 la == lb ? (la == pair.first ? 'a' : 'b') : 'u';
    }
    return hit;
  };
  const Hit seed = intersect(station.source_triangle);
  if (seed.kind == 0 || seed.kind == 3)
  {
    result.reason = seed.kind == 3 ? "coplanar_source" : "source_not_intersected";
    return result;
  }
  SectionNodeKey root = {2, station.source_triangle, 0};
  if (seed.kind == 1)
  {
    if ((seed.points[0] - result.origin).norm() > eps)
    {
      result.reason = "station_outside_source_cut";
      return result;
    }
    root = seed.keys[0];
  }
  else
  {
    const CurvePoint delta = seed.points[1] - seed.points[0];
    const double fraction = delta.squaredNorm() > eps * eps ?
        (result.origin - seed.points[0]).dot(delta) / delta.squaredNorm() : 0.0;
    if (fraction < -eps || fraction > 1.0 + eps ||
        (seed.points[0] + fraction * delta - result.origin).norm() > eps)
    {
      result.reason = "station_outside_source_cut";
      return result;
    }
    for (std::size_t k = 0; k < seed.points.size(); ++k)
      if ((seed.points[k] - result.origin).norm() <= eps)
        root = seed.keys[k];
  }

  using EdgeKey = std::pair<SectionNodeKey, SectionNodeKey>;
  const auto edge_key = [](SectionNodeKey a, SectionNodeKey b) -> EdgeKey {
    return a < b ? EdgeKey{a, b} : EdgeKey{b, a};
  };
  struct Segment { int triangle; char side; };
  std::map<SectionNodeKey, CurvePoint> positions;
  std::map<EdgeKey, Segment> segments;
  std::map<SectionNodeKey, std::string> problems;
  const auto insert = [&](SectionNodeKey a, const CurvePoint& pa, SectionNodeKey b,
                          const CurvePoint& pb, int ti, char side) {
    if (a == b || (pa - pb).norm() <= eps)
      return;
    positions.emplace(a, pa); positions.emplace(b, pb);
    segments.emplace(edge_key(a, b), Segment{ti, side});
  };
  std::vector<std::pair<int, SectionNodeKey>> pending = {{station.source_triangle, root}};
  std::set<int> visited;
  for (std::size_t head = 0; head < pending.size(); ++head)
  {
    const auto [ti, entry] = pending[head];
    if (!allowed(ti))
      continue;  // never pass through a third-label triangle
    const Hit hit = intersect(ti);
    if (hit.kind == 3)
    {
      problems[entry] = "coplanar_face";
      continue;
    }
    if (!visited.insert(ti).second || hit.kind == 0)
      continue;
    if (hit.kind == 2)
    {
      if (root[0] == 2 && edge_key(hit.keys[0], hit.keys[1]) == edge_key(seed.keys[0], seed.keys[1]))
      {
        insert(hit.keys[0], hit.points[0], root, result.origin, ti, hit.side);
        insert(root, result.origin, hit.keys[1], hit.points[1], ti, hit.side);
      }
      else
        insert(hit.keys[0], hit.points[0], hit.keys[1], hit.points[1], ti, hit.side);
    }
    for (std::size_t k = 0; k < hit.keys.size(); ++k)
    {
      if ((hit.points[k] - result.origin).norm() > half_length + eps)
        continue;  // a contour route inside the arc window cannot reach this endpoint
      const auto& key = hit.keys[k];
      if (key[0] == 1)
      {
        const auto& tri = triangles[ti];
        for (int e = 0; e < 3; ++e)
          if (std::make_pair(std::min(tri[e], tri[(e + 1) % 3]), std::max(tri[e], tri[(e + 1) % 3])) == std::make_pair(key[1], key[2]))
          {
            const int next = topology.across[ti][e];
            if (next == -2)
              problems[key] = "non_manifold_edge";
            else if (next >= 0)
              pending.emplace_back(next, key);
          }
      }
      else
      {
        // A cut exactly through a vertex continues only around its edge-connected face fan.
        // Faces that merely share a vertex ID across a disconnected fan are not a shortcut.
        const int vertex_id = key[1];
        std::vector<int> fan = {ti};
        std::set<int> fan_seen = {ti};
        for (std::size_t f = 0; f < fan.size(); ++f)
        {
          const auto& tri = triangles[fan[f]];
          for (int e = 0; e < 3; ++e)
            if (tri[e] == vertex_id || tri[(e + 1) % 3] == vertex_id)
            {
              const int next = topology.across[fan[f]][e];
              if (next == -2)
                problems[key] = "non_manifold_vertex";
              else if (next >= 0 && allowed(next) && fan_seen.insert(next).second)
              {
                fan.push_back(next);
                pending.emplace_back(next, key);
              }
            }
        }
      }
    }
  }
  result.visited_triangles = visited.size();
  if (segments.empty() || positions.find(root) == positions.end())
    return result;
  positions[root] = result.origin;

  std::map<SectionNodeKey, std::size_t> indices;
  std::vector<SectionNodeKey> keys;
  std::vector<CurvePoint> points;
  for (const auto& [key, point] : positions)
  {
    indices.emplace(key, keys.size()); keys.push_back(key); points.push_back(point);
  }
  using Link = std::pair<std::size_t, std::size_t>;
  std::vector<std::vector<Link>> adjacency(keys.size());
  std::vector<EdgeKey> edge_keys;
  std::vector<Segment> edge_sources;
  for (const auto& [edge, source] : segments)
  {
    const auto a = indices.at(edge.first), b = indices.at(edge.second), id = edge_keys.size();
    adjacency[a].emplace_back(b, id); adjacency[b].emplace_back(a, id);
    edge_keys.push_back(edge); edge_sources.push_back(source);
  }
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> distance(keys.size(), inf);
  using Node = std::pair<double, std::size_t>;
  std::priority_queue<Node, std::vector<Node>, std::greater<Node>> queue;
  distance[indices.at(root)] = 0.0;
  queue.emplace(0.0, indices.at(root));
  while (!queue.empty())
  {
    const auto [d, i] = queue.top(); queue.pop();
    if (d > distance[i]) continue;
    for (const auto& [j, edge] : adjacency[i])
    {
      const double candidate = d + (points[j] - points[i]).norm();
      if (candidate <= half_length && candidate < distance[j])
      {
        distance[j] = candidate;
        queue.emplace(candidate, j);
      }
    }
  }
  for (const auto& [key, reason] : problems)
  {
    const auto it = indices.find(key);
    if (it != indices.end() && distance[it->second] < half_length - eps)
    {
      result.reason = reason;
      return result;
    }
  }

  // Clip by contour arc distance from the station. A long connected route around a fold cannot
  // bring a nearby back surface into the local section window.
  std::map<SectionNodeKey, CurvePoint> clipped_points;
  std::map<EdgeKey, Segment> clipped_edges;
  for (std::size_t e = 0; e < edge_keys.size(); ++e)
  {
    const auto a = indices.at(edge_keys[e].first), b = indices.at(edge_keys[e].second);
    const double length = (points[b] - points[a]).norm();
    std::vector<std::pair<double, double>> intervals;
    if (distance[a] < half_length)
      intervals.emplace_back(0.0, std::min(1.0, (half_length - distance[a]) / length));
    if (distance[b] < half_length)
      intervals.emplace_back(std::max(0.0, 1.0 - (half_length - distance[b]) / length), 1.0);
    std::sort(intervals.begin(), intervals.end());
    if (intervals.size() == 2 && intervals[0].second >= intervals[1].first)
      intervals = {{intervals[0].first, intervals[1].second}};
    for (const auto& [lo, hi] : intervals)
    {
      if ((hi - lo) * length <= eps) continue;
      const auto key_at = [&](double fraction, int end) {
        if (fraction * length <= eps) return keys[a];
        if ((1.0 - fraction) * length <= eps) return keys[b];
        return SectionNodeKey{3, static_cast<int>(e), end};
      };
      const auto ka = key_at(lo, 0), kb = key_at(hi, 1);
      clipped_points.emplace(ka, points[a] + lo * (points[b] - points[a]));
      clipped_points.emplace(kb, points[a] + hi * (points[b] - points[a]));
      clipped_edges.emplace(edge_key(ka, kb), edge_sources[e]);
    }
  }
  std::map<SectionNodeKey, std::vector<SectionNodeKey>> links;
  for (const auto& [edge, source] : clipped_edges)
  {
    links[edge.first].push_back(edge.second); links[edge.second].push_back(edge.first);
  }
  if (links.find(root) == links.end()) return result;
  SectionNodeKey start = root;
  bool endpoint = false;
  for (const auto& [key, neighbours] : links)
  {
    if (neighbours.size() > 2)
    {
      result.reason = "branching_contour";
      return result;
    }
    if (!endpoint && neighbours.size() == 1)
    {
      start = key; endpoint = true;
    }
  }
  std::set<EdgeKey> used;
  auto current = start;
  result.nodes.push_back(current); result.points.push_back(clipped_points.at(current));
  while (true)
  {
    bool found = false;
    for (const auto& next : links.at(current))
    {
      const auto edge = edge_key(current, next);
      if (!used.insert(edge).second) continue;
      result.source_triangles.push_back(clipped_edges.at(edge).triangle);
      result.sides.push_back(clipped_edges.at(edge).side);
      current = next;
      result.nodes.push_back(current); result.points.push_back(clipped_points.at(current));
      found = true;
      break;
    }
    if (!found || current == start) break;
  }
  if (used.size() != clipped_edges.size())
  {
    result.reason = "disconnected_contour";
    return result;
  }
  const auto root_it = std::find(result.nodes.begin(), result.nodes.end(), root);
  if (root_it == result.nodes.end()) return result;
  result.station_index = static_cast<std::size_t>(root_it - result.nodes.begin());
  result.points[result.station_index] = result.origin;
  result.closed = current == start;
  for (const auto& p : result.points)
    result.max_plane_error = std::max(result.max_plane_error, std::fabs((p - result.origin).dot(result.normal)));
  result.valid = true;
  result.reason = "ok";
  return result;
}
}  // namespace tpp
