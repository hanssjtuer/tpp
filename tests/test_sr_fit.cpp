// C++ parity tests for the joint normal-transition fit and interface support: model selection,
// transition location, winding invariance and mesh-distance endcaps.
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "sr_geometry.hpp"

namespace
{
namespace sr = tpp::sr;

void require(bool condition, const std::string& message)
{
  if (!condition) throw std::runtime_error(message);
}

struct Synthetic
{
  std::vector<double> s, r;
  std::vector<Eigen::Vector3d> normals;
  std::vector<double> areas;
};

// Same grid and normal families as the reference Python model-selection tests.
Synthetic data(const std::string& kind, bool curved = false, bool flip = false)
{
  Synthetic out;
  const int ns = 24, nr = 30;
  for (int i = 0; i < ns; ++i)
    for (int j = 0; j < nr; ++j)
    {
      const double s = static_cast<double>(i) / (ns - 1);
      const double r = static_cast<double>(j) / (nr - 1);
      const double center = curved ? .46 + .12 * std::sin(2 * M_PI * s) : .46;
      double theta = 0.0;
      if (kind == "sharp")
        theta = r < center ? 0.0 : M_PI / 2;
      else if (kind == "round")
        theta = std::clamp((r - center) / .35 + .5, 0.0, 1.0) * M_PI / 2;
      Eigen::Vector3d normal(std::sin(theta), 0.0, std::cos(theta));
      if (flip && (static_cast<int>(out.s.size()) % 3) == 0) normal = -normal;
      out.s.push_back(s);
      out.r.push_back(r);
      out.normals.push_back(normal);
      out.areas.push_back(1.0);
    }
  return out;
}

double centre(const sr::Model& model, double s) { return sr::centerAt(model, s); }

void modelSelection()
{
  {
    const Synthetic sample = data("flat");
    const auto fit = sr::fitJoint(sample.s, sample.r, sample.normals, sample.areas, .01, {1, 2, 4});
    require(fit.chosen.family == "smooth", "flat surface must not be forced to have a fold");
    require(fit.chosen.smooth_degree == 0, "flat surface must select the constant smooth model");
  }
  {
    const Synthetic sample = data("sharp");
    const auto fit = sr::fitJoint(sample.s, sample.r, sample.normals, sample.areas, .004, {1, 2, 4});
    require(fit.chosen.family == "sharp", "sharp transition must be selected");
    require(std::fabs(centerAt(fit.chosen, .5) - .46) < .04, "sharp transition centre is wrong");
  }
  {
    const Synthetic sample = data("round");
    const auto fit = sr::fitJoint(sample.s, sample.r, sample.normals, sample.areas, .006, {1, 2, 4});
    require(fit.chosen.family == "round", "finite-width transition must be selected");
    require(std::fabs(centerAt(fit.chosen, .5) - .46) < .05, "round transition centre is wrong");
  }
  {
    const Synthetic sample = data("sharp", true);
    const auto fit = sr::fitJoint(sample.s, sample.r, sample.normals, sample.areas, .006, {1, 2, 4, 8});
    require(fit.chosen.family != "smooth", "curved fold must not collapse to the smooth family");
    std::vector<double> error;
    for (int i = 0; i < 21; ++i)
    {
      const double t = static_cast<double>(i) / 20;
      error.push_back(std::fabs(centerAt(fit.chosen, t) - (.46 + .12 * std::sin(2 * M_PI * t))));
    }
    std::sort(error.begin(), error.end());
    require(error[error.size() / 2] < .04, "joint curve must follow longitudinal change");
  }
  {
    const Synthetic sample = data("round");
    const auto fit = sr::fitJoint(sample.s, sample.r, sample.normals, sample.areas, .006, {1, 2});
    const Synthetic flipped = data("round", false, true);
    const auto other =
      sr::fitJoint(flipped.s, flipped.r, flipped.normals, flipped.areas, .006, {1, 2});
    require(fit.chosen.family == other.chosen.family, "winding must not change the family");
    require(std::fabs(centerAt(fit.chosen, .2) - centerAt(other.chosen, .2)) < 1e-7,
            "winding must not move the transition");
    require(std::fabs(centerAt(fit.chosen, .8) - centerAt(other.chosen, .8)) < 1e-7,
            "winding must not move the transition");
  }
}

// The fitted flank normals are the axes of the fitted directors: side a is (0,0,1), side b is
// (1,0,0) in the synthetic grid, whatever the sign of the input normals.
void fittedFlankNormals()
{
  for (const bool flip : {false, true})
    for (const char* kind : {"sharp", "round"})
    {
      const Synthetic sample = data(kind, false, flip);
      const auto fit = sr::fitJoint(sample.s, sample.r, sample.normals, sample.areas, .006, {1, 2});
      Eigen::Vector3d a, b;
      require(sr::flankAxes(fit.chosen, .5, a, b), "a fold model must give both flank normals");
      require(std::abs(a.dot(Eigen::Vector3d::UnitZ())) > .999 && std::abs(b.dot(Eigen::Vector3d::UnitX())) > .999,
              "fitted flank normals must recover both sides");
    }
  const Synthetic flat = data("flat");
  const auto fit = sr::fitJoint(flat.s, flat.r, flat.normals, flat.areas, .01, {1, 2});
  Eigen::Vector3d a, b;
  require(!sr::flankAxes(fit.chosen, .5, a, b), "a smooth model has no flanks");
  // Director round trip.
  for (const Eigen::Vector3d n : {Eigen::Vector3d(.3, -.5, .81), Eigen::Vector3d(0, 0, 1), Eigen::Vector3d(-1, 1, 0)})
  {
    const Eigen::Vector3d u = n.normalized();
    const double x = u.x(), y = u.y(), z = u.z();
    const double v[5] = {(x * x - y * y) / std::sqrt(2.0), (x * x + y * y - 2 * z * z) / std::sqrt(6.0),
                         std::sqrt(2.0) * x * y, std::sqrt(2.0) * x * z, std::sqrt(2.0) * y * z};
    require(std::abs(std::abs(sr::directorAxis(v).dot(u)) - 1) < 1e-12, "director axis must return the normal");
  }
}

struct SupportFixture
{
  std::vector<Eigen::Vector3d> points;
  tpp::MeshTriangles triangles;
  std::vector<int> labels;
  sr::MeshGraph graph;
};

SupportFixture seedFixture()
{
  SupportFixture fixture;
  for (int i = 0; i < 11; ++i)
    for (int j = 0; j < 8; ++j)
      fixture.points.emplace_back(i * .006, j * .006, 0.0);
  for (int i = 0; i < 10; ++i)
    for (int j = 0; j < 7; ++j)
    {
      const int k = 8 * i + j;
      fixture.triangles.push_back({k, k + 8, k + 1});
      fixture.triangles.push_back({k + 1, k + 8, k + 9});
    }
  fixture.labels.resize(88);
  for (int i = 0; i < 11; ++i)
    for (int j = 0; j < 8; ++j) fixture.labels[static_cast<std::size_t>(8 * i + j)] = j < 4 ? 0 : 1;
  fixture.labels[8 * 4 + 5] = 2;
  std::vector<std::array<int, 2>> edges;
  sr::meshEdges(fixture.triangles, edges);
  std::vector<double> lengths(edges.size());
  for (std::size_t e = 0; e < edges.size(); ++e)
    lengths[e] = (fixture.points[static_cast<std::size_t>(edges[e][0])] -
                  fixture.points[static_cast<std::size_t>(edges[e][1])]).norm();
  fixture.graph = sr::buildMeshGraph(fixture.points.size(), edges, lengths);
  return fixture;
}

void seedBodyAndEndcaps()
{
  SupportFixture fixture = seedFixture();
  std::vector<int> core;
  for (std::size_t f = 0; f < fixture.triangles.size(); ++f)
  {
    bool inside = true, transverse = true;
    for (int vertex : fixture.triangles[f])
    {
      const int i = vertex / 8, j = vertex % 8;
      inside = inside && i >= 1 && i <= 9;
      transverse = transverse && (j == 3 || j == 4);
    }
    if (inside && transverse) core.push_back(static_cast<int>(f));
  }
  std::set<int> member_set;
  for (int face : core)
    for (int vertex : fixture.triangles[static_cast<std::size_t>(face)]) member_set.insert(vertex);
  const std::vector<int> members(member_set.begin(), member_set.end());
  const auto support = sr::interfaceSupport(fixture.points, fixture.triangles, fixture.labels,
                                            members, core, {0, 1}, fixture.graph);
  require(support.report.ends.size() == 2, "seed body must expose exactly two ends");
  std::set<int> middle;
  for (int face : support.faces)
    for (int vertex : fixture.triangles[static_cast<std::size_t>(face)]) middle.insert(vertex);
  std::set<int> row;
  for (int vertex : middle)
    if (vertex / 8 == 5) row.insert(vertex % 8);
  require(row == std::set<int>({3, 4}), "middle of the seed body must not grow");
  require(middle.count(8 * 4 + 5) == 0, "off-pair vertex must stay outside the band");
  require(support.roles.count(8 * 4 + 5) == 0, "off-pair vertex must not receive a role");
  require(middle.size() > member_set.size(), "both ends must contribute cap vertices");
}

void meshDistanceEndcaps()
{
  SupportFixture fixture;
  for (int x = 0; x < 8; ++x)
    for (int y = 0; y < 2; ++y) fixture.points.emplace_back(x * .006, y * .001, 0.0);
  for (int i = 0; i < 14; i += 2)
  {
    fixture.triangles.push_back({i, i + 2, i + 1});
    fixture.triangles.push_back({i + 1, i + 2, i + 3});
  }
  fixture.labels.assign(16, 7);
  for (int i = 4; i < 12; ++i) fixture.labels[static_cast<std::size_t>(i)] = (i % 2 == 0) ? 0 : 1;
  std::vector<std::array<int, 2>> edges;
  sr::meshEdges(fixture.triangles, edges);
  std::vector<double> lengths(edges.size());
  for (std::size_t e = 0; e < edges.size(); ++e)
    lengths[e] = (fixture.points[static_cast<std::size_t>(edges[e][0])] -
                  fixture.points[static_cast<std::size_t>(edges[e][1])]).norm();
  fixture.graph = sr::buildMeshGraph(fixture.points.size(), edges, lengths);
  std::vector<int> members;
  for (int v = 4; v < 12; ++v) members.push_back(v);
  std::vector<int> faces;
  for (int f = 4; f < 10; ++f) faces.push_back(f);
  const auto support = sr::interfaceSupport(fixture.points, fixture.triangles, fixture.labels,
                                            members, faces, {0, 1}, fixture.graph);
  require(support.faces == std::vector<int>({2, 3, 4, 5, 6, 7, 8, 9, 10, 11}),
          "endcaps must grow exactly one triangle past the body");
  require(support.roles == std::map<int, int>({{2, 0}, {3, 1}, {12, 0}, {13, 1}}),
          "local roles must label the cap third vertices");
  require(support.report.ends.size() == 2, "endcap report must list two ends");
  const auto body = sr::interfaceSupport(fixture.points, fixture.triangles, fixture.labels,
                                         members, {4, 9}, {0, 1}, fixture.graph);
  require(body.faces == std::vector<int>({4, 9}), "ambiguous body must stay unchanged");
  require(body.roles.empty() && body.report.ends.empty(), "ambiguous body must not add caps");
}
}  // namespace

int main()
try
{
  modelSelection();
  fittedFlankNormals();
  seedBodyAndEndcaps();
  meshDistanceEndcaps();
  std::cout << "SR fit/support tests passed\n";
  return 0;
}
catch (const std::exception& error)
{
  std::cerr << "SR fit/support test failed: " << error.what() << '\n';
  return 1;
}
