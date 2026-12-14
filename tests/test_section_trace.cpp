#include <iostream>
#include <stdexcept>

#include "section_trace.hpp"

namespace
{
using Vec = tpp::CurvePoint;
using Cloud = pcl::PointCloud<pcl::PointNormal>;

void require(bool condition, const std::string& message)
{
  if (!condition) throw std::runtime_error(message);
}

struct Fixture
{
  Cloud::Ptr cloud{new Cloud};
  std::vector<int> labels;
  tpp::MeshTriangles triangles;
  void ribbon(double dz)
  {
    const int base = static_cast<int>(cloud->size());
    const std::array<std::array<double, 2>, 6> across =
        {{{-.02, 0}, {-.01, 0}, {-.001, 0}, {0, .001}, {0, .01}, {0, .02}}};
    for (int y = 0; y < 3; ++y)
      for (int x = 0; x < 6; ++x)
      {
        pcl::PointNormal p;
        p.x = static_cast<float>(across[x][0]); p.y = static_cast<float>(.01 * y);
        p.z = static_cast<float>(across[x][1] + dz);
        p.normal_x = x < 3 ? 0 : -1; p.normal_y = 0; p.normal_z = x < 3 ? 1 : 0;
        cloud->push_back(p); labels.push_back(x < 3 ? 0 : 1);
      }
    for (int y = 0; y < 2; ++y)
      for (int x = 0; x < 5; ++x)
      {
        const int a = base + y * 6 + x;
        triangles.push_back({a, a + 1, a + 6});
        triangles.push_back({a + 1, a + 7, a + 6});
      }
  }
};

bool onTriangle(const Vec& p, const tpp::MeshTriangles& tris, int face, const Cloud::Ptr& cloud)
{
  const Vec a = cloud->points[tris[face][0]].getVector3fMap().cast<double>();
  const Vec u = cloud->points[tris[face][1]].getVector3fMap().cast<double>() - a;
  const Vec v = cloud->points[tris[face][2]].getVector3fMap().cast<double>() - a;
  const Vec n = u.cross(v);
  if (n.norm() < 1e-15) return false;
  if (std::fabs((p - a).dot(n.normalized())) > 1e-8) return false;
  const double det = u.dot(u) * v.dot(v) - u.dot(v) * u.dot(v);
  const double x = ((p - a).dot(u) * v.dot(v) - (p - a).dot(v) * u.dot(v)) / det;
  const double y = ((p - a).dot(v) * u.dot(u) - (p - a).dot(u) * u.dot(v)) / det;
  return x >= -1e-7 && y >= -1e-7 && x + y <= 1.0 + 1e-7;
}

void validate(const Fixture& fixture, const tpp::CurveStation& station,
              const tpp::SectionTrace& trace, double half_length, int max_face)
{
  require(trace.valid, "Expected a valid contour: " + trace.reason);
  require((trace.origin - station.center).norm() == 0.0, "The cutting plane must not be relocated");
  require((trace.points[trace.station_index] - station.center).norm() == 0.0,
          "The ordered contour must explicitly contain the station");
  require(trace.points.size() == trace.source_triangles.size() + 1 &&
          trace.sides.size() == trace.source_triangles.size(), "Provenance must align with contour segments");
  require(trace.max_plane_error < 1e-9, "Contour points must lie on the original cutting plane");
  double lo = 0, hi = 0;
  for (std::size_t i = 0; i + 1 < trace.points.size(); ++i)
  {
    const int face = trace.source_triangles[i];
    require(face >= 0 && face < max_face, "A nearby other sheet must never contribute a triangle");
    require(onTriangle(trace.points[i], fixture.triangles, face, fixture.cloud) &&
            onTriangle(trace.points[i + 1], fixture.triangles, face, fixture.cloud),
            "Every segment must belong to its recorded source triangle");
    const double length = (trace.points[i + 1] - trace.points[i]).norm();
    (i < trace.station_index ? lo : hi) += length;
  }
  require(lo <= half_length + 1e-8 && hi <= half_length + 1e-8,
          "Contour extent must be bounded by arc distance on either side of the station");
}

tpp::CurveStation stationOn(const Fixture& fixture, double y)
{
  tpp::CurveStation st;
  st.center = Vec(-.0005, y, .0005); st.dir = Vec::UnitY();
  st.source_triangle = 5;
  return st;
}

void nearbySheetsAndFixedPlane()
{
  Fixture f; f.ribbon(0); f.ribbon(.00001);
  const auto topology = tpp::buildSectionTopology(f.triangles);
  const auto st = stationOn(f, .0075);
  auto trace = tpp::traceSection(f.cloud, f.labels, f.triangles, topology, st, {0, 1}, .01);
  validate(f, st, trace, .01, 20);
  for (const auto& p : trace.points)
    require(std::fabs(p.y() - .0075) < 1e-12, "A plane between vertex rows must remain at its station Y");
  const auto short_trace = tpp::traceSection(f.cloud, f.labels, f.triangles, topology, st, {0, 1}, .003);
  validate(f, st, short_trace, .003, 20);
  double length = 0;
  for (std::size_t i = 1; i < short_trace.points.size(); ++i)
    length += (short_trace.points[i] - short_trace.points[i - 1]).norm();
  require(std::fabs(length - .006) < 1e-8, "A large source triangle must be clipped rather than omitted");
}

void meshEdgeAndVertexCuts()
{
  Fixture f; f.ribbon(0);
  const auto topology = tpp::buildSectionTopology(f.triangles);
  auto st = stationOn(f, .01);
  st.center = .5 * (f.cloud->points[8].getVector3fMap().cast<double>() +
                     f.cloud->points[9].getVector3fMap().cast<double>());
  const auto on_edge = tpp::traceSection(f.cloud, f.labels, f.triangles, topology, st, {0, 1}, .01);
  validate(f, st, on_edge, .01, 20);
  require(std::find(on_edge.sides.begin(), on_edge.sides.end(), 'a') != on_edge.sides.end() &&
          std::find(on_edge.sides.begin(), on_edge.sides.end(), 'b') != on_edge.sides.end(),
          "A plane on a mesh row must continue through its vertex fans to both flanks");
  st.center = f.cloud->points[8].getVector3fMap().cast<double>();
  const auto on_vertex = tpp::traceSection(f.cloud, f.labels, f.triangles, topology, st, {0, 1}, .01);
  validate(f, st, on_vertex, .01, 20);
}

void connectionOutsideThePlane()
{
  Fixture f; f.ribbon(0); f.ribbon(.00001);
  // Join the sheets only at Y=0.02. The whole mesh is connected, but its two Y=0.0075
  // cross-sections are not. Even an oversized search window must not pull in the other sheet.
  for (int x = 0; x < 5; ++x)
  {
    const int a = 12 + x, b = 30 + x;
    f.triangles.push_back({a, a + 1, b});
    f.triangles.push_back({a + 1, b + 1, b});
  }
  const auto topology = tpp::buildSectionTopology(f.triangles);
  const auto st = stationOn(f, .0075);
  validate(f, st, tpp::traceSection(f.cloud, f.labels, f.triangles, topology, st, {0, 1}, .1), .1, 20);
}

void sectionsCrossOtherLabels()
{
  Fixture f; f.ribbon(0); f.ribbon(.00001);
  for (int row=0; row<3; ++row)
    for (int x=4; x<6; ++x) f.labels[row*6+x]=2;
  const auto topology=tpp::buildSectionTopology(f.triangles);
  for (bool edge_cut : {false,true}) {
    auto st=stationOn(f,.0075);
    if (edge_cut) st.center=.5*(f.cloud->points[8].getVector3fMap().cast<double>()+
                                f.cloud->points[9].getVector3fMap().cast<double>());
    const auto trace=tpp::traceSection(f.cloud,f.labels,f.triangles,topology,st,{0,1},.03,false);
    validate(f,st,trace,.03,20);
    require(std::find(trace.sides.begin(),trace.sides.end(),'o')!=trace.sides.end(),
            "Full mesh contours must include and identify third-label geometry");
    double max_z=-1;
    for(const auto& p:trace.points) max_z=std::max(max_z,p.z());
    require(max_z>.019, "The contour must continue past the pair's patch boundary");
    for(std::size_t i=0;i<trace.sides.size();++i) {
      const auto& tri=f.triangles[trace.source_triangles[i]];
      if(f.labels[tri[0]]==2 && f.labels[tri[1]]==2 && f.labels[tri[2]]==2)
        require(trace.sides[i]=='o', "Pure third-label faces must not be called side B");
    }
  }
}

void failuresHaveNoFallback()
{
  Fixture f; f.ribbon(0); f.ribbon(.005);
  const auto topology = tpp::buildSectionTopology(f.triangles);
  auto st = stationOn(f, .0075);
  st.center.z() += .005;  // on the other sheet, while still claiming the first source triangle
  auto result = tpp::traceSection(f.cloud, f.labels, f.triangles, topology, st, {0, 1}, .01);
  require(!result.valid && result.reason == "station_outside_source_cut",
          "Invalid provenance must not be repaired by selecting a nearby surface");
  st = stationOn(f, .0075); st.source_triangle = -1;
  require(tpp::traceSection(f.cloud, f.labels, f.triangles, topology, st, {0, 1}, .01).reason ==
          "invalid_source_triangle", "Missing provenance must be explicit");
  st = stationOn(f, .0075); st.center = f.cloud->points[0].getVector3fMap().cast<double>();
  st.dir = Vec::UnitZ(); st.source_triangle = 0;
  require(tpp::traceSection(f.cloud, f.labels, f.triangles, topology, st, {0, 1}, .01).reason ==
          "coplanar_source", "A coplanar source face has no unique 1D contour");
  auto labels = f.labels; labels[3] = 2; st = stationOn(f, .0075);
  require(tpp::traceSection(f.cloud, labels, f.triangles, topology, st, {0, 1}, .01).reason ==
          "third_label_source", "A third-label source must not acquire a different interface");
}

void nonManifoldIsReported()
{
  Fixture f;
  for (const auto& xyz : {Vec(-1, 0, 0), Vec(1, 0, 0), Vec(0, 1, 0), Vec(0, -1, 0), Vec(0, 0, 1)})
  {
    pcl::PointNormal p; p.x = xyz.x(); p.y = xyz.y(); p.z = xyz.z();
    f.cloud->push_back(p); f.labels.push_back(0);
  }
  f.labels[1] = 1; f.triangles = {{0, 1, 2}, {0, 1, 3}, {0, 1, 4}};
  tpp::CurveStation st; st.center = Vec::Zero(); st.dir = Vec::UnitY(); st.source_triangle = 0;
  const auto result = tpp::traceSection(f.cloud, f.labels, f.triangles,
                                       tpp::buildSectionTopology(f.triangles), st, {0, 1}, 2.0);
  require(!result.valid && result.reason.find("non_manifold") == 0,
          "A non-manifold continuation must be reported instead of selecting an arbitrary branch");
}

void closedContourAndArcWindow()
{
  Fixture f;
  constexpr int n = 16;
  for (int row = 0; row < 2; ++row)
    for (int i = 0; i < n; ++i)
    {
      const double angle = 2 * M_PI * i / n;
      pcl::PointNormal p;
      p.x = .01 * std::cos(angle); p.y = row == 0 ? -1 : 1; p.z = .01 * std::sin(angle);
      f.cloud->push_back(p); f.labels.push_back(i < 8 ? 0 : 1);
    }
  for (int i = 0; i < n; ++i)
  {
    const int j = (i + 1) % n;
    f.triangles.push_back({i, j, i + n});
    f.triangles.push_back({j, j + n, i + n});
  }
  tpp::CurveStation st;
  st.center = .5 * (f.cloud->points[8].getVector3fMap().cast<double>() +
                     f.cloud->points[23].getVector3fMap().cast<double>());
  st.dir = Vec::UnitY(); st.source_triangle = 14;
  const auto topology = tpp::buildSectionTopology(f.triangles);
  const auto closed = tpp::traceSection(f.cloud, f.labels, f.triangles, topology, st, {0, 1}, .1);
  validate(f, st, closed, .1, 32);
  require(closed.closed && closed.source_triangles.size() == 32,
          "A closed cut must keep its complete loop and face provenance");
  const auto local = tpp::traceSection(f.cloud, f.labels, f.triangles, topology, st, {0, 1}, .01);
  validate(f, st, local, .01, 32);
  require(!local.closed, "The local arc window must stop before tracing around the whole cylinder");
}
}  // namespace

int main()
{
  try
  {
    nearbySheetsAndFixedPlane(); meshEdgeAndVertexCuts(); connectionOutsideThePlane();
    sectionsCrossOtherLabels(); failuresHaveNoFallback(); nonManifoldIsReported(); closedContourAndArcWindow();
    std::cout << "Fixed-plane topology section checks passed\n";
  }
  catch (const std::exception& e)
  {
    std::cerr << e.what() << '\n'; return 1;
  }
}
