#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "seam.hpp"

namespace
{
using Cloud = pcl::PointCloud<pcl::PointNormal>;

Cloud::Ptr cloudOf(std::initializer_list<std::array<float, 3>> points)
{
  Cloud::Ptr cloud(new Cloud);
  for (const auto& xyz : points)
  {
    pcl::PointNormal p;
    p.x = xyz[0]; p.y = xyz[1]; p.z = xyz[2];
    p.normal_x = 0; p.normal_y = 0; p.normal_z = 1;
    cloud->push_back(p);
  }
  return cloud;
}

void require(bool condition, const std::string& message)
{
  if (!condition)
    throw std::runtime_error(message);
}

const tpp::SeamBand& pairBand(const std::vector<tpp::SeamBand>& bands, int a, int b)
{
  for (const auto& band : bands)
    if (band.pair == std::make_pair(a, b))
      return band;
  throw std::runtime_error("Expected patch pair is missing");
}

void boundaryAndDistance()
{
  auto cloud = cloudOf({{-1, 0, 0}, {0, 0, 0}, {1, 0, 0},
                        {-1, 1, 0}, {0, 1, 0}, {1, 1, 0}});
  const tpp::MeshTriangles tris = {{0, 1, 3}, {1, 4, 3}, {1, 2, 4}, {2, 5, 4}};
  const std::vector<int> labels = {0, 0, 1, 0, 0, 1};
  const auto boundary = tpp::findCrossBands(cloud, labels, tris, 0.0);
  require(boundary.size() == 1, "Expected one mesh-edge boundary");
  require(boundary[0].points == std::vector<int>({1, 2, 4, 5}), "Zero radius must keep only edge endpoints");
  require(boundary[0].boundary_edges == std::vector<std::pair<int, int>>({{1, 2}, {2, 4}, {4, 5}}),
          "Shared triangle edges must be counted once");
  const auto narrow = tpp::findCrossBands(cloud, labels, tris, .999);
  require(narrow[0].points == boundary[0].points, "Expansion must respect edge-path distance");
  const auto wide = tpp::findCrossBands(cloud, labels, tris, 1.0);
  require(wide[0].points == std::vector<int>({0, 1, 2, 3, 4, 5}), "Vertices exactly at radius must be included");
  require((wide[0].centroid - Eigen::Vector3d(0, .5, 0)).norm() < 1e-12, "Band centroid is incorrect");
  require(tpp::findCrossBands(cloud, labels, tris, 1.0, 7).empty(), "Minimum band size must be applied after expansion");
  require(tpp::findCrossBands(cloud, std::vector<int>(6, 0), tris, 1.0).empty(),
          "A single patch must have no inter-patch boundary");

  // A disconnected component with the same label lies directly beside the boundary.
  cloud->push_back(cloud->points[1]);
  cloud->push_back(cloud->points[4]);
  cloud->push_back(cloud->points[0]);
  auto with_island = tris;
  with_island.push_back({6, 7, 8});
  auto island_labels = labels;
  island_labels.insert(island_labels.end(), 3, 0);
  const auto isolated = tpp::findCrossBands(cloud, island_labels, with_island, 100.0);
  require(isolated[0].points == wide[0].points, "Expansion must not jump to disconnected vertices");
}

void separateThinSheets()
{
  auto cloud = cloudOf({{0, 0, 0}, {1, 0, 0}, {0, 1, 0},
                        {0, 0, .00001f}, {1, 0, .00001f}, {0, 1, .00001f}});
  require(tpp::findCrossBands(cloud, {0, 0, 0, 1, 1, 1}, {{0, 1, 2}, {3, 4, 5}}, 100.0).empty(),
          "Nearby sheets without cross-label mesh edges must not form a band");
}

void noEuclideanShortcut()
{
  auto cloud = cloudOf({{0, 0, 0}, {0, 1, 0}, {1, 1, 0},
                        {10, 0, 0}, {.001f, 0, 0}, {10, 1, 0}});
  const auto bands = tpp::findCrossBands(cloud, {0, 1, 1, 0, 0, 0},
                                        {{0, 1, 2}, {0, 3, 5}, {3, 4, 5}}, .01, 1);
  require(bands.size() == 1 && bands[0].points == std::vector<int>({0, 1, 2}),
          "A nearby vertex reached only by a long mesh route must stay outside the band");
}

void thirdLabelIsolation()
{
  auto cloud = cloudOf({{0, 0, 0}, {1, 0, 0}, {0, 1, 0},
                        {0, 0, 1}, {0, 1, 1}, {0, 0, 2}});
  const std::vector<int> labels = {0, 1, 1, 2, 2, 0};
  const auto bands = tpp::findCrossBands(cloud, labels, {{0, 1, 2}, {0, 3, 4}, {3, 4, 5}}, 100.0, 1);
  require(pairBand(bands, 0, 1).points == std::vector<int>({0, 1, 2}),
          "Expansion must not cross a third label to reach another region of the same label");
  for (const auto& band : bands)
    for (int i : band.points)
      require(labels[i] == band.pair.first || labels[i] == band.pair.second,
              "Third-label vertices must never be included in a pair's band");
  require(bands.size() == 2, "No 1/2 edge exists: their spatial proximity must not create a pair");
}

void disconnectedPairComponents()
{
  // Two almost-coincident strips share patch labels but have separate vertex indices/topology.
  auto cloud = cloudOf({{-1, 0, 0}, {0, 0, 0}, {1, 0, 0},
                        {-1, 1, 0}, {0, 1, 0}, {1, 1, 0},
                        {-1, 0, .00001f}, {0, 0, .00001f}, {1, 0, .00001f},
                        {-1, 1, .00001f}, {0, 1, .00001f}, {1, 1, .00001f}});
  const tpp::MeshTriangles tris = {{0, 1, 3}, {1, 4, 3}, {1, 2, 4}, {2, 5, 4},
                                  {6, 7, 9}, {7, 10, 9}, {7, 8, 10}, {8, 11, 10}};
  const std::vector<int> labels = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
  const auto bands = tpp::findCrossBands(cloud, labels, tris, 1.0);
  require(bands.size() == 2, "Disconnected strips of the same patch pair must become separate bands");
  for (std::size_t i = 0; i < bands.size(); ++i)
  {
    const auto& band = bands[i];
    require(band.id == i && band.component == i && band.pair == std::make_pair(0, 1),
            "Components must have deterministic distinct IDs and retain their patch pair");
    const int offset = static_cast<int>(6 * i);
    require(band.points == std::vector<int>({offset, offset + 1, offset + 2,
                                            offset + 3, offset + 4, offset + 5}),
            "A component's points must not include vertices of another strip");
    require(band.boundary_edges.size() == 3, "Boundary edges must be partitioned between components");
    for (const auto& edge : band.boundary_edges)
      require(std::binary_search(band.points.begin(), band.points.end(), edge.first) &&
              std::binary_search(band.points.begin(), band.points.end(), edge.second),
              "Every boundary edge must belong to its own component");
    require((band.centroid - Eigen::Vector3d(0, .5, cloud->points[offset].z)).norm() < 1e-12,
            "Statistics must be computed for each component separately");
  }
  require(tpp::findCrossBands(cloud, labels, tris, 1.0, 7).empty(),
          "Separated components must not pool point counts to pass the minimum size");
  const auto zero = tpp::findCrossBands(cloud, labels, tris, 0.0);
  require(zero.size() == 2 && zero[0].points.size() == 4 && zero[1].points.size() == 4,
          "Boundary-only bands must also be split into components");
  auto reversed = tris;
  std::reverse(reversed.begin(), reversed.end());
  const auto repeat = tpp::findCrossBands(cloud, labels, reversed, 1.0);
  for (std::size_t i = 0; i < repeat.size(); ++i)
    require(repeat[i].id == bands[i].id && repeat[i].component == bands[i].component &&
            repeat[i].points == bands[i].points && repeat[i].boundary_edges == bands[i].boundary_edges,
            "Triangle input order must not change component numbering");
}

void connectedMeshWithSeparateBands()
{
  // One connected rectangular mesh, with two separated B islands in patch A. Connectivity must
  // be restricted to band vertices, not paths through the rest of the mesh.
  Cloud::Ptr cloud(new Cloud);
  std::vector<int> labels;
  tpp::MeshTriangles tris;
  for (int y = 0; y < 3; ++y)
    for (int x = 0; x < 9; ++x)
    {
      pcl::PointNormal p;
      p.x = static_cast<float>(x); p.y = static_cast<float>(y); p.z = 0;
      cloud->push_back(p);
      labels.push_back(y == 1 && (x == 1 || x == 7) ? 1 : 0);
      if (x < 8 && y < 2)
      {
        const int a = 9 * y + x;
        tris.push_back({a, a + 1, a + 9});
        tris.push_back({a + 1, a + 10, a + 9});
      }
    }
  const auto separated = tpp::findCrossBands(cloud, labels, tris, 0.0);
  require(separated.size() == 2, "A connection through band-exterior vertices must not merge bands");
  require(tpp::findCrossBands(cloud, labels, tris, 1.0).size() == 2,
          "Expansion that leaves a gap must preserve both components");
  require(tpp::findCrossBands(cloud, labels, tris, 2.0).size() == 1,
          "Bands whose expansions connect by mesh edges form one connected component");
}

void smallComponentFiltering()
{
  auto cloud = cloudOf({{0, 0, 0}, {1, 0, 0}, {0, 1, 0},
                        {0, 0, .00001f}, {1, 0, .00001f}, {0, 1, .00001f}, {1, 1, .00001f}});
  const tpp::MeshTriangles tris = {{0, 1, 2}, {3, 4, 5}, {4, 6, 5}};
  const std::vector<int> labels = {0, 1, 1, 0, 1, 0, 1};
  const auto bands = tpp::findCrossBands(cloud, labels, tris, 1.0);
  require(bands.size() == 1 && bands[0].id == 0 && bands[0].component == 1 &&
          bands[0].points == std::vector<int>({3, 4, 5, 6}),
          "Filtering a tiny component must retain the other component and its correct membership");
}

void invalidInput()
{
  auto cloud = cloudOf({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}});
  const auto rejects = [&](const std::vector<int>& labels, const tpp::MeshTriangles& tris, double radius) {
    try
    {
      tpp::findCrossBands(cloud, labels, tris, radius, 1);
    }
    catch (const std::invalid_argument&)
    {
      return true;
    }
    return false;
  };
  require(rejects({0, 1}, {{0, 1, 2}}, 1), "Mismatched labels must be rejected");
  require(rejects({0, 1, -1}, {{0, 1, 2}}, 1), "Unassigned vertices must be rejected");
  require(rejects({0, 1, 1}, {{0, 1, 3}}, 1), "Invalid mesh indices must be rejected");
  require(rejects({0, 1, 1}, {{0, 1, 2}}, -1), "Negative radius must be rejected");
  require(rejects({0, 1, 1}, {{0, 1, 2}}, std::numeric_limits<double>::quiet_NaN()),
          "Non-finite radius must be rejected");
}
}  // namespace

int main()
{
  try
  {
    boundaryAndDistance();
    separateThinSheets();
    noEuclideanShortcut();
    thirdLabelIsolation();
    disconnectedPairComponents();
    connectedMeshWithSeparateBands();
    smallComponentFiltering();
    invalidInput();
    std::cout << "Mesh-band geometry checks passed\n";
  }
  catch (const std::exception& error)
  {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
