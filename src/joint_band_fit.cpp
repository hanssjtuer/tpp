// Whole-band joint normal-transition fitting and cross-section extraction in one C++ run:
// interface support endcaps, per-component model selection over smooth/sharp/round families,
// then the same contour/corridor tracking as the saved-model extraction. No Python is needed.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <functional>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "mesh_io.hpp"
#include "geometry_output.hpp"
#include "pipeline_csv.hpp"
#include "segmentation_labels.hpp"
#include "sr_geometry.hpp"

namespace
{
namespace sr = tpp::sr;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start)
{
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string seconds(double value)
{
  std::ostringstream stream;
  stream << std::fixed << std::setprecision(1) << value << 's';
  return stream.str();
}

// Jobs that a busy band worker shares with idle ones. The worker that posts jobs also runs
// them while it waits, so no extra threads exist beyond the band pool; a worker without a band
// left takes queued jobs instead of exiting. Only the threads change, never the arithmetic.
class SharedJobs
{
public:
  void parallelFor(std::size_t count, const std::function<void(std::size_t)>& fn)
  {
    if (count <= 1)
    {
      for (std::size_t i = 0; i < count; ++i) fn(i);
      return;
    }
    auto pending = std::make_shared<std::atomic<std::size_t>>(count);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (std::size_t i = 1; i < count; ++i)
        jobs_.push_back([&fn, i, pending, this]() {
          fn(i);
          finish(*pending);
        });
    }
    changed_.notify_all();
    fn(0);
    finish(*pending);
    while (pending->load() > 0)
      if (!runOne())
      {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [&]() { return pending->load() == 0 || !jobs_.empty(); });
      }
  }

  // An idle band worker helps until every band is done.
  void helpUntil(const std::function<bool()>& finished)
  {
    while (!finished())
      if (!runOne())
      {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait_for(lock, std::chrono::milliseconds(2),
                          [&]() { return !jobs_.empty() || stopped_; });
      }
  }

  void stop()
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopped_ = true;
    }
    changed_.notify_all();
  }

private:
  bool runOne()
  {
    std::function<void()> job;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (jobs_.empty()) return false;
      job = std::move(jobs_.front());
      jobs_.pop_front();
    }
    job();
    return true;
  }

  void finish(std::atomic<std::size_t>& pending)
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pending.fetch_sub(1);
    }
    changed_.notify_all();
  }

  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<std::function<void()>> jobs_;
  bool stopped_ = false;
};

struct BandTask
{
  int band = 0;
  std::pair<int, int> pair{};
  std::vector<int> faces;
  std::map<int, int> roles;
};

struct FitRow
{
  int band = 0;
  int component = 0;
  sr::PlanRecord record;
};

struct BandResult
{
  int band = 0;
  int pair_a = 0, pair_b = 0;
  int components = 0;
  int tracks = 0;
  int anchors = 0;
  int smooth_components = 0;
  int sharp_components = 0;
  int round_components = 0;
  double coordinate_seconds = 0.0;
  double fit_seconds = 0.0;
  double extraction_seconds = 0.0;
  double total_seconds = 0.0;
  std::string reason = "no_surface";
  std::vector<FitRow> fits;
  std::vector<sr::Model> models;
  std::vector<sr::AnchorRow> anchors_rows;
  std::vector<sr::PathRow> paths;
  std::vector<sr::RegionRow> regions;
  std::vector<sr::StationRow> stations;
};

double median(std::vector<double> values)
{
  if (values.empty()) throw std::runtime_error("empty_median");
  const std::size_t middle = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle), values.end());
  const double upper = values[middle];
  if (values.size() % 2 == 1) return upper;
  const double lower = *std::max_element(values.begin(),
                                         values.begin() + static_cast<std::ptrdiff_t>(middle));
  return (lower + upper) / 2;
}

std::string readFile(const std::filesystem::path& path)
{
  std::ifstream in(path);
  if (!in) throw std::runtime_error("Cannot read " + path.string());
  std::stringstream buffer;
  buffer << in.rdbuf();
  return buffer.str();
}

BandResult processBand(const BandTask& task, const pcl::PointCloud<pcl::PointNormal>& cloud,
                       const tpp::MeshTriangles& triangles, const std::vector<int>& labels,
                       const sr::ParallelFor& parallel_for = sr::serialFor)
{
  BandResult result;
  result.band = task.band;
  result.pair_a = task.pair.first;
  result.pair_b = task.pair.second;
  const auto components = task.faces.empty()
    ? std::vector<std::vector<int>>{}
    : sr::faceComponents(task.faces, triangles);
  std::vector<std::string> errors;
  sr::BandOutput output;
  int curve_id = 0;
  for (std::size_t component = 0; component < components.size(); ++component)
  {
    std::vector<int> face_ids;
    face_ids.reserve(components[component].size());
    for (int index : components[component])
      face_ids.push_back(task.faces[static_cast<std::size_t>(index)]);
    ++result.components;
    try
    {
      const auto coordinate_start = Clock::now();
      sr::Strip strip = sr::buildStrip(cloud, triangles, labels, task.roles, face_ids);
      sr::computeLongitudinal(strip);
      const auto transverse = sr::harmonicTransverse(strip, task.pair);
      if (!(strip.span > 0)) throw std::runtime_error("empty_longitudinal_span");
      std::vector<double> sf(strip.faces.size()), rf(strip.faces.size());
      for (std::size_t f = 0; f < strip.faces.size(); ++f)
      {
        double s = 0.0, r = 0.0;
        for (int vertex : strip.faces[f])
        {
          s += strip.s[static_cast<std::size_t>(vertex)];
          r += transverse[static_cast<std::size_t>(vertex)];
        }
        sf[f] = s / 3 / strip.span;
        rf[f] = r / 3;
      }
      std::vector<double> increments;
      increments.reserve(strip.edges.size());
      for (const auto& edge : strip.edges)
      {
        const double value = std::fabs(transverse[static_cast<std::size_t>(edge.u)] -
                                       transverse[static_cast<std::size_t>(edge.v)]);
        if (value > std::numeric_limits<double>::epsilon()) increments.push_back(value);
      }
      if (increments.empty()) throw std::runtime_error("degenerate_transverse_coordinate");
      const double resolution = median(std::move(increments)) / 2;
      result.coordinate_seconds += elapsed(coordinate_start);
      const auto fit_start = Clock::now();
      sr::JointFitResult fit = sr::fitJoint(sf, rf, strip.normals, strip.area, resolution, {1, 2, 4, 8},
                                                  sr::kScreenIterations, sr::kFullIterations,
                                                  sr::kScreenMargin, parallel_for);
      result.fit_seconds += elapsed(fit_start);
      for (const auto& record : fit.records)
      {
        FitRow row;
        row.band = task.band;
        row.component = static_cast<int>(component);
        row.record = record;
        result.fits.push_back(row);
      }
      sr::Model chosen = std::move(fit.chosen);
      chosen.band = task.band;
      chosen.component = static_cast<int>(component);
      if (chosen.family == "smooth") ++result.smooth_components;
      else if (chosen.family == "sharp") ++result.sharp_components;
      else ++result.round_components;
      result.models.push_back(chosen);
      if (chosen.family == "smooth") continue;
      int tracks = 0;
      const auto extraction_start = Clock::now();
      sr::extractComponent(strip, transverse, chosen, task.band, task.pair, curve_id, output, tracks);
      result.extraction_seconds += elapsed(extraction_start);
      result.tracks += tracks;
    }
    catch (const std::exception& error)
    {
      errors.push_back(error.what());
    }
  }
  result.anchors = static_cast<int>(output.anchors.size());
  result.anchors_rows = std::move(output.anchors);
  result.paths = std::move(output.paths);
  result.regions = std::move(output.regions);
  result.stations = std::move(output.stations);
  if (result.components == 0)
    result.reason = "no_surface";
  else if (result.tracks > 0)
    result.reason = "ok";
  else if (result.smooth_components > 0)
    result.reason = "smooth_model_selected";
  else
  {
    std::sort(errors.begin(), errors.end());
    errors.erase(std::unique(errors.begin(), errors.end()), errors.end());
    std::string joined;
    for (std::size_t i = 0; i < errors.size(); ++i)
      joined += (i ? "|" : "") + errors[i];
    result.reason = joined.empty() ? "no_unambiguous_model_curve" : joined;
  }
  return result;
}

sr::Json modelJson(const sr::Model& model)
{
  sr::Json object = sr::jsonObject();
  sr::addField(object, "band", sr::jsonInt(model.band));
  sr::addField(object, "component", sr::jsonInt(model.component));
  sr::addField(object, "family", sr::jsonString(model.family));
  sr::addField(object, "basis_size", sr::jsonInt(model.basis));
  sr::addField(object, "smooth_degree", sr::jsonInt(model.smooth_degree));
  sr::addField(object, "parameters", sr::jsonNumbers(model.parameters));
  sr::Json coefficients = sr::jsonArray();
  for (std::size_t row = 0; row * 5 < model.coefficients.size(); ++row)
  {
    std::vector<double> values(5);
    for (std::size_t c = 0; c < 5; ++c) values[c] = model.coefficients[row * 5 + c];
    coefficients.items.push_back(sr::jsonNumbers(values));
  }
  sr::addField(object, "coefficients", std::move(coefficients));
  sr::addField(object, "score", sr::jsonNumber(model.score));
  sr::addField(object, "rss", sr::jsonNumber(model.rss));
  sr::addField(object, "parameter_count", sr::jsonInt(model.parameter_count));
  sr::addField(object, "effective_faces", sr::jsonNumber(model.effective_faces));
  sr::addField(object, "resolution", sr::jsonNumber(model.resolution));
  sr::addField(object, "optimizer_success", sr::jsonBool(model.optimizer_success));
  sr::addField(object, "smooth_score", sr::jsonNumber(model.smooth_score));
  sr::addField(object, "fold_score", sr::jsonNumber(model.fold_score));
  return object;
}

sr::Json supportJson(const sr::SupportReport& report)
{
  sr::Json object = sr::jsonObject();
  sr::addField(object, "core_faces", sr::jsonInt(report.core_faces));
  sr::addField(object, "body_faces", sr::jsonInt(report.body_faces));
  sr::addField(object, "end_radius_m", sr::jsonNumber(report.end_radius_m));
  sr::Json ends = sr::jsonArray();
  for (const auto& end : report.ends)
  {
    sr::Json entry = sr::jsonObject();
    sr::Json edge = sr::jsonArray();
    edge.items.push_back(sr::jsonInt(end.edge[0]));
    edge.items.push_back(sr::jsonInt(end.edge[1]));
    sr::addField(entry, "edge", std::move(edge));
    sr::addField(entry, "third_vertices", sr::jsonInt(end.third_vertices));
    sr::addField(entry, "max_distance_m", sr::jsonNumber(end.max_distance_m));
    ends.items.push_back(std::move(entry));
  }
  sr::addField(object, "ends", std::move(ends));
  sr::addField(object, "topology", sr::jsonString(report.topology));
  return object;
}
}  // namespace

int main(int argc, char** argv)
try
{
  const auto run_start = Clock::now();
  const std::filesystem::path prefix = argc > 1 ? argv[1] : "output/band_regions";
  const std::filesystem::path output = argc > 2 ? argv[2] : "output/sr_cpp_fit";
  const std::string model_path = argc > 3 ? argv[3] :
    "/home/matrix/SingTrixAI/bbairobot/build/scandata-evaluation/part/part-original-base.ply";
  const std::string label_path = argc > 4 ? argv[4] : tpp::defaultLabelsPath();
  pcl::PointCloud<pcl::PointNormal>::Ptr cloud(new pcl::PointCloud<pcl::PointNormal>);
  tpp::MeshTriangles triangles;
  if (!tpp::loadTriangleMesh(model_path, *cloud, triangles)) return 1;
  std::vector<int> labels;
  if (!tpp::loadSegmentationLabels(label_path, *cloud, labels)) return 1;
  std::cout << "[SR] Preparing band support and fitting tasks..." << std::endl;

  // The band export must belong to this mesh and these labels; stale band numbering would
  // silently rewrite every downstream band reference.
  const std::string manifest = readFile(prefix.string() + "_manifest.json");
  const auto canonical = [](const std::string& path) {
    return std::filesystem::weakly_canonical(path).string();
  };
  if (canonical(sr::manifestField(manifest, "model")) != canonical(model_path))
    throw std::runtime_error("band region manifest does not match source mesh");
  if (std::stoll(sr::manifestField(manifest, "vertex_count")) != static_cast<long long>(cloud->size()) ||
      std::stoll(sr::manifestField(manifest, "triangle_count")) !=
        static_cast<long long>(triangles.size()))
    throw std::runtime_error("band region manifest does not match source mesh");
  const std::string fingerprint = sr::manifestField(manifest, "fingerprint");
  {
    std::ifstream header(label_path);
    std::string magic, version, saved;
    long long count = 0, clusters = 0;
    if (!(header >> magic >> version >> count >> clusters >> saved) || magic != "TPP_LABELS" ||
        count != static_cast<long long>(cloud->size()) || clusters <= 0)
      throw std::runtime_error("invalid labels");
    if (saved != fingerprint || fingerprint != std::to_string(tpp::cloudFingerprint(*cloud)))
      throw std::runtime_error("band region manifest does not match saved labels");
  }
  const double body_radius = sr::manifestField(manifest, "band_radius_m").empty()
    ? sr::kDefaultBoundRadiusM
    : std::stod(sr::manifestField(manifest, "band_radius_m"));

  std::map<int, std::vector<int>> members;
  {
    tpp::CsvTable table(prefix.string() + "_vertices.csv");
    while (table.next())
    {
      const int band = table.integer("band"), vertex = table.integer("vertex");
      const int label = table.integer("label");
      if (labels[static_cast<std::size_t>(vertex)] != label)
        throw std::runtime_error("stale band membership");
      members[band].push_back(vertex);
    }
  }
  std::map<int, std::pair<int, int>> info;
  {
    tpp::CsvTable table(prefix.string() + "_status.csv");
    while (table.next())
      info[table.integer("band")] = {table.integer("pair_a"), table.integer("pair_b")};
  }
  std::vector<std::vector<int>> incidence(cloud->size());
  for (std::size_t f = 0; f < triangles.size(); ++f)
    for (int vertex : triangles[f]) incidence[static_cast<std::size_t>(vertex)].push_back(static_cast<int>(f));
  std::vector<std::array<int, 2>> edges;
  sr::meshEdges(triangles, edges);
  std::vector<double> lengths(edges.size());
  for (std::size_t e = 0; e < edges.size(); ++e)
    lengths[e] = (Eigen::Vector3d(cloud->points[static_cast<std::size_t>(edges[e][0])].x,
                                  cloud->points[static_cast<std::size_t>(edges[e][0])].y,
                                  cloud->points[static_cast<std::size_t>(edges[e][0])].z) -
                  Eigen::Vector3d(cloud->points[static_cast<std::size_t>(edges[e][1])].x,
                                  cloud->points[static_cast<std::size_t>(edges[e][1])].y,
                                  cloud->points[static_cast<std::size_t>(edges[e][1])].z))
                   .norm();
  const sr::MeshGraph graph = sr::buildMeshGraph(cloud->size(), edges, lengths);
  std::vector<Eigen::Vector3d> points(cloud->size());
  for (std::size_t v = 0; v < cloud->size(); ++v)
    points[v] = Eigen::Vector3d(cloud->points[v].x, cloud->points[v].y, cloud->points[v].z);

  std::vector<BandTask> tasks;
  std::vector<std::pair<int, sr::SupportReport>> support_log;
  for (const auto& [band, pair] : info)
  {
    const auto members_it = members.find(band);
    std::vector<int> ids;
    if (members_it != members.end()) ids = members_it->second;
    const std::set<int> inside(ids.begin(), ids.end());
    std::set<int> touched;
    for (int vertex : ids)
      for (int face : incidence[static_cast<std::size_t>(vertex)]) touched.insert(face);
    std::vector<int> fs;
    for (int face : touched)
    {
      const auto& triangle = triangles[static_cast<std::size_t>(face)];
      if (inside.count(triangle[0]) && inside.count(triangle[1]) && inside.count(triangle[2]))
        fs.push_back(face);
    }
    sr::SupportResult support =
      sr::interfaceSupport(points, triangles, labels, ids, fs, pair, graph);
    BandTask task;
    task.band = band;
    task.pair = pair;
    task.faces = std::move(support.faces);
    task.roles = std::move(support.roles);
    tasks.push_back(std::move(task));
    support_log.emplace_back(band, std::move(support.report));
  }
  if (tasks.empty()) throw std::runtime_error("no matching bands");

  std::filesystem::create_directories(output);
  {
    std::ofstream faces(output / "sr_support_faces.csv");
    faces << "band,source_triangle\n";
    for (const auto& task : tasks)
      for (int face : task.faces) faces << task.band << ',' << face << '\n';
    if (!faces) throw std::runtime_error("Cannot write SR support faces");
  }
  {
    std::ofstream roles(output / "sr_support_roles.csv");
    roles << "band,vertex,role\n";
    for (const auto& task : tasks)
      for (const auto& [vertex, role] : task.roles) roles << task.band << ',' << vertex << ',' << role << '\n';
    if (!roles) throw std::runtime_error("Cannot write SR support roles");
  }
  {
    std::ofstream stream(output / "sr_support.json");
    sr::Json root = sr::jsonObject();
    for (const auto& [band, report] : support_log)
      sr::addField(root, std::to_string(band), supportJson(report));
    sr::dumpJson(root, stream);
    stream << '\n';
    if (!stream) throw std::runtime_error("Cannot write SR support log");
  }

  // Largest bands first, so the slowest fits do not start last. Results keep band order.
  std::vector<std::size_t> schedule(tasks.size());
  std::iota(schedule.begin(), schedule.end(), 0);
  std::stable_sort(schedule.begin(), schedule.end(), [&](std::size_t a, std::size_t b) {
    return tasks[a].faces.size() > tasks[b].faces.size();
  });
  std::vector<BandResult> results(tasks.size());
  // PCL enables OpenMP. Eigen may parallelize GEMM as well as our outer band pool.
  // A wide outer pool oversubscribes those inner teams and can be dramatically slower.
  // Parallelize across bands by default, with one Eigen thread per band. A small
  // explicitly requested outer pool retains the previous arithmetic as a fallback.
  std::size_t workers = std::max(1u, std::thread::hardware_concurrency());
  if (const char* jobs = std::getenv("SR_FIT_JOBS"))
  {
    const int value = std::atoi(jobs);
    if (value > 0) workers = static_cast<std::size_t>(value);
  }
  workers = std::max<std::size_t>(1, std::min(workers, tasks.size()));
  const int eigen_threads = workers <= 2 ? Eigen::nbThreads() : 1;
  Eigen::setNbThreads(eigen_threads);
  const double preparation_seconds = elapsed(run_start);
  const auto parallel_start = Clock::now();
  std::cout << "[SR] Fitting " << tasks.size() << " bands with " << workers
            << " band workers; Eigen inner threads=" << eigen_threads << "; preparation=" << seconds(preparation_seconds)
            << "; up to 20 model candidates per component" << std::endl;
  std::atomic<std::size_t> next{0};
  SharedJobs shared;
  const sr::ParallelFor share = workers > 1 && eigen_threads == 1
    ? sr::ParallelFor([&shared](std::size_t count, const std::function<void(std::size_t)>& fn) {
        shared.parallelFor(count, fn);
      })
    : sr::ParallelFor(sr::serialFor);
  std::mutex progress_mutex;
  std::condition_variable progress_changed;
  std::size_t completed = 0;
  std::map<int, Clock::time_point> active;
  std::thread reporter([&]() {
    std::unique_lock<std::mutex> lock(progress_mutex);
    while (!progress_changed.wait_for(lock, std::chrono::seconds(5),
                                      [&]() { return completed == tasks.size(); }))
    {
      std::vector<std::pair<double, int>> running;
      for (const auto& [band, start] : active) running.emplace_back(elapsed(start), band);
      std::sort(running.rbegin(), running.rend());
      std::cout << "[SR] " << completed << '/' << tasks.size() << " bands completed; active="
                << active.size() << "; elapsed=" << seconds(elapsed(parallel_start));
      for (std::size_t i = 0; i < std::min<std::size_t>(4, running.size()); ++i)
        std::cout << "; band " << running[i].second << " running " << seconds(running[i].first);
      std::cout << std::endl;
    }
  });
  std::vector<std::thread> pool;
  pool.reserve(workers);
  for (std::size_t worker = 0; worker < workers; ++worker)
    pool.emplace_back([&]() {
      for (;;)
      {
        const std::size_t slot = next.fetch_add(1);
        if (slot >= tasks.size())
        {
          shared.helpUntil([&]() {
            std::lock_guard<std::mutex> lock(progress_mutex);
            return completed == tasks.size();
          });
          break;
        }
        const std::size_t index = schedule[slot];
        const auto start = Clock::now();
        {
          std::lock_guard<std::mutex> lock(progress_mutex);
          active.emplace(tasks[index].band, start);
        }
        try
        {
          results[index] = processBand(tasks[index], *cloud, triangles, labels, share);
        }
        catch (const std::exception& error)
        {
          results[index] = BandResult{};
          results[index].band = tasks[index].band;
          results[index].pair_a = tasks[index].pair.first;
          results[index].pair_b = tasks[index].pair.second;
          results[index].reason = error.what();
        }
        auto& result = results[index];
        result.total_seconds = elapsed(start);
        {
          std::lock_guard<std::mutex> lock(progress_mutex);
          active.erase(result.band);
          ++completed;
          std::cout << "[SR] " << completed << '/' << tasks.size() << " band=" << result.band
                    << " faces=" << tasks[index].faces.size() << " status=" << result.reason
                    << " total=" << seconds(result.total_seconds)
                    << " fit=" << seconds(result.fit_seconds)
                    << " extract=" << seconds(result.extraction_seconds) << std::endl;
        }
        progress_changed.notify_one();
      }
    });
  for (auto& thread : pool) thread.join();
  shared.stop();
  reporter.join();
  const double parallel_seconds = elapsed(parallel_start);
  {
    std::ofstream stream(output / "band_timings.csv");
    stream << "band,faces,total_seconds,coordinate_seconds,fit_seconds,extraction_seconds\n"
           << std::setprecision(17);
    for (std::size_t i = 0; i < results.size(); ++i)
    {
      const auto& result = results[i];
      stream << result.band << ',' << tasks[i].faces.size() << ',' << result.total_seconds << ','
             << result.coordinate_seconds << ',' << result.fit_seconds << ','
             << result.extraction_seconds << '\n';
    }
    if (!stream) throw std::runtime_error("Cannot write band timings");
  }

  std::vector<BandResult> ordered;
  ordered.reserve(results.size());
  for (auto& result : results) ordered.push_back(std::move(result));
  long long curve_offset = 0;
  std::vector<sr::Model> models;
  std::vector<FitRow> fits;
  std::vector<sr::AnchorRow> anchors;
  std::vector<sr::PathRow> paths;
  std::vector<sr::RegionRow> regions;
  std::vector<sr::StationRow> stations;
  std::map<std::string, int> status_counts;
  int bands_with_tracks = 0;
  for (auto& result : ordered)
  {
    for (auto& row : result.anchors_rows) row.curve += static_cast<int>(curve_offset);
    for (auto& row : result.paths) row.curve += static_cast<int>(curve_offset);
    for (auto& row : result.regions) row.curve += static_cast<int>(curve_offset);
    for (auto& row : result.stations) row.curve += static_cast<int>(curve_offset);
    anchors.insert(anchors.end(), result.anchors_rows.begin(), result.anchors_rows.end());
    paths.insert(paths.end(), result.paths.begin(), result.paths.end());
    regions.insert(regions.end(), result.regions.begin(), result.regions.end());
    stations.insert(stations.end(), result.stations.begin(), result.stations.end());
    models.insert(models.end(), result.models.begin(), result.models.end());
    fits.insert(fits.end(), result.fits.begin(), result.fits.end());
    ++status_counts[result.reason];
    if (result.tracks > 0) ++bands_with_tracks;
    curve_offset += result.tracks;

  }

  {
    std::ofstream stream(output / "bands_status.csv");
    stream << "band,pair_a,pair_b,components,tracks,anchors,smooth_components,sharp_components,"
              "round_components,reason\n";
    for (const auto& result : ordered)
      stream << result.band << ',' << result.pair_a << ',' << result.pair_b << ','
             << result.components << ',' << result.tracks << ',' << result.anchors << ','
             << result.smooth_components << ',' << result.sharp_components << ','
             << result.round_components << ',' << result.reason << '\n';
    if (!stream) throw std::runtime_error("Cannot write band status");
  }
  {
    std::ofstream stream(output / "model_scores.csv");
    stream << "band,component,family,basis_size,smooth_degree,score,rss,parameter_count,"
              "effective_faces,optimizer_success\n"
           << std::setprecision(17);
    for (const auto& row : fits)
      stream << row.band << ',' << row.component << ',' << row.record.family << ','
             << row.record.basis_size << ',' << row.record.smooth_degree << ',' << row.record.score
             << ',' << row.record.rss << ',' << row.record.parameter_count << ','
             << row.record.effective_faces << ','
             << (row.record.optimizer_success ? "True" : "False") << '\n';
    if (!stream) throw std::runtime_error("Cannot write model scores");
  }
  {
    std::ofstream stream(output / "fold_anchors.csv");
    stream << "band,curve,station,level,source_triangle,x,y,z,model\n" << std::setprecision(17);
    for (const auto& row : anchors)
      stream << row.band << ',' << row.curve << ',' << row.station << ',' << row.level << ','
             << row.source_triangle << ',' << row.point.x() << ',' << row.point.y() << ','
             << row.point.z() << ',' << row.model << '\n';
    if (!stream) throw std::runtime_error("Cannot write fold anchors");
  }
  {
    std::ofstream stream(output / "fold_paths.csv");
    stream << "band,curve,segment,pair_a,pair_b,source_triangle,x0,y0,z0,x1,y1,z1\n"
           << std::setprecision(17);
    for (const auto& row : paths)
      stream << row.band << ',' << row.curve << ',' << row.segment << ',' << row.pair_a << ','
             << row.pair_b << ',' << row.source_triangle << ',' << row.start.x() << ','
             << row.start.y() << ',' << row.start.z() << ',' << row.end.x() << ',' << row.end.y()
             << ',' << row.end.z() << '\n';
    if (!stream) throw std::runtime_error("Cannot write fold paths");
  }
  {
    std::ofstream stream(output / "transition_segments.csv");
    stream << "band,curve,station,source_triangle,x0,y0,z0,x1,y1,z1\n" << std::setprecision(17);
    for (const auto& row : regions)
      stream << row.band << ',' << row.curve << ',' << row.station << ',' << row.source_triangle
             << ',' << row.start.x() << ',' << row.start.y() << ',' << row.start.z() << ','
             << row.end.x() << ',' << row.end.y() << ',' << row.end.z() << '\n';
    if (!stream) throw std::runtime_error("Cannot write transition segments");
  }
  {
    std::ofstream stream(output / "section_stations.csv");
    stream << "band,curve,station,arc,source_triangle,x,y,z,tx,ty,tz,"
              "sr_normal_a_x,sr_normal_a_y,sr_normal_a_z,sr_normal_b_x,sr_normal_b_y,sr_normal_b_z\n"
           << std::setprecision(17);
    for (const auto& row : stations)
      stream << row.band << ',' << row.curve << ',' << row.station << ',' << row.arc << ','
             << row.source_triangle << ',' << row.point.x() << ',' << row.point.y() << ','
             << row.point.z() << ',' << row.direction.x() << ',' << row.direction.y() << ','
             << row.direction.z() << ',' << row.normal_a.x() << ',' << row.normal_a.y() << ','
             << row.normal_a.z() << ',' << row.normal_b.x() << ',' << row.normal_b.y() << ','
             << row.normal_b.z() << '\n';
    if (!stream) throw std::runtime_error("Cannot write section stations");
  }
  {
    std::ofstream stream(output / "models.json");
    sr::Json root = sr::jsonArray();
    for (const auto& model : models) root.items.push_back(modelJson(model));
    sr::dumpJson(root, stream);
    stream << '\n';
    if (!stream) throw std::runtime_error("Cannot write models");
  }
  // The mesh section stage consumes saved SR centers and tangents directly.
  std::filesystem::copy_file(prefix.string()+"_manifest.json", output/"reference_manifest.json",
                             std::filesystem::copy_options::overwrite_existing);
  std::filesystem::copy_file(output/"fold_paths.csv", output/"reference_paths.csv",
                             std::filesystem::copy_options::overwrite_existing);
  std::vector<std::array<tpp::CurvePoint,2>> center_lines;
  center_lines.reserve(paths.size());
  for (const auto& path : paths) center_lines.push_back({path.start,path.end});
  tpp::writeLinePly(output/"reference_lines.ply",center_lines,{0,200,100});
  sr::Json summary = sr::jsonObject();
  sr::addField(summary, "workers", sr::jsonInt(static_cast<long long>(workers)));
  sr::addField(summary, "eigen_threads", sr::jsonInt(eigen_threads));
  sr::addField(summary, "screen_iterations", sr::jsonInt(sr::kScreenIterations));
  sr::addField(summary, "refinement_iterations", sr::jsonInt(sr::kFullIterations));
  sr::addField(summary, "parallel_policy", sr::jsonString(eigen_threads==1?"outer_bands_serial_eigen":"legacy_inner_eigen"));
  sr::addField(summary, "preparation_seconds", sr::jsonNumber(preparation_seconds));
  sr::addField(summary, "parallel_seconds", sr::jsonNumber(parallel_seconds));
  sr::addField(summary, "elapsed_seconds", sr::jsonNumber(elapsed(run_start)));
  sr::addField(summary, "bands", sr::jsonInt(static_cast<long long>(ordered.size())));
  sr::addField(summary, "bands_with_tracks", sr::jsonInt(bands_with_tracks));
  sr::addField(summary, "tracks", sr::jsonInt(curve_offset));
  sr::addField(summary, "anchors", sr::jsonInt(static_cast<long long>(anchors.size())));
  sr::addField(summary, "stations", sr::jsonInt(static_cast<long long>(stations.size())));
  sr::Json counts = sr::jsonObject();
  for (const auto& [reason, count] : status_counts)
    sr::addField(counts, reason, sr::jsonInt(count));
  sr::addField(summary, "status_counts", std::move(counts));
  sr::Json components = sr::jsonObject();
  long long smooth_total = 0, sharp_total = 0, round_total = 0;
  for (const auto& result : ordered)
  {
    smooth_total += result.smooth_components;
    sharp_total += result.sharp_components;
    round_total += result.round_components;
  }
  sr::addField(components, "smooth", sr::jsonInt(smooth_total));
  sr::addField(components, "sharp", sr::jsonInt(sharp_total));
  sr::addField(components, "round", sr::jsonInt(round_total));
  sr::addField(summary, "component_models", std::move(components));
  sr::addField(summary, "model_selection",
               sr::jsonString("area-weighted BIC approximation on 5-component normal directors"));
  sr::addField(summary, "implementation", sr::jsonString("C++"));
  sr::Json candidates = sr::jsonArray();
  for (int size : {1, 2, 4, 8}) candidates.items.push_back(sr::jsonInt(size));
  sr::addField(summary, "longitudinal_basis_candidates", std::move(candidates));
  sr::addField(summary, "sharp_width", sr::jsonString(
    "zero-width final model; optimization blur is half median harmonic-r mesh-edge change"));
  sr::addField(summary, "direction_smoothing", sr::jsonString(
    "local least-squares cubic derivative of the on-mesh track (C++ replacement for the Python "
    "GCV spline)"));
  sr::addField(summary, "body_radius_m", sr::jsonNumber(body_radius));
  sr::addField(summary, "end_radius_m", sr::jsonNumber(sr::kEndRadiusM));
  sr::addField(summary, "display_step_m", sr::jsonNumber(sr::kDisplayStep));
  sr::addField(summary, "reference_paths_computed", sr::jsonBool(false));
  sr::addField(summary, "band_input_prefix", sr::jsonString(prefix.string()));
  sr::addField(summary, "experimental", sr::jsonBool(true));
  {
    std::ofstream stream(output / "summary.json");
    sr::dumpJson(summary, stream);
    stream << '\n';
    if (!stream) throw std::runtime_error("Cannot write summary");
  }
  std::cout << "joint_band_fit: bands=" << ordered.size() << " tracks=" << curve_offset
            << " anchors=" << anchors.size() << " stations=" << stations.size()
            << " workers=" << workers << " elapsed=" << seconds(elapsed(run_start)) << std::endl;
  return 0;
}
catch (const std::exception& error)
{
  std::cerr << "joint_band_fit: " << error.what() << '\n';
  return 1;
}
