// Semi-supervised label propagation on a kNN graph, used to re-assign the points that
// pcl::RegionGrowing left unassigned.
//
// This is the "graph label propagation" family (Zhu & Ghahramani 2002; Zhou et al. 2004):
//   - every already-assigned point is a seed carrying its patch label,
//   - the unassigned points start with an all-zero label distribution,
//   - each iteration an unassigned point takes the normalised weighted sum of its neighbours'
//     label distributions (a random walk on the kNN graph); the seeds are clamped back to their
//     one-hot distribution and never change,
//   - after convergence the label with the largest probability wins; when that probability is
//     below `min_confidence` the point stays unassigned (it lies on a real fillet / edge band).
//
// The graph edges are gated by a normal-angle test so the diffusion cannot cross a fillet or an
// edge: two neighbours are linked only when their normals agree within `angle_deg`. The edge
// weight is Gaussian in the point distance.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/kdtree.h>

namespace tpp
{
struct ReassignResult
{
  std::vector<int> labels;   // final per-point label; -1 = still unassigned
  std::size_t recovered = 0; // unassigned points that were given a label
  std::size_t remaining = 0; // unassigned points that stayed unassigned
};

// `labels_in` is the per-point label from region growing (-1 = unassigned, otherwise in
// [0, num_clusters)). `tree` must already be built on `cloud`; its input cloud is re-set here.
inline ReassignResult labelPropagation(const pcl::PointCloud<pcl::PointNormal>::Ptr& cloud,
                                       const pcl::PointCloud<pcl::Normal>::Ptr& normals,
                                       const pcl::search::KdTree<pcl::PointNormal>::Ptr& tree,
                                       const std::vector<int>& labels_in,
                                       int num_clusters,
                                       int k,
                                       double angle_deg,
                                       int iterations,
                                       double min_confidence)
{
  const std::size_t n = cloud->size();
  ReassignResult result;
  result.labels = labels_in;
  if (num_clusters <= 0 || n == 0)
    return result;

  tree->setInputCloud(cloud);

  // 1) Build the kNN adjacency, gated by the normal agreement, with a Gaussian distance weight.
  //    Only the relative weights inside one row matter (every row is normalised), so the exact
  //    weight scale is irrelevant; the reference distance is the mean nearest-neighbour distance.
  const double cos_limit = std::cos(angle_deg / 180.0 * M_PI);
  std::vector<int> nn_idx(n * static_cast<std::size_t>(k), -1);
  std::vector<float> nn_w(n * static_cast<std::size_t>(k), 0.0f);
  std::vector<int> nn_count(n, 0);
  std::vector<int> tmp_idx(k);
  std::vector<float> tmp_d(k);

  double d_sum = 0.0;
  std::size_t d_cnt = 0;
  for (std::size_t i = 0; i < n; ++i)
  {
    const int found = tree->nearestKSearch(static_cast<int>(i), k, tmp_idx, tmp_d);
    for (int t = 1; t < found; ++t) // t = 0 is the query point itself
    {
      d_sum += tmp_d[t];
      ++d_cnt;
    }
  }
  const double d_ref = d_cnt ? std::sqrt(d_sum / static_cast<double>(d_cnt)) : 1.0;
  const double inv_2sig2 = 1.0 / (2.0 * std::max(d_ref * d_ref, 1e-12));

  for (std::size_t i = 0; i < n; ++i)
  {
    const int found = tree->nearestKSearch(static_cast<int>(i), k, tmp_idx, tmp_d);
    const pcl::Normal& ni = normals->points[i];
    int cnt = 0;
    for (int t = 0; t < found && cnt < k; ++t)
    {
      const int j = tmp_idx[t];
      if (j < 0 || static_cast<std::size_t>(j) == i)
        continue;
      const pcl::Normal& nj = normals->points[j];
      const double dot =
          ni.normal_x * nj.normal_x + ni.normal_y * nj.normal_y + ni.normal_z * nj.normal_z;
      if (std::abs(dot) < cos_limit) // normal disagreement -> do not link across the edge
        continue;
      nn_idx[i * k + cnt] = j;
      nn_w[i * k + cnt] = static_cast<float>(std::exp(-tmp_d[t] * inv_2sig2));
      ++cnt;
    }
    nn_count[i] = cnt;
  }

  // 2) Label distributions F (row-major n x C). Seeds are one-hot and stay clamped; the unassigned
  //    rows are updated in place (asynchronous propagation - it converges the same way).
  const std::size_t C = static_cast<std::size_t>(num_clusters);
  std::vector<float> f(n * C, 0.0f);
  for (std::size_t i = 0; i < n; ++i)
    if (labels_in[i] >= 0)
      f[i * C + labels_in[i]] = 1.0f;

  for (int it = 0; it < iterations; ++it)
  {
    for (std::size_t i = 0; i < n; ++i)
    {
      if (labels_in[i] >= 0)
        continue; // seed: one-hot, unchanged
      float* dst = &f[i * C];
      std::fill(dst, dst + C, 0.0f);
      double wsum = 0.0;
      for (int q = 0; q < nn_count[i]; ++q)
      {
        const double w = nn_w[i * k + q];
        const float* src = &f[static_cast<std::size_t>(nn_idx[i * k + q]) * C];
        for (std::size_t c = 0; c < C; ++c)
          dst[c] += static_cast<float>(w * src[c]);
        wsum += w;
      }
      if (wsum > 0.0)
        for (std::size_t c = 0; c < C; ++c)
          dst[c] = static_cast<float>(dst[c] / wsum);
    }
  }

  // 3) Read out: the winning label wins only when its probability reaches the confidence floor.
  for (std::size_t i = 0; i < n; ++i)
  {
    if (labels_in[i] >= 0)
      continue;
    const float* row = &f[i * C];
    std::size_t best = 0;
    for (std::size_t c = 1; c < C; ++c)
      if (row[c] > row[best])
        best = c;
    if (row[best] >= min_confidence)
    {
      result.labels[i] = static_cast<int>(best);
      ++result.recovered;
    }
    else
    {
      ++result.remaining;
    }
  }
  return result;
}
} // namespace tpp
