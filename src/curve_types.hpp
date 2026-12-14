#pragma once
#include <cstddef>
#include <Eigen/Core>

namespace tpp
{
using CurvePoint = Eigen::Vector3d;
inline constexpr double kMinReferenceLength = .010;

struct CurveStation
{
  CurvePoint center = CurvePoint::Zero();
  CurvePoint dir = CurvePoint::Zero();
  double arc = 0.0;
  int source_triangle = -1;
  std::size_t curve_segment = 0;
};
}  // namespace tpp
