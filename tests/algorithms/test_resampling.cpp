#include <array>
#include <iostream>
#include <span>
#include <vss/math/Matrix.hpp>
#include <vss/math/signal/Resampling.hpp>

int main() {
  using namespace vss::math;
  using namespace vss::math::signal;
  const std::array<double, 2U> sourceTimes{0.0, 2.0};
  Vector times{std::span<const double>{sourceTimes}};
  Matrix rows(2U, 1U);
  rows.at(0U, 0U) = 0.0;
  rows.at(1U, 0U) = 4.0;
  SeriesView source(times.view(), rows.view());
  const std::array<double, 1U> targetTimes{1.0};
  Vector targets{std::span<const double>{targetTimes}};
  constexpr Limits limits{.elements = 64U, .bytes = 4096U, .evaluations = 0U};
  const auto result = interpolateIrregular(source, targets.view(), {}, limits);
  if (!result || result.value().times.size() != 1U ||
      result.value().times.at(0U) != 1.0 ||
      result.value().rows.at(0U, 0U) != 2.0 ||
      result.value().valid.view().front() != 1U ||
      result.value().uniform_step) {
    std::cerr << "C054 midpoint interpolation failed\n";
    return 1;
  }
  return 0;
}
