#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/SampleView.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/covariance/PropagationResult.hpp>
#include <vss/math/statistics/Empirical.hpp>
#include <vss/math/statistics/Weighted.hpp>

using namespace vss::math;
using namespace vss::math::statistics;

namespace {

Limits ample() {
  return {.elements = std::numeric_limits<std::size_t>::max(),
          .bytes = std::numeric_limits<std::size_t>::max(),
          .evaluations = std::numeric_limits<std::uint64_t>::max()};
}

void close(Scalar actual, Scalar expected, Scalar tolerance = 1.0e-12) {
  VSS_CHECK(std::abs(actual - expected) <= tolerance);
}

void histogramNormalizations() {
  const Vector values(std::array{0.0, 0.5, 1.0, -1.0, 2.0});
  const Vector edges(std::array{0.0, 0.5, 1.0});
  for (const auto mode :
       {HistogramNormalization::counts, HistogramNormalization::mass,
        HistogramNormalization::density}) {
    const auto result = histogram(values.view(), edges.view(), mode, ample());
    VSS_CHECK(result.hasValue());
    const auto& h = result.value();
    close(h.accepted, 3.0);
    close(h.underflow, 1.0);
    close(h.overflow, 1.0);
    Scalar divisor = 1.0;
    if (mode == HistogramNormalization::mass) {
      divisor = 3.0;
    } else if (mode == HistogramNormalization::density) {
      divisor = 1.5;
    }
    close(h.bins.at(0U), 1.0 / divisor);
    close(h.bins.at(1U), 2.0 / divisor);
  }

  const Vector weightedValues(std::array{0.25, 0.75, 1.0, 2.0});
  const Vector weights(std::array{1.0, 2.0, 3.0, 9.0});
  for (const auto mode :
       {HistogramNormalization::counts, HistogramNormalization::mass,
        HistogramNormalization::density}) {
    const auto result = weightedHistogram(weightedValues.view(), weights.view(),
                                          edges.view(), mode, ample());
    VSS_CHECK(result.hasValue());
    close(result.value().accepted, 6.0);
    close(result.value().overflow, 9.0);
    Scalar divisor = 1.0;
    if (mode == HistogramNormalization::mass) {
      divisor = 6.0;
    } else if (mode == HistogramNormalization::density) {
      divisor = 3.0;
    }
    close(result.value().bins.at(0U), 1.0 / divisor);
    close(result.value().bins.at(1U), 5.0 / divisor);
  }
  const Vector zeroAccepted(std::array{0.0, 0.0, 0.0, 1.0});
  const auto counts =
      weightedHistogram(weightedValues.view(), zeroAccepted.view(),
                        edges.view(), HistogramNormalization::counts, ample());
  VSS_CHECK(counts.hasValue());
  close(counts.value().accepted, 0.0);
  for (const auto mode :
       {HistogramNormalization::mass, HistogramNormalization::density}) {
    const auto rejected =
        weightedHistogram(weightedValues.view(), zeroAccepted.view(),
                          edges.view(), mode, ample());
    VSS_CHECK(!rejected.hasValue());
    VSS_CHECK(rejected.status().code() == ErrorCode::InvalidDomain);
  }
}

void kdeValidationAndReflectedIntegral() {
  Matrix observations(1U, 1U, 0.0);
  Matrix evaluation(1U, 2U, 0.0);
  const SampleView sample{
      .rows = observations.view(), .observation_shape = {}, .valid = {}};
  const SampleView mismatch{
      .rows = evaluation.view(), .observation_shape = {}, .valid = {}};
  const WeightSpec equal{.rule = WeightRule::unweighted,
                         .rowWeights = std::nullopt,
                         .componentWeights = std::nullopt,
                         .frequencyCounts = {}};
  const Vector bandwidth(std::array{1.0});
  const Vector zero(std::array{0.0});
  const Vector wrong(std::array{1.0, 1.0});
  KernelSpec kernel{.kernel = KernelKind::gaussian,
                    .bandwidth = bandwidth.view(),
                    .reflection_bounds = std::nullopt};
  auto result = kernelDensityEstimate(sample, equal, mismatch, kernel, ample());
  VSS_CHECK(!result.hasValue());
  VSS_CHECK(result.status().code() == ErrorCode::DimensionMismatch);
  kernel.bandwidth = zero.view();
  result = kernelDensityEstimate(sample, equal, sample, kernel, ample());
  VSS_CHECK(!result.hasValue());
  VSS_CHECK(result.status().code() == ErrorCode::InvalidDomain);
  kernel.bandwidth = wrong.view();
  result = kernelDensityEstimate(sample, equal, sample, kernel, ample());
  VSS_CHECK(!result.hasValue());
  VSS_CHECK(result.status().code() == ErrorCode::DimensionMismatch);

  Matrix bounds(1U, 2U, 0.0);
  bounds.at(0U, 1U) = 1.0;
  kernel.bandwidth = bandwidth.view();
  kernel.reflection_bounds = bounds.view();
  const ProbabilityPolicy accuracy{.iteration = {.abs = 1.0e-12,
                                                 .rel = 1.0e-12,
                                                 .max_iterations = 4096U,
                                                 .max_evaluations = 1000000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 1U,
                                   .abs_log_error = 1.0e-12};
  constexpr Index intervals = 2048U;
  Matrix grid(intervals + 1U, 1U, 0.0);
  for (Index i = 0U; i <= intervals; ++i) {
    grid.at(i, 0U) = static_cast<Scalar>(i) / intervals;
  }
  const SampleView points{
      .rows = grid.view(), .observation_shape = {}, .valid = {}};
  const auto density =
      kernelDensityEstimate(sample, equal, points, kernel, accuracy, ample());
  VSS_CHECK(density.hasValue());
  // For an observation at the left boundary, reflected images coincide.
  // Omitted densities for |k| > 10 have a geometric bound on [0,1].
  const Scalar phi0 = 1.0 / std::sqrt(2.0 * std::numbers::pi);
  const Scalar firstOmitted = 4.0 * phi0 * std::exp(-220.5);
  const Scalar tailBound = firstOmitted / (1.0 - std::exp(-44.0));
  VSS_CHECK(tailBound < accuracy.iteration.abs);
  long double integral = 0.0L;
  for (Index i = 0U; i <= intervals; ++i) {
    const Scalar x = grid.at(i, 0U);
    long double reference = 0.0L;
    for (int k = -10; k <= 10; ++k) {
      const Scalar z = x - (2.0 * k);
      reference += 2.0 * phi0 * std::exp(-0.5 * z * z);
    }
    close(density.value().at(i), static_cast<Scalar>(reference),
          accuracy.iteration.abs + tailBound);
    const long double endpoint = (i == 0U || i == intervals) ? 0.5L : 1.0L;
    integral += endpoint * density.value().at(i);
  }
  integral /= intervals;
  // Each image has |phi''| <= phi(0); the 42 terms bound the
  // trapezoidal error of the reference on [0,1] by M/(12 n^2).
  const long double quadratureBound =
      42.0L * phi0 / (12.0L * intervals * intervals);
  VSS_CHECK(std::abs(integral - 1.0L) <=
            quadratureBound + accuracy.iteration.abs + tailBound);
}

} // namespace

int main() try {
  histogramNormalizations();
  kdeValidationAndReflectedIntegral();
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
