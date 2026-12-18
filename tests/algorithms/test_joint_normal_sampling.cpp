#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <span>
#include <string_view>
#include <vss/math/Core.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/Gaussian.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr Scalar delta = 0.008444020861;
constexpr Scalar referenceError = 1.0e-8;
constexpr std::uint64_t rootSeed = 0x735B2D18C409A6EFULL;
constexpr ProbabilityPolicy probability{.iteration = {.abs = 1.0e-13,
                                                      .rel = 1.0e-13,
                                                      .max_iterations = 1000U,
                                                      .max_evaluations = 10000U,
                                                      .bracket = std::nullopt},
                                        .max_draws = 10000U,
                                        .abs_log_error = 2.0e-9};
constexpr SolvePolicy solve{.iteration = {.abs = 1.0e-12,
                                          .rel = 1.0e-12,
                                          .max_iterations = 100U,
                                          .max_evaluations = 1000U,
                                          .bracket = std::nullopt},
                            .rank_abs = 1.0e-14,
                            .rank_rel = 1.0e-12,
                            .reciprocal_condition_floor = 0.0,
                            .rank = RankPolicy::supported_subspace,
                            .restart = 0U};

Scalar normalCdf(Scalar x) {
  return 0.5 * std::erfc(-x / std::numbers::sqrt2_v<Scalar>);
}

void qualify(Index cell) {
  if (!sampling_qualification::includes(250U + cell)) {
    return;
  }
  constexpr std::array<Index, 3> dimensions{1U, 2U, 4U};
  const Index d = dimensions.at(cell / 3U);
  const Index kind = cell % 3U;
  std::array<Scalar, 4> center{};
  const auto location = ConstVectorView::create(std::span(center).first(d), d);
  VSS_CHECK(location);
  if (!location) {
    return;
  }
  Matrix covariance(d, d, 0.0);
  Scalar projectionVariance = 0.0;
  for (Index i = 0U; i < d; ++i) {
    for (Index j = 0U; j < d; ++j) {
      // Diagonal, rotated positive definite, and rank-one supported laws.
      Scalar entry = 1.0;
      if (kind == 0U) {
        entry = 0.0;
        if (i == j) {
          entry = 1.0;
        }
      } else if (kind == 1U && i == j) {
        entry = 2.0;
      }
      covariance.at(i, j) = entry;
      projectionVariance += entry;
    }
  }
  const auto law = multivariateNormal(
      location.value(), covariance.view(), solve,
      {.elements = 128U, .bytes = 4096U, .evaluations = 10000U});
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  const Index rank = kind == 2U ? 1U : d;
  VSS_CHECK(law.value().supportRank() == rank);
  std::array<Scalar, 15> boundaries{};
  for (Index j = 0U; j < boundaries.size(); ++j) {
    const Scalar p = static_cast<Scalar>(j + 1U) / 16.0;
    Scalar lo = -8.0;
    Scalar hi = 8.0;
    for (Index k = 0U; k < 64U; ++k) {
      const Scalar mid = (lo + hi) * 0.5;
      if (normalCdf(mid) < p) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    boundaries.at(j) = (lo + hi) * 0.5;
    VSS_CHECK(std::abs(normalCdf(boundaries.at(j)) - p) < 1.0e-14);
  }
  Rng rng(rootSeed + 242U + cell);
  Rng replay(rootSeed + 242U + cell);
  Rng expected(rootSeed + 242U + cell);
  // Prespecified projections share draws. The union bound does not require
  // independence between projections. Each has its own 16-bin screen.
  constexpr Index maxProjections = 11U; // sum, 4 coordinates, 6 differences
  std::array<std::array<Index, 16>, maxProjections> counts{};
  const auto countProjection = [&](Index slot, Scalar value, Scalar variance) {
    if (variance == 0.0) {
      VSS_CHECK(std::abs(value) < 1.0e-10);
      return;
    }
    const Scalar standardized = value / std::sqrt(variance);
    Index bin = 0U;
    while (bin < boundaries.size() && boundaries.at(bin) < standardized) {
      ++bin;
    }
    ++counts.at(slot).at(bin);
  };
  for (Index n = 0U; n < sampling_qualification::settings().draws; ++n) {
    const auto a = multivariateNormalSample(
        law.value(), rng, probability,
        {.elements = 128U, .bytes = 4096U, .evaluations = 10000U});
    const auto b = multivariateNormalSample(
        law.value(), replay, probability,
        {.elements = 128U, .bytes = 4096U, .evaluations = 10000U});
    VSS_CHECK(a && b);
    if (!a || !b) {
      return;
    }
    VSS_CHECK(a.value().size() == d && b.value().size() == d);
    if (a.value().size() != d || b.value().size() != d) {
      return;
    }
    Scalar projection = 0.0;
    for (Index i = 0U; i < d; ++i) {
      const Scalar x = a.value().at(i);
      VSS_CHECK(std::isfinite(x) && x == b.value().at(i));
      if (!std::isfinite(x)) {
        return;
      }
      projection += x;
      countProjection(1U + i, x, covariance.at(i, i));
    }
    countProjection(0U, projection, projectionVariance);
    Index slot = 5U;
    for (Index i = 0U; i < d; ++i) {
      for (Index j = i + 1U; j < d; ++j) {
        const Scalar variance = covariance.at(i, i) + covariance.at(j, j) -
                                (2.0 * covariance.at(i, j));
        countProjection(slot++, a.value().at(i) - a.value().at(j), variance);
      }
    }
    for (Index k = 0U; k < rank; ++k) {
      static_cast<void>(expected.next());
    }
  }
  for (const auto& projectionCounts : counts) {
    Index total = 0U;
    for (const Index count : projectionCounts) {
      total += count;
    }
    if (total == 0U) {
      continue; // deterministic or unused projection
    }
    VSS_CHECK(total == sampling_qualification::settings().draws);
    if (sampling_qualification::full()) {
      for (const Index count : projectionCounts) {
        VSS_CHECK(std::abs((static_cast<Scalar>(count) /
                            static_cast<Scalar>(
                                sampling_qualification::settings().draws)) -
                           (1.0 / 16.0)) <= delta + referenceError);
      }
    }
  }
  const auto next = expected.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
}
} // namespace

int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  const auto selected = sampling_qualification::settings().selected;
  if (selected < 250U || selected > 258U) {
    return 1;
  }
  try {
    qualify(selected - 250U);
  } catch (...) {
    VSS_CHECK(false);
  }
}
