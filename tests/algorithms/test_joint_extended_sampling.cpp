#include "SamplingQualification.hpp"
#include "Test.hpp"
#include "vss/math/Core.hpp"
#include "vss/math/Limits.hpp"
#include "vss/math/covariance/PropagationResult.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <optional>
#include <span>
#include <vss/math/Matrix.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/SampleView.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/Gaussian.hpp>
#include <vss/math/statistics/Weighted.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;
constexpr Limits limits{
    .elements = 128U, .bytes = 4096U, .evaluations = 10000U};
constexpr ProbabilityPolicy policy{.iteration = {.abs = 1e-13,
                                                 .rel = 1e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2e-9};
constexpr SolvePolicy solve{.iteration = {.abs = 1e-12,
                                          .rel = 1e-12,
                                          .max_iterations = 100U,
                                          .max_evaluations = 1000U,
                                          .bracket = std::nullopt},
                            .rank_abs = 1e-14,
                            .rank_rel = 1e-12,
                            .reciprocal_condition_floor = 0.0,
                            .rank = RankPolicy::supported_subspace,
                            .restart = 0U};
constexpr Scalar delta = 0.008444020861;

Scalar studentCdf(Scalar x) {
  return 0.5 + ((std::atan(x / std::numbers::sqrt3) +
                 x * std::numbers::sqrt3 / (x * x + 3.0)) /
                std::numbers::pi);
}

void qualify(Index cell) {
  const bool empirical = cell >= 279U;
  const Index offset = (cell - 270U) % 9U;
  constexpr std::array<Index, 3> dims{1U, 2U, 4U};
  const Index d = dims.at(offset / 3U);
  const Index kind = offset % 3U;
  std::array<Scalar, 4> zeros{};
  const auto location = ConstVectorView::create(std::span(zeros).first(d), d);
  Matrix scale(d, d, 0.0);
  Scalar sumVariance = 0.0;
  for (Index i = 0; i < d; ++i) {
    for (Index j = 0; j < d; ++j) {
      Scalar entry = 1.0;
      if (kind == 0U) {
        entry = i == j ? 1.0 : 0.0;
      } else if (kind == 1U && i == j) {
        entry = 2.0;
      }
      scale.at(i, j) = entry;
      sumVariance += entry;
    }
  }
  Matrix rows(16U, d, 0.0);
  Vector masses(16U, 1.0);
  for (Index i = 0; i < 16U; ++i) {
    for (Index j = 0; j < d; ++j) {
      rows.at(i, j) = static_cast<Scalar>((kind == 2 ? i / 2U : i) * (j + 1U));
    }
    if (kind == 1) {
      masses.at(i) = static_cast<Scalar>(i + 1U);
    }
  }
  const std::array<Index, 1> shape{d};
  const SampleView observations{
      .rows = rows.view(), .observation_shape = shape, .valid = {}};
  const statistics::WeightSpec weights{.rule = WeightRule::empirical,
                                       .rowWeights = masses.view(),
                                       .componentWeights = std::nullopt,
                                       .frequencyCounts = {}};
  const auto law = empirical
                       ? empiricalJoint(observations, weights, limits)
                       : multivariateStudentT(location.value(), scale.view(),
                                              3.0, solve, limits);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  std::array<Scalar, 15> boundaries{};
  if (!empirical) {
    for (Index j = 0; j < 15U; ++j) {
      Scalar lo = -16.0;
      Scalar hi = 16.0;
      for (Index n = 0; n < 64U; ++n) {
        const Scalar mid = (lo + hi) / 2.0;
        if (studentCdf(mid) < static_cast<Scalar>(j + 1U) / 16.0) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      boundaries.at(j) = (lo + hi) / 2.0;
    }
  }
  // Coordinates and their sum are prespecified projections. Empirical bins
  // are the exact ordered atoms, with their independently computed masses.
  std::array<std::array<Index, 16>, 5> counts{};
  Rng rng(sampling_qualification::experimentSeed(cell));
  Rng replay = rng;
  Rng expectedState = rng;
  // Every empirical fixture has multiple distinct atoms. Student-t uses
  // one word per retained normal coordinate and one for the chi-square draw.
  const Index words = empirical ? 1U : law.value().supportRank() + 1U;
  for (Index n = 0; n < sampling_qualification::settings().draws; ++n) {
    const auto draw = sample(law.value(), rng, policy, limits);
    VSS_CHECK(draw);
    if (!draw) {
      return;
    }
    VSS_CHECK(draw.value().size() == d);
    if (n < 64U) {
      const auto repeated = sample(law.value(), replay, policy, limits);
      VSS_CHECK(repeated && repeated.value().size() == d);
      for (Index j = 0U; j < d; ++j) {
        VSS_CHECK(std::bit_cast<std::uint64_t>(draw.value().at(j)) ==
                  std::bit_cast<std::uint64_t>(repeated.value().at(j)));
      }
    }
    for (Index word = 0U; word < words; ++word) {
      static_cast<void>(expectedState.next());
    }
    if (n == 63U) {
      Rng replayCheck = replay;
      Rng expectedCheck = expectedState;
      VSS_CHECK(replayCheck.next() == expectedCheck.next());
    }
    Scalar sum = 0.0;
    for (Index j = 0; j < d; ++j) {
      sum += draw.value().at(j);
    }
    for (Index j = 0; j <= d; ++j) {
      const Scalar value = j == d ? sum : draw.value().at(j);
      Index bin = 0U;
      if (empirical) {
        const Scalar unit = j == d ? static_cast<Scalar>(d * (d + 1U)) / 2.0
                                   : static_cast<Scalar>(j + 1U);
        const Scalar atom = value / unit;
        VSS_CHECK(atom >= 0.0 && atom <= 15.0 && atom == std::floor(atom));
        if (atom < 0.0 || atom > 15.0) {
          return;
        }
        bin = static_cast<Index>(atom);
      } else {
        const Scalar variance = j == d ? sumVariance : scale.at(j, j);
        const Scalar standardized = value / std::sqrt(variance);
        while (bin < 15U && boundaries.at(bin) < standardized) {
          ++bin;
        }
      }
      ++counts.at(j).at(bin);
    }
  }
  VSS_CHECK(rng.next() == expectedState.next());
  if (!sampling_qualification::full()) {
    return;
  }
  for (Index j = 0; j <= d; ++j) {
    for (Index bin = 0; bin < 16U; ++bin) {
      Scalar expected = 1.0 / 16.0;
      if (empirical && kind == 1) {
        expected = static_cast<Scalar>(bin + 1U) / 136.0;
      }
      if (empirical && kind == 2) {
        expected = bin < 8U ? 1.0 / 8.0 : 0.0;
      }
      const Scalar observed =
          static_cast<Scalar>(counts.at(j).at(bin)) /
          static_cast<Scalar>(sampling_qualification::fullDraws);
      VSS_CHECK(std::abs(observed - expected) <= delta + 1e-8);
    }
  }
}
} // namespace

int main(int argc, char** argv) {
  const auto& settings = sampling_qualification::settings(argc, argv);
  if (!settings.valid || settings.selected < 270U || settings.selected > 287U) {
    return 1;
  }
  qualify(settings.selected);
}
