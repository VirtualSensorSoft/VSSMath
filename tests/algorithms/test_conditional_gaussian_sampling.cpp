#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <optional>
#include <span>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/Gaussian.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr Limits limits{
    .elements = 128U, .bytes = 4096U, .evaluations = 10000U};
constexpr ProbabilityPolicy probability{.iteration = {.abs = 1e-13,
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
constexpr std::uint64_t rootSeed = 0x735B2D18C409A6EFULL;
constexpr Scalar delta = 0.008444020861;
constexpr Scalar referenceError = 1e-8;

Scalar normalCdf(Scalar x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }

void qualify(Index cell) {
  const bool singular = cell == 411U;
  const bool independent = cell == 412U;
  const std::array<Scalar, 2> center{1.0, -1.0};
  const std::array<Scalar, 1> observation{3.0};
  const auto location = ConstVectorView::create(center, 2U);
  const auto observedValue = ConstVectorView::create(observation, 1U);
  VSS_CHECK(location && observedValue);
  if (!location || !observedValue) {
    return;
  }
  Matrix covariance(2U, 2U, 0.0);
  covariance.at(0U, 0U) = 4.0;
  covariance.at(1U, 1U) = singular ? 1.0 : 3.0;
  covariance.at(0U, 1U) = independent ? 0.0 : 2.0;
  covariance.at(1U, 0U) = covariance.at(0U, 1U);
  const auto joint =
      multivariateNormal(location.value(), covariance.view(), solve, limits);
  VSS_CHECK(joint);
  if (!joint) {
    return;
  }
  constexpr std::array<Index, 1> keep{0U};
  constexpr std::array<Index, 1> observed{1U};
  const auto conditional = conditionalGaussian(
      joint.value(), keep, observed, observedValue.value(), solve, limits);
  VSS_CHECK(conditional);
  if (!conditional) {
    return;
  }
  // For a bivariate Gaussian, E[X|Y]=muX+covXY/varY*(Y-muY)
  // and Var[X|Y]=varX-covXY^2/varY.
  Scalar mean = 11.0 / 3.0;
  Scalar variance = 8.0 / 3.0;
  if (singular) {
    mean = 9.0;
    variance = 0.0;
  } else if (independent) {
    mean = 1.0;
    variance = 4.0;
  }
  VSS_CHECK(conditional.value().supportRank() == (singular ? 0U : 1U));
  VSS_CHECK(std::abs(conditional.value().location().at(0U) - mean) < 1e-12);
  VSS_CHECK(std::abs(conditional.value().scale().at(0U, 0U) - variance) <
            1e-12);
  std::array<Scalar, 15> boundaries{};
  if (!singular) {
    for (Index j = 0U; j < boundaries.size(); ++j) {
      const Scalar p = static_cast<Scalar>(j + 1U) / 16.0;
      Scalar lo = -8.0;
      Scalar hi = 8.0;
      for (Index k = 0U; k < 64U; ++k) {
        const Scalar mid = (lo + hi) / 2.0;
        if (normalCdf(mid) < p) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      boundaries.at(j) = mean + (std::sqrt(variance) * (lo + hi) / 2.0);
      VSS_CHECK(
          std::abs(normalCdf((boundaries.at(j) - mean) / std::sqrt(variance)) -
                   p) < 1e-14);
    }
  }
  Rng rng(rootSeed + cell);
  Rng replay = rng;
  Rng expected = rng;
  std::array<Index, 16> counts{};
  const Index draws = sampling_qualification::settings().draws;
  for (Index i = 0U; i < draws; ++i) {
    const auto a =
        multivariateNormalSample(conditional.value(), rng, probability, limits);
    const auto b = multivariateNormalSample(conditional.value(), replay,
                                            probability, limits);
    VSS_CHECK(a && b);
    if (!a || !b || a.value().size() != 1U || b.value().size() != 1U) {
      VSS_CHECK(false);
      return;
    }
    const Scalar x = a.value().at(0U);
    VSS_CHECK(std::isfinite(x) &&
              std::bit_cast<std::uint64_t>(x) ==
                  std::bit_cast<std::uint64_t>(b.value().at(0U)));
    if (!std::isfinite(x)) {
      return;
    }
    Index bin = 0U;
    if (singular) {
      VSS_CHECK(std::abs(x - mean) < 1e-12);
    } else {
      while (bin < boundaries.size() && boundaries.at(bin) < x) {
        ++bin;
      }
      static_cast<void>(expected.next());
    }
    ++counts.at(bin);
  }
  if (sampling_qualification::full()) {
    for (Index j = 0U; j < counts.size(); ++j) {
      Scalar reference = j == 0U ? 1.0 : 0.0;
      if (!singular) {
        const Scalar lo = j == 0U ? 0.0
                                  : normalCdf((boundaries.at(j - 1U) - mean) /
                                              std::sqrt(variance));
        const Scalar hi =
            j == 15U
                ? 1.0
                : normalCdf((boundaries.at(j) - mean) / std::sqrt(variance));
        reference = hi - lo;
      }
      const Scalar observedMass =
          static_cast<Scalar>(counts.at(j)) / static_cast<Scalar>(draws);
      VSS_CHECK(std::abs(observedMass - reference) <= delta + referenceError);
    }
  }
  const auto next = expected.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
}
} // namespace

int main(int argc, char** argv) {
  const auto& settings = sampling_qualification::settings(argc, argv);
  if (!settings.valid || settings.selected < 410U || settings.selected > 412U) {
    return 1;
  }
  try {
    qualify(settings.selected);
  } catch (...) {
    VSS_CHECK(false);
  }
}
