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

struct StreamReference {
  Index cell;
  std::uint64_t seed;
  std::array<Scalar, 4> prefix;
  std::uint64_t next;
};

// Independent normal inverse-CDF values and xoshiro continuation after
// 4096 draws. Rank-zero conditionals consume no words.
constexpr std::array<StreamReference, 12> streams{{
    {.cell = 410U,
     .seed = 8312287121633814665ULL,
     .prefix = {2.9244977058600261, 4.4456215499021479, 3.6405916453791916,
                2.4032996377253939},
     .next = 9787110701972451512ULL},
    {.cell = 410U,
     .seed = 387455264ULL,
     .prefix = {3.9025512374905342, 1.6424119546778488, 7.3719576684170258,
                1.3587663785098893},
     .next = 744428101778485174ULL},
    {.cell = 410U,
     .seed = 66ULL,
     .prefix = {3.8979592541758357, 3.6135593378938404, 4.9565010003072274,
                5.6322296468959596},
     .next = 220491088651587688ULL},
    {.cell = 410U,
     .seed = 305419896ULL,
     .prefix = {3.8552742875457686, 2.8463690440997698, 4.7978423398658876,
                3.429281377492321},
     .next = 4036580238971778162ULL},
    {.cell = 411U,
     .seed = 8312287121633814666ULL,
     .prefix = {9, 9, 9, 9},
     .next = 1383325949248418085ULL},
    {.cell = 411U,
     .seed = 387455264ULL,
     .prefix = {9, 9, 9, 9},
     .next = 10282715413869261750ULL},
    {.cell = 411U,
     .seed = 66ULL,
     .prefix = {9, 9, 9, 9},
     .next = 10262231994545698493ULL},
    {.cell = 411U,
     .seed = 305419896ULL,
     .prefix = {9, 9, 9, 9},
     .next = 10071458145178912551ULL},
    {.cell = 412U,
     .seed = 8312287121633814667ULL,
     .prefix = {1.5356086108161966, -0.50346851372025903, -2.1560428405071059,
                6.157045542065771},
     .next = 7416272454443250515ULL},
    {.cell = 412U,
     .seed = 387455264ULL,
     .prefix = {1.2888984183569381, -1.4791955768985625, 5.5380361514071561,
                -1.8265890416031834},
     .next = 744428101778485174ULL},
    {.cell = 412U,
     .seed = 66ULL,
     .prefix = {1.2832744103427454, 0.93495707145217399, 2.5797179850710643,
                3.4073131794329941},
     .next = 220491088651587688ULL},
    {.cell = 412U,
     .seed = 305419896ULL,
     .prefix = {1.2309962163770496, -0.004655306253520175, 2.3854016043936745,
                0.70926358453991123},
     .next = 4036580238971778162ULL},
}};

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
  for (const auto& reference : streams) {
    if (reference.cell != cell) {
      continue;
    }
    Rng first(reference.seed);
    Rng replay(reference.seed);
    for (Index i = 0U; i < 4096U; ++i) {
      const auto a = multivariateNormalSample(conditional.value(), first,
                                              probability, limits);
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
      if (i < reference.prefix.size()) {
        const Scalar expected = reference.prefix.at(i);
        VSS_CHECK(std::abs(x - expected) <= 2e-9 * (1.0 + std::abs(expected)));
      }
    }
    const auto next = reference.next;
    VSS_CHECK(first.next() == next && replay.next() == next);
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
