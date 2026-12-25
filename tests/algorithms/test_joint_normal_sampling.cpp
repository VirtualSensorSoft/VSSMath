#include "SamplingQualification.hpp"
#include "Test.hpp"
#include "vss/math/Error.hpp"
#include "vss/math/Limits.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <span>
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
  Rng rng(sampling_qualification::experimentSeed(250U + cell));
  Rng replay(sampling_qualification::experimentSeed(250U + cell));
  Rng expected(sampling_qualification::experimentSeed(250U + cell));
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
    const auto a =
        sample(law.value(), rng, probability,
               {.elements = 128U, .bytes = 4096U, .evaluations = 10000U});
    const auto b =
        sample(law.value(), replay, probability,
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
void jointSamplerBoundaries() {
  const std::array<Scalar, 2> center{1.0, -2.0};
  const auto location = ConstVectorView::create(center, 2U);
  Matrix scale(2U, 2U, 0.0);
  constexpr Limits limits{
      .elements = 128U, .bytes = 4096U, .evaluations = 10000U};
  const auto fixed =
      multivariateStudentT(location.value(), scale.view(), 1.0, solve, limits);
  VSS_CHECK(fixed);
  if (!fixed) {
    return;
  }
  Rng rng(91U);
  Rng untouched(91U);
  auto noDraws = probability;
  noDraws.max_draws = 0U;
  const auto value = sample(fixed.value(), rng, noDraws, limits);
  VSS_CHECK(value && value.value().at(0U) == 1.0 &&
            value.value().at(1U) == -2.0);
  VSS_CHECK(rng.next() == untouched.next());
  scale.at(0U, 0U) = 1.0;
  scale.at(0U, 1U) = 1.0;
  scale.at(1U, 0U) = 1.0;
  scale.at(1U, 1U) = 1.0;
  for (const Scalar nu : {1.0, 2.0, 3.0, 4.0, 30.0}) {
    const auto law =
        multivariateStudentT(location.value(), scale.view(), nu, solve, limits);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    Rng first(91U);
    Rng expected(91U);
    const auto draw = sample(law.value(), first, probability, limits);
    VSS_CHECK(draw);
    if (draw) {
      const Scalar residual =
          (draw.value().at(0U) - 1.0) - (draw.value().at(1U) + 2.0);
      VSS_CHECK(std::abs(residual) <
                1e-10 * (1.0 + std::abs(draw.value().at(0U))));
    }
    static_cast<void>(expected.next());
    static_cast<void>(expected.next());
    VSS_CHECK(first.next() == expected.next());
    auto invalid = probability;
    invalid.abs_log_error = 0.0;
    Rng rejected(91U);
    Rng reference(91U);
    VSS_CHECK(!sample(law.value(), rejected, invalid, limits));
    invalid = probability;
    invalid.iteration.max_evaluations = 1U;
    const auto exhausted = sample(law.value(), rejected, invalid, limits);
    VSS_CHECK(!exhausted &&
              exhausted.status().code() == ErrorCode::ResourceLimit);
    invalid = probability;
    invalid.max_draws = 1U;
    VSS_CHECK(!sample(law.value(), rejected, invalid, limits));
    VSS_CHECK(rejected.next() == reference.next());
  }
}
void jointSamplerReplayAndLimits() {
  const std::array<Scalar, 2> center{1.0, -2.0};
  const auto location = ConstVectorView::create(center, 2U);
  Matrix scale(2U, 2U, 0.0);
  scale.at(0U, 0U) = 1.0;
  scale.at(1U, 1U) = 4.0;
  const auto gaussian = multivariateNormal(
      location.value(), scale.view(), solve,
      {.elements = 128U, .bytes = 4096U, .evaluations = 10000U});
  const auto student = multivariateStudentT(
      location.value(), scale.view(), 3.0, solve,
      {.elements = 128U, .bytes = 4096U, .evaluations = 10000U});
  VSS_CHECK(gaussian && student);
  if (!gaussian || !student) {
    return;
  }
  for (const auto& law : {gaussian.value(), student.value()}) {
    Rng first(123U);
    Rng second(123U);
    Rng expected(123U);
    const auto rejected =
        sample(law, first, probability,
               {.elements = 0U, .bytes = 0U, .evaluations = 10000U});
    VSS_CHECK(!rejected &&
              rejected.status().code() == ErrorCode::ResourceLimit);
    const auto a =
        sample(law, first, probability,
               {.elements = 128U, .bytes = 4096U, .evaluations = 10000U});
    const auto b =
        sample(law, second, probability,
               {.elements = 128U, .bytes = 4096U, .evaluations = 10000U});
    VSS_CHECK(a && b);
    if (!a || !b) {
      continue;
    }
    for (Index i = 0U; i < 2U; ++i) {
      VSS_CHECK(a.value().at(i) == b.value().at(i));
    }
    const Index words = law.family() == JointFamily::normal ? 2U : 3U;
    for (Index i = 0U; i < words; ++i) {
      static_cast<void>(expected.next());
    }
    VSS_CHECK(first.next() == expected.next());
  }
}
struct RankOneStream {
  std::uint64_t seed;
  std::array<Scalar, 4> standard;
  std::uint64_t next;
};

// Independent inverse-normal values and xoshiro continuation after 4096 words.
// NOLINTBEGIN(modernize-use-std-numbers): pinned inverse-CDF values.
constexpr std::array<RankOneStream, 8> rankOneStreams{{
    {.seed = 8312287121633814505ULL,
     .standard = {-0.48282502398016619, 1.4697559057731884,
                  -0.57385850634726665, 1.2152984487942693},
     .next = 8613030745669238222ULL},
    {.seed = 8312287121633814506ULL,
     .standard = {0.45426916291634051, -0.10541898026011046,
                  -0.90508568356996821, -2.1290114549449588},
     .next = 8016407927341974457ULL},
    {.seed = 8312287121633814507ULL,
     .standard = {-0.44929183348335183, 2.6136432163413246, 1.5058772893775252,
                  -1.1548896150737678},
     .next = 8175349697186829167ULL},
    {.seed = 8312287121633814510ULL,
     .standard = {0.03898001102866358, 0.76055226022616063, 0.54475821153842818,
                  0.59621100785811942},
     .next = 10581470419357331781ULL},
    {.seed = 8312287121633814513ULL,
     .standard = {-1.0218989616649976, -3.2995227745397928, 1.1380825988136223,
                  0.27210895672304475},
     .next = 8279109465279616017ULL},
    {.seed = 66ULL,
     .standard = {0.14163720517137265, -0.032521464273912976,
                  0.78985899253553216, 1.203656589716497},
     .next = 220491088651587688ULL},
    {.seed = 305419896ULL,
     .standard = {0.11549810818852477, -0.50232765312676009,
                  0.69270080219683738, -0.14536820773004439},
     .next = 4036580238971778162ULL},
    {.seed = 387455264ULL,
     .standard = {0.14444920917846901, -1.2395977884492813, 2.2690180757035781,
                  -1.4132945208015917},
     .next = 744428101778485174ULL},
}};
// NOLINTEND(modernize-use-std-numbers)

void jointRankOneStreams(Index cell) {
  constexpr Limits limits{
      .elements = 128U, .bytes = 4096U, .evaluations = 10000U};
  // Match the corresponding prespecified qualification cells.
  constexpr std::array<Index, 5> cells{250U, 251U, 252U, 255U, 258U};
  std::size_t selected = 0U;
  while (selected < cells.size() && cells.at(selected) != cell) {
    ++selected;
  }
  if (selected == cells.size()) {
    return;
  }
  Index d = 1U;
  if (cell == 255U) {
    d = 2U;
  } else if (cell == 258U) {
    d = 4U;
  }
  const Scalar variance = cell == 251U ? 2.0 : 1.0;
  const std::array<Scalar, 4> center{};
  const auto location = ConstVectorView::create(std::span(center).first(d), d);
  VSS_CHECK(location);
  if (!location) {
    return;
  }
  Matrix covariance(d, d, variance);
  const auto law =
      multivariateNormal(location.value(), covariance.view(), solve, limits);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  VSS_CHECK(law.value().supportRank() == 1U);
  for (std::size_t j = 0U; j < rankOneStreams.size(); ++j) {
    if (j != selected && j < cells.size()) {
      continue;
    }
    const auto& reference = rankOneStreams.at(j);
    Rng first(reference.seed);
    Rng replay(reference.seed);
    for (Index n = 0U; n < 4096U; ++n) {
      const auto a = sample(law.value(), first, probability, limits);
      const auto b = sample(law.value(), replay, probability, limits);
      VSS_CHECK(a && b);
      if (!a || !b || a.value().size() != d || b.value().size() != d) {
        VSS_CHECK(false);
        return;
      }
      for (Index i = 0U; i < d; ++i) {
        const Scalar x = a.value().at(i);
        VSS_CHECK(std::isfinite(x) && x == b.value().at(i));
        if (n < reference.standard.size()) {
          const Scalar expected =
              std::sqrt(variance) * reference.standard.at(n);
          VSS_CHECK(std::abs(x - expected) <=
                    2e-9 * (1.0 + std::abs(expected)));
        }
      }
    }
    VSS_CHECK(first.next() == reference.next);
    VSS_CHECK(replay.next() == reference.next);
  }
}

struct JointStreamReference {
  bool student;
  Index kind;
  std::uint64_t seed;
  std::array<std::array<Scalar, 2>, 4> prefix;
  std::uint64_t next;
};

#include "JointNormalStreamReferences.inc"

void jointIndependentStreams() {
  const std::array<Scalar, 2> center{1.0, -2.0};
  const auto location = ConstVectorView::create(center, 2U);
  VSS_CHECK(location);
  if (!location) {
    return;
  }
  constexpr Limits limits{
      .elements = 128U, .bytes = 4096U, .evaluations = 10000U};
  for (const auto& reference : jointStreams) {
    Matrix scale(2U, 2U, 0.0);
    if (reference.kind == 1U) {
      scale.at(0U, 0U) = 4.0;
    } else if (reference.kind == 2U) {
      scale.at(0U, 0U) = 1.0;
      scale.at(1U, 1U) = 4.0;
    } else if (reference.kind == 3U) {
      for (Index i = 0U; i < 2U; ++i) {
        for (Index j = 0U; j < 2U; ++j) {
          scale.at(i, j) = 1.0;
        }
      }
    }
    const auto law =
        reference.student
            ? multivariateStudentT(location.value(), scale.view(), 2.0, solve,
                                   limits)
            : multivariateNormal(location.value(), scale.view(), solve, limits);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    Rng first(reference.seed);
    Rng replay(reference.seed);
    for (const auto& expected : reference.prefix) {
      const auto a = sample(law.value(), first, probability, limits);
      const auto b = sample(law.value(), replay, probability, limits);
      VSS_CHECK(a && b);
      if (!a || !b) {
        break;
      }
      VSS_CHECK(a.value().size() == 2U && b.value().size() == 2U);
      for (Index i = 0U; i < 2U; ++i) {
        VSS_CHECK(a.value().at(i) == b.value().at(i));
        VSS_CHECK(std::abs(a.value().at(i) - expected.at(i)) <=
                  2e-8 * (1.0 + std::abs(expected.at(i))));
      }
    }
    VSS_CHECK(first.next() == reference.next);
    VSS_CHECK(replay.next() == reference.next);
  }
}
} // namespace

int main(int argc, char** argv) {
  jointIndependentStreams();
  jointSamplerReplayAndLimits();
  jointSamplerBoundaries();
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  const auto selected = sampling_qualification::settings().selected;
  if (selected < 250U || selected > 258U) {
    return 1;
  }
  try {
    jointRankOneStreams(selected);
    qualify(selected - 250U);
  } catch (...) {
    VSS_CHECK(false);
  }
}
