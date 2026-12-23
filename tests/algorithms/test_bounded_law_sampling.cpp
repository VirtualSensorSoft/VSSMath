#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1e-13,
                                                 .rel = 1e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2e-9};
constexpr std::array<Scalar, 3> locations{-2.0, 0.0, 3.0};
constexpr std::array<Scalar, 3> widths{0.25, 1.0, 4.0};
constexpr std::array<Scalar, 4> modes{0.0, 0.25, 0.5, 1.0};
constexpr Scalar delta = 0.008444020861;
constexpr Scalar referenceError = 1e-8;

void qualify(Index cell) {
  const bool triangle = cell >= 509U;
  const Index index = triangle ? cell - 509U : cell - 500U;
  const Scalar lower = locations.at(triangle ? index / 12U : index / 3U);
  const Scalar width = widths.at(triangle ? (index / 4U) % 3U : index % 3U);
  const Scalar mode = triangle ? modes.at(index % 4U) : 0.0;
  const auto law =
      triangle ? triangular(lower, lower + (width * mode), lower + width)
               : uniform(lower, lower + width);
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  const auto cdf = [&](Scalar x) {
    const Scalar z = std::clamp((x - lower) / width, 0.0, 1.0);
    if (!triangle) {
      return z;
    }
    if (z < mode) {
      return (z * z) / mode;
    }
    return mode == 1.0 ? 1.0 : 1.0 - (((1.0 - z) * (1.0 - z)) / (1.0 - mode));
  };
  std::array<Scalar, 15> boundaries{};
  for (Index i = 0; i < boundaries.size(); ++i) {
    const Scalar p = static_cast<Scalar>(i + 1U) / 16.0;
    Scalar z = p;
    if (triangle) {
      z = p < mode ? std::sqrt(p * mode)
                   : 1.0 - std::sqrt((1.0 - p) * (1.0 - mode));
    }
    boundaries.at(i) = lower + (width * z);
    VSS_CHECK(std::abs(cdf(boundaries.at(i)) - p) <= referenceError);
  }
  Rng rng(0x735B2D18C409A6EFULL + cell);
  Rng replay = rng;
  Rng expected = rng;
  std::array<Index, 16> counts{};
  const Index draws = sampling_qualification::settings().draws;
  for (Index i = 0; i < draws; ++i) {
    const auto a = sample(law.value(), rng, policy);
    const auto b = sample(law.value(), replay, policy);
    VSS_CHECK(a && b);
    if (!a || !b) {
      return;
    }
    VSS_CHECK(std::bit_cast<std::uint64_t>(a.value()) ==
              std::bit_cast<std::uint64_t>(b.value()));
    VSS_CHECK(std::isfinite(a.value()) && a.value() >= lower &&
              a.value() <= lower + width);
    if (!std::isfinite(a.value())) {
      return;
    }
    const auto bin =
        std::ranges::lower_bound(boundaries, a.value()) - boundaries.begin();
    ++counts.at(static_cast<Index>(bin));
    static_cast<void>(expected.next());
  }
  if (sampling_qualification::full()) {
    for (Index i = 0; i < counts.size(); ++i) {
      const Scalar lo = i == 0U ? 0.0 : cdf(boundaries.at(i - 1U));
      const Scalar hi = i == 15U ? 1.0 : cdf(boundaries.at(i));
      const Scalar observed =
          static_cast<Scalar>(counts.at(i)) / static_cast<Scalar>(draws);
      VSS_CHECK(std::abs(observed - (hi - lo)) <= delta + referenceError);
    }
    VSS_CHECK(1.0 - std::exp(-2.0 * static_cast<Scalar>(draws) *
                             std::pow(0.02 - delta - referenceError, 2)) >=
              0.99);
  }
  const auto next = expected.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
}
} // namespace

int main(int argc, char** argv) {
  const auto& settings = sampling_qualification::settings(argc, argv);
  if (!settings.valid || settings.selected < 500U || settings.selected > 544U) {
    return 1;
  }
  try {
    qualify(settings.selected);
  } catch (...) {
    VSS_CHECK(false);
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.uniform.sample
// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.triangular.sample
