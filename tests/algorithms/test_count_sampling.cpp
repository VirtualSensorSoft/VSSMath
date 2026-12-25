#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr Index bins = 16U;
constexpr Index maxExperiments = 4096U;
constexpr Scalar delta = 0.008444020861;
constexpr Scalar referenceError = 1.0e-8;
enum class Family : std::uint8_t {
  binomial,
  bernoulli,
  poisson,
  negative_binomial
};
struct StreamReference {
  Family family;
  Scalar n;
  Scalar p;
  std::uint64_t seed;
  std::array<Index, 4> prefix;
  std::uint64_t next;
};
#include "DiscreteCountStreamReferences.inc"
constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

constexpr std::size_t supportLimit = 4096U;
using Mass = std::array<long double, supportLimit + 1U>;

void qualifyCount(const Result<Distribution>& law, Mass& mass,
                  Index experiment) {
  if (!sampling_qualification::includes(experiment)) {
    return;
  }
  VSS_CHECK(experiment < maxExperiments);
  VSS_CHECK(law.hasValue());
  if (!law || experiment >= maxExperiments) {
    return;
  }
  long double total = 0.0L;
  for (const auto value : mass) {
    total += value;
  }
  VSS_CHECK(total > 0.0L);
  if (!(total > 0.0L)) {
    return;
  }
  for (auto& value : mass) {
    value /= total;
  }
  std::array<std::size_t, bins - 1U> boundaries{};
  std::size_t boundaryCount = 0U;
  for (std::size_t j = 1U; j < bins; ++j) {
    long double cumulative = 0.0L;
    std::size_t k = 0U;
    for (; k < supportLimit; ++k) {
      cumulative += mass.at(k);
      if (cumulative >= static_cast<long double>(j) / bins) {
        break;
      }
    }
    if (k < supportLimit &&
        (boundaryCount == 0U || boundaries.at(boundaryCount - 1U) != k)) {
      boundaries.at(boundaryCount++) = k;
    }
  }
  const auto activeBoundaries = std::span(boundaries).first(boundaryCount);
  std::array<long double, bins> expected{};
  for (std::size_t k = 0U; k <= supportLimit; ++k) {
    std::size_t bin = 0U;
    while (bin < boundaryCount && activeBoundaries[bin] < k) {
      ++bin;
    }
    expected.at(bin) += mass.at(k);
  }
  // The first 24 references cover binomial and Bernoulli.
  const auto& stream = streams.at(24U + experiment - 27U);
  Rng rng(stream.seed);
  Rng replay(stream.seed);
  Rng expectedState(stream.seed);
  std::array<Index, bins> counts{};
  for (Index i = 0U; i < sampling_qualification::settings().draws; ++i) {
    const auto value = sample(law.value(), rng, policy);
    const auto repeated = sample(law.value(), replay, policy);
    VSS_CHECK(value.hasValue() && repeated.hasValue());
    if (!value || !repeated) {
      return;
    }
    const auto x = value.value();
    VSS_CHECK(x == repeated.value() && x >= 0.0 &&
              x <= static_cast<Scalar>(supportLimit) && x == std::floor(x));
    if (x < 0.0 || x > static_cast<Scalar>(supportLimit) ||
        x != std::floor(x)) {
      return;
    }
    if (i < stream.prefix.size()) {
      VSS_CHECK(x == static_cast<Scalar>(stream.prefix.at(i)));
    }
    std::size_t bin = 0U;
    while (bin < boundaryCount &&
           activeBoundaries[bin] < static_cast<std::size_t>(x)) {
      ++bin;
    }
    ++counts.at(bin);
    static_cast<void>(expectedState.next());
  }
  if (sampling_qualification::full()) {
    for (Index b = 0U; b < bins; ++b) {
      const auto observed =
          static_cast<Scalar>(counts.at(b)) /
          static_cast<Scalar>(sampling_qualification::settings().draws);
      VSS_CHECK(std::abs(observed - expected.at(b)) <= delta + referenceError);
    }
  }
  const auto next = expectedState.next();
  VSS_CHECK(rng.next() == next && replay.next() == next);
  if (sampling_qualification::settings().draws == 4096U) {
    VSS_CHECK(next == stream.next);
  }
}
void qualifyCounts() {
  Index experiment = 27U;
  for (const Scalar rate : {0.0, 1.0, 2.0, 15.0, 1000.0}) {
    Mass mass{};
    const auto mode = static_cast<std::size_t>(rate);
    mass.at(mode) = 1.0L;
    for (std::size_t k = mode; k > 0U; --k) {
      mass.at(k - 1U) = mass.at(k) * k / rate;
    }
    for (std::size_t k = mode; k < supportLimit; ++k) {
      mass.at(k + 1U) = mass.at(k) * rate / (k + 1.0L);
    }
    const long double ratio = rate / (supportLimit + 1.0L);
    VSS_CHECK(mass.back() * ratio / (1.0L - ratio) < 1.0e-12L);
    qualifyCount(poisson(rate), mass, experiment++);
  }
  for (const Scalar r : {0.5, 1.0, 2.0, 8.0}) {
    for (const Scalar p : {0.1, 0.25, 0.5, 1.0}) {
      Mass mass{};
      const auto mode = static_cast<std::size_t>(
          std::max(0.0, std::floor((r - 1.0) * (1.0 - p) / p)));
      mass.at(mode) = 1.0L;
      for (std::size_t k = mode; k > 0U; --k) {
        mass.at(k - 1U) =
            mass.at(k) * k /
            ((static_cast<long double>(r) + k - 1.0L) * (1.0L - p));
      }
      for (std::size_t k = mode; k < supportLimit; ++k) {
        mass.at(k + 1U) = mass.at(k) * (static_cast<long double>(r) + k) *
                          (1.0L - p) / (k + 1.0L);
      }
      const long double ratio =
          std::max(1.0L, (r + supportLimit) / (supportLimit + 1.0L)) *
          (1.0L - p);
      VSS_CHECK(ratio < 1.0L);
      VSS_CHECK(mass.back() * ratio / (1.0L - ratio) < 1.0e-12L);
      qualifyCount(negativeBinomial(r, p), mass, experiment++);
    }
  }
  VSS_CHECK(experiment <= maxExperiments);
}
} // namespace

int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  if (!((sampling_qualification::settings().selected >= 27U &&
         sampling_qualification::settings().selected <= 47U))) {
    return 1;
  }
  try {
    qualifyCounts();
  } catch (...) {
    VSS_CHECK(false);
  }
}
