#include "Test.hpp"

#include <array>
#include <cstdlib>
#include <limits>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

// Normalize a recurrence around the mode to avoid underflow at rate 1000.
std::array<long double, 4097> poissonMasses(Scalar rate) {
  std::array<long double, 4097> masses{};
  const auto mode = static_cast<std::size_t>(rate);
  masses.at(mode) = 1.0L;
  for (std::size_t k = mode; k > 0U; --k) {
    masses.at(k - 1U) = masses.at(k) * static_cast<long double>(k) / rate;
  }
  for (std::size_t k = mode; k + 1U < masses.size(); ++k) {
    masses.at(k + 1U) = masses.at(k) * rate / static_cast<long double>(k + 1U);
  }
  long double total = 0.0L;
  for (const auto mass : masses) {
    total += mass;
  }
  for (auto& mass : masses) {
    mass /= total;
  }
  return masses;
}

void poissonQuantileGrid() {
  constexpr std::array<Scalar, 9> targets{
      0.0, 0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12, 1.0};
  for (const Scalar rate : {0.0, 1.0, 2.0, 15.0, 1000.0}) {
    const auto law = poisson(rate);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    const auto lower = quantile(law.value(), 0.0, policy);
    const auto upper = quantile(law.value(), 1.0, policy);
    VSS_CHECK(lower && upper);
    if (lower && upper) {
      VSS_CHECK(lower.value() == 0.0);
      VSS_CHECK(rate == 0.0
                    ? upper.value() == 0.0
                    : upper.value() == std::numeric_limits<Scalar>::infinity());
    }
    if (rate == 0.0) {
      for (const Scalar p : targets) {
        const auto q = quantile(law.value(), p, policy);
        VSS_CHECK(q && q.value() == 0.0);
      }
      continue;
    }
    const auto masses = poissonMasses(rate);
    for (const Scalar p : targets) {
      if (p == 0.0 || p == 1.0) {
        continue;
      }
      // The first cumulative mass at or above p defines the quantile.
      std::size_t k = 0U;
      long double previous = 0.0L;
      long double cumulative = masses.at(0U);
      while (cumulative < static_cast<long double>(p) &&
             k + 1U < masses.size()) {
        previous = cumulative;
        ++k;
        cumulative += masses.at(k);
      }
      VSS_CHECK(previous < static_cast<long double>(p));
      VSS_CHECK(cumulative >= static_cast<long double>(p));
      const auto q = quantile(law.value(), p, policy);
      VSS_CHECK(q && q.value() == static_cast<Scalar>(k));
    }
  }
}
} // namespace

int main() {
  try {
    poissonQuantileGrid();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
