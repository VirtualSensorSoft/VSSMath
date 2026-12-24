#include "Test.hpp"

#include <array>
#include <cmath>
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
      const auto q = quantile(law.value(), 0.5, policy);
      VSS_CHECK(q && q.value() == 0.0);
      continue;
    }
    const auto masses = poissonMasses(rate);
    const auto mode = static_cast<std::size_t>(rate);
    const auto spread = static_cast<std::size_t>(std::sqrt(rate));
    const std::array<std::size_t, 5> counts{
        0U, 1U, mode >= spread ? mode - spread : 0U, mode, mode + spread};
    for (const auto k : counts) {
      long double below = 0.0L;
      for (std::size_t i = 0U; i < k; ++i) {
        below += masses.at(i);
      }
      const long double at = below + masses.at(k);
      const long double next = at + masses.at(k + 1U);
      // Mid-step probabilities stay clear of rounded CDF boundaries.
      const auto pAt = static_cast<Scalar>((below + at) / 2.0L);
      const auto pNext = static_cast<Scalar>((at + next) / 2.0L);
      if (pAt > 0.0 && pAt < 1.0) {
        const auto q = quantile(law.value(), pAt, policy);
        VSS_CHECK(q && q.value() == static_cast<Scalar>(k));
      }
      if (pNext > 0.0 && pNext < 1.0 && static_cast<long double>(pNext) > at) {
        const auto q = quantile(law.value(), pNext, policy);
        VSS_CHECK(q && q.value() == static_cast<Scalar>(k + 1U));
      }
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
