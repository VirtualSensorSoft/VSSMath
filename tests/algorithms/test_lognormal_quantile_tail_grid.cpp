#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <numeric>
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
constexpr std::array<Scalar, 9> probabilities{
    0.0, 0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12, 1.0};

long double normalTail(long double z) {
  return 0.5L * std::erfc(z / std::numbers::sqrt2_v<long double>);
}

long double inverseSmallerTail(long double tail) {
  long double lower = 0.0L;
  long double upper = 8.0L;
  for (int i = 0; i < 160; ++i) {
    const long double middle = std::midpoint(lower, upper);
    if (normalTail(middle) > tail) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  return std::midpoint(lower, upper);
}

void quantileGrid() {
  for (const Scalar location : {-2.0, 0.0, 2.0}) {
    for (const Scalar scale : {0.25, 1.0, 2.0}) {
      const auto law = lognormal(location, scale);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      for (const Scalar p : probabilities) {
        const auto q = quantile(law.value(), p, policy);
        VSS_CHECK(q);
        if (!q) {
          continue;
        }
        if (p == 0.0 || p == 1.0) {
          VSS_CHECK(q.value() ==
                    (p == 0.0 ? 0.0 : std::numeric_limits<Scalar>::infinity()));
          continue;
        }
        VSS_CHECK(q.value() > 0.0 && std::isfinite(q.value()));
        if (!(q.value() > 0.0) || !std::isfinite(q.value())) {
          continue;
        }
        const long double tail = std::min(p, 1.0 - p);
        const long double z =
            (std::log(static_cast<long double>(q.value())) - location) / scale;
        const long double reference = inverseSmallerTail(tail);
        const long double magnitude = p < 0.5 ? -z : z;
        const long double tolerance = 2e-13L + (2e-11L * tail);
        VSS_CHECK(std::abs(normalTail(magnitude) - tail) <= tolerance);
        const long double density =
            std::exp(-(reference * reference) / 2.0L) /
            std::sqrt(2.0L * std::numbers::pi_v<long double>);
        const long double bracket = 1e-10L + (2.0L * tolerance / density);
        VSS_CHECK(std::abs(magnitude - reference) <= bracket);
      }
    }
  }
}
} // namespace

int main() {
  try {
    quantileGrid();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
