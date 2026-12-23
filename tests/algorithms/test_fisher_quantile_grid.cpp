#include "Test.hpp"

#include <array>
#include <cmath>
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

struct Tails {
  long double lower;
  long double upper;
};

// For integer beta shapes, I_y(a,b) is a binomial upper tail.
Tails fisherTails(long double x, int d1, int d2) {
  const int a = d1 / 2;
  const int b = d2 / 2;
  const int n = a + b - 1;
  const long double ratio = static_cast<long double>(d1) * x / d2;
  const long double y = ratio / (1.0L + ratio);
  const long double complement = 1.0L / (1.0L + ratio);
  long double choose = 1.0L;
  Tails tails{};
  for (int j = 0; j <= n; ++j) {
    const long double term =
        choose * std::pow(y, j) * std::pow(complement, n - j);
    if (j < a) {
      tails.upper += term;
    } else {
      tails.lower += term;
    }
    choose *= static_cast<long double>(n - j) / (j + 1);
  }
  return tails;
}

void fisherQuantiles() {
  constexpr std::array<std::array<int, 2>, 4> degrees{
      {{{2, 2}}, {{2, 4}}, {{4, 2}}, {{8, 16}}}};
  for (const auto& pair : degrees) {
    const auto law = fisherF(pair[0], pair[1]);
    VSS_CHECK(law);
    if (!law) {
      continue;
    }
    const auto lower = quantile(law.value(), 0.0, policy);
    const auto upper = quantile(law.value(), 1.0, policy);
    VSS_CHECK(lower && lower.value() == 0.0);
    VSS_CHECK(upper &&
              upper.value() == std::numeric_limits<Scalar>::infinity());
    for (const Scalar p :
         {0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 0x1p-12}) {
      const auto q = quantile(law.value(), p, policy);
      VSS_CHECK(q);
      if (!q) {
        continue;
      }
      const long double x = q.value();
      const auto tails = fisherTails(x, pair[0], pair[1]);
      const long double actual = p <= 0.5 ? tails.lower : tails.upper;
      const long double target = p <= 0.5 ? p : 1.0 - p;
      VSS_CHECK(actual > 0.0L);
      if (actual > 0.0L) {
        VSS_CHECK(std::abs(std::log(actual) - std::log(target)) <= 2.0e-9L);
      }
      const auto lo = fisherTails(x * (1.0L - 2.0e-8L), pair[0], pair[1]);
      const auto hi = fisherTails(x * (1.0L + 2.0e-8L), pair[0], pair[1]);
      VSS_CHECK(lo.lower <= p && hi.lower >= p);
    }
  }
}
} // namespace

int main() {
  try {
    fisherQuantiles();
  } catch (...) {
    return 1;
  }
}
