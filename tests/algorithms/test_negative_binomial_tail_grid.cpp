#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr ProbabilityPolicy policy{{1e-13, 1e-13, 1000U, 10000U, std::nullopt},
                                   10000U, 2e-9};

void checkLog(Scalar actual, long double expected) {
  if (expected == 0.0L) {
    VSS_CHECK(std::isinf(actual) && actual < 0);
  } else {
    const auto reference = static_cast<Scalar>(std::log(expected));
    VSS_CHECK(std::abs(actual - reference) <= 3e-9 * (1 + std::abs(reference)));
  }
}

void checkGrid() {
  for (const Scalar r : {0.5, 1.0, 2.0, 8.0}) {
    for (const Scalar p : {0.1, 0.25, 0.5, 1.0}) {
      const auto law = negativeBinomial(r, p);
      VSS_CHECK(law);
      if (!law) {
        continue;
      }
      // Independent PMF recurrence; accumulate both tails directly.
      std::array<long double, 4097> mass{};
      mass[0] = std::pow(static_cast<long double>(p), r);
      for (std::size_t k = 1; k < mass.size(); ++k) {
        const auto n = static_cast<long double>(k);
        mass[k] = mass[k - 1] * (n - 1 + r) / n * (1 - static_cast<long double>(p));
      }
      for (const std::size_t k : {0U, 1U, 2U, 8U, 32U, 100U, 500U, 1000U}) {
        long double lower = 0;
        long double upper = 0;
        for (std::size_t j = 0; j < mass.size(); ++j) {
          (j <= k ? lower : upper) += mass[j];
        }
        const auto at = static_cast<Scalar>(k);
        for (const Scalar x : {at, at + 0.5}) {
          const auto result = evaluate(law.value(), x, policy);
          VSS_CHECK(result);
          if (!result) {
            continue;
          }
          const auto& value = result.value();
          const long double pmf = x == at ? mass[k] : 0;
          VSS_CHECK(std::abs(value.cdf - lower) <= 3e-11L);
          VSS_CHECK(std::abs(value.survival - upper) <= 3e-11L);
          VSS_CHECK(std::abs(value.density_or_mass - pmf) <= 3e-11L);
          checkLog(value.log_density_or_mass, pmf);
          checkLog(value.log_tails.log_cdf, lower);
          checkLog(value.log_tails.log_survival, upper);
        }
      }
      for (const Scalar target : {0x1p-12, 0.01, 0.25, 0.5, 0.75, 0.99,
                                  1.0 - 0x1p-12}) {
        long double cumulative = 0;
        std::size_t crossing = 0;
        while (crossing < mass.size() && cumulative < target) {
          cumulative += mass[crossing++];
        }
        const auto q = quantile(law.value(), target, policy);
        VSS_CHECK(q && crossing > 0 && crossing < mass.size());
        if (q && crossing > 0 && crossing < mass.size()) {
          VSS_CHECK(q.value() == static_cast<Scalar>(crossing - 1));
        }
      }
    }
  }
}
} // namespace

int main() { checkGrid(); }
