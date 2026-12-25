#include "Test.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr ProbabilityPolicy policy{
    {1e-13, 1e-13, 1000U, 10000U, std::nullopt}, 10000U, 2e-9};
constexpr Scalar inf = std::numeric_limits<Scalar>::infinity();

void compareLog(Scalar actual, long double expected) {
  if (expected == 0) {
    VSS_CHECK(actual == -inf);
  } else {
    VSS_CHECK(std::abs(actual - std::log(expected)) <= 2e-9L);
  }
}

void check(const Distribution& law, Scalar x, Scalar lower, Scalar mode,
           Scalar upper, bool triangularLaw) {
  const auto result = evaluate(law, x, policy);
  VSS_CHECK(result);
  if (!result) {
    return;
  }
  const auto& value = result.value();
  const bool inside = x >= lower && x <= upper;
  VSS_CHECK(value.on_support == inside);
  long double cdf = x < lower ? 0 : 1;
  long double sf = x < lower ? 1 : 0;
  long double density = 0;
  if (inside) {
    const long double width = static_cast<long double>(upper) - lower;
    const long double left = static_cast<long double>(x) - lower;
    const long double right = static_cast<long double>(upper) - x;
    if (!triangularLaw) {
      cdf = left / width;
      sf = right / width;
      density = 1 / width;
    } else if (x <= mode && mode > lower) {
      const long double side = static_cast<long double>(mode) - lower;
      cdf = (left / width) * (left / side);
      sf = ((static_cast<long double>(upper) - mode) +
            (static_cast<long double>(mode) - x) * (1 + left / side)) /
           width;
      density = (2 / width) * (left / side);
    } else {
      const long double side = static_cast<long double>(upper) - mode;
      sf = (right / width) * (right / side);
      cdf = ((static_cast<long double>(mode) - lower) +
             (static_cast<long double>(x) - mode) * (1 + right / side)) /
            width;
      density = (2 / width) * (right / side);
    }
  }
  const auto close = [](Scalar actual, long double expected) {
    VSS_CHECK(std::abs(actual - expected) <= 3e-12L * expected + 1e-300L);
  };
  close(value.cdf, cdf);
  close(value.survival, sf);
  close(value.density_or_mass, density);
  compareLog(value.log_tails.log_cdf, cdf);
  compareLog(value.log_tails.log_survival, sf);
  compareLog(value.log_density_or_mass, density);
}

void grid() {
  const Scalar nan = std::numeric_limits<Scalar>::quiet_NaN();
  VSS_CHECK(uniform(1, 1).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(uniform(2, 1).status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(!uniform(nan, 1) && !uniform(0, inf));
  VSS_CHECK(!triangular(0, -1, 1) && !triangular(0, 2, 1));
  VSS_CHECK(!triangular(1, 1, 1) && !triangular(0, nan, 1));
  for (const Scalar lower : {-2.0, 0.0, 3.0}) {
    for (const Scalar width : {0.25, 1.0, 4.0}) {
      const Scalar upper = lower + width;
      for (const Scalar fraction : {0.0, 0.25, 0.5, 1.0}) {
        const Scalar mode = lower + width * fraction;
        const auto uniformLaw = uniform(lower, upper);
        const auto triangularLaw = triangular(lower, mode, upper);
        VSS_CHECK(uniformLaw && triangularLaw);
        if (!uniformLaw || !triangularLaw) {
          continue;
        }
        for (const Scalar center : {lower, mode, lower + width / 2, upper}) {
          for (const Scalar x : {std::nextafter(center, -inf), center,
                                 std::nextafter(center, inf)}) {
            check(uniformLaw.value(), x, lower, mode, upper, false);
            check(triangularLaw.value(), x, lower, mode, upper, true);
          }
        }
        for (const Scalar x : {-inf, inf}) {
          check(uniformLaw.value(), x, lower, mode, upper, false);
          check(triangularLaw.value(), x, lower, mode, upper, true);
        }
      }
    }
  }
}
} // namespace

int main() {
  try {
    grid();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
