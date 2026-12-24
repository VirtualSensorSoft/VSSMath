#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/probability/Distribution.hpp>

int main() {
  using namespace vss::math;
  using namespace vss::math::probability;
  const Scalar inf = std::numeric_limits<Scalar>::infinity();
  const Scalar nan = std::numeric_limits<Scalar>::quiet_NaN();
  const auto check = [](const Result<Distribution>& law, Family family,
                        std::span<const Scalar> parameters) {
    VSS_CHECK(law);
    if (!law) {
      return;
    }
    VSS_CHECK(law.value().family() == family);
    VSS_CHECK(law.value().measure() == Measure::real_density);
    const auto actual = law.value().parameters();
    VSS_CHECK(actual.size() == parameters.size());
    if (actual.size() != parameters.size()) {
      return;
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
      VSS_CHECK(actual[i] == parameters[i]);
    }
  };
  for (const Scalar shape : {0.25, 1., 2., 16., 64.}) {
    for (const Scalar scale : {0.25, 1., 4.}) {
      check(gamma(shape, scale), Family::gamma, std::array{shape, scale});
    }
  }
  for (const Scalar degrees : {0.5, 2., 4., 32., 128.}) {
    check(chiSquare(degrees), Family::chi_square, std::array{degrees});
  }
  for (const Scalar a : {0.25, 1., 2., 16.}) {
    for (const Scalar b : {0.25, 1., 2., 16.}) {
      check(beta(a, b), Family::beta, std::array{a, b});
    }
  }
  for (const Scalar shape : {0.25, 1., 2., 8.}) {
    for (const Scalar scale : {0.25, 1., 4.}) {
      check(weibull(shape, scale), Family::weibull, std::array{shape, scale});
    }
  }
  for (const Scalar invalid : {0., -1., inf, -inf, nan}) {
    const auto g1 = gamma(invalid, 1.);
    const auto g2 = gamma(1., invalid);
    const auto c = chiSquare(invalid);
    const auto b1 = beta(invalid, 1.);
    const auto b2 = beta(1., invalid);
    const auto w1 = weibull(invalid, 1.);
    const auto w2 = weibull(1., invalid);
    VSS_CHECK(!g1 && !g2 && !c && !b1 && !b2 && !w1 && !w2);
    const auto expected = std::isfinite(invalid) ? ErrorCode::InvalidDomain
                                                 : ErrorCode::NonFiniteInput;
    if (!g1 && !g2 && !c && !b1 && !b2 && !w1 && !w2) {
      VSS_CHECK(g1.status().code() == expected);
      VSS_CHECK(g2.status().code() == expected);
      VSS_CHECK(c.status().code() == expected);
      VSS_CHECK(b1.status().code() == expected);
      VSS_CHECK(b2.status().code() == expected);
      VSS_CHECK(w1.status().code() == expected);
      VSS_CHECK(w2.status().code() == expected);
    }
  }
}
