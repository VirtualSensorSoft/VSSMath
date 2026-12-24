#include "Test.hpp"

#include <array>
#include <cmath>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>

int main() {
  using namespace vss::math;
  using namespace vss::math::probability;
  const ProbabilityPolicy policy{
      {1e-12, 1e-12, 4096U, 100000U, std::nullopt}, 100000U, 1e-10};
  const Limits limits{32U, 4096U, 1000U};
  for (const Scalar scale : {0.25, 1., 4.}) {
    for (const Scalar p : {0., 0.25, 0.5, 1.}) {
      const auto a = normal(-2., scale);
      const auto b = bernoulli(p);
      VSS_CHECK(a && b);
      if (!a || !b)
        continue;
      const std::array<Distribution, 2> terms{a.value(), b.value()};
      const auto sum = finiteConvolution(terms, policy);
      VSS_CHECK(sum);
      if (!sum)
        continue;
      const auto m = mean(sum.value(), policy, limits);
      const auto v = variance(sum.value(), policy, limits);
      VSS_CHECK(m && v);
      if (m && v) {
        const Scalar expectedVariance = scale * scale + p * (1. - p);
        VSS_CHECK(std::abs(m.value() - (-2. + p)) < 1e-12);
        VSS_CHECK(std::abs(v.value() - expectedVariance) <
                  1e-12 * expectedVariance);
      }
    }
  }
  for (const Scalar p : {0.0, 0.25, 0.5, 1.0}) {
    const auto a = bernoulli(p);
    const auto b = bernoulli(0.75);
    VSS_CHECK(a && b);
    if (!a || !b)
      continue;
    const std::array<Distribution, 2> terms{a.value(), b.value()};
    const auto sum = finiteConvolution(terms, policy);
    VSS_CHECK(sum);
    if (!sum)
      continue;
    const auto m = mean(sum.value(), policy, limits);
    const auto v = variance(sum.value(), policy, limits);
    VSS_CHECK(m && v);
    if (m && v) {
      VSS_CHECK(std::abs(m.value() - (p + 0.75)) < 1e-12);
      VSS_CHECK(std::abs(v.value() - (p * (1. - p) + 0.1875)) < 1e-12);
    }
  }
}
