#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;
ProbabilityPolicy policy() {
  return {{1.0e-13, 1.0e-13, 1000U, 10000U, std::nullopt}, 10000U, 2.0e-9};
}
// Independent SciPy 1.16.3 skew-normal CDFs at z = -2,-1,0,1,2.
constexpr std::array<std::array<Scalar, 5>, 5> reference{{
    {{0.045500263896358431, (2.0 * 0.15865525393145707), 0.96041657583943452, 1,
      1}},
    {{0.044982695392698863, 0.29213901826285904, 0.75, 0.97482851039994489,
      0.99948243149634042}},
    {{0.022750131948179219, 0.15865525393145707, 0.5, 0.84134474606854293,
      0.97724986805182079}},
    {{0.00051756850365957535, 0.025171489600055136, 0.25, 0.70786098173714096,
      0.95501730460730117}},
    {{5.2668222720077688e-61, 4.4990470689198051e-18, 0.039583424160565539,
      0.68268949213708585, 0.95449973610364158}},

}};
void skewGrid() {
  constexpr Limits limits{16U, 1024U, 100U};
  constexpr std::array<Scalar, 5> shapes{-8.0, -1.0, 0.0, 1.0, 8.0};
  constexpr std::array<Scalar, 5> coordinates{-2.0, -1.0, 0.0, 1.0, 2.0};
  VSS_CHECK(skewNormal(0.0, 0.0, 1.0).status().code() ==
            ErrorCode::InvalidDomain);
  for (Index i = 0; i < shapes.size(); ++i) {
    const Scalar alpha = shapes.at(i);
    for (const Scalar scale : {0.5, 1.0, 2.0}) {
      const auto law = skewNormal(0.0, scale, alpha);
      const auto reflected = skewNormal(0.0, scale, -alpha);
      VSS_CHECK(law.hasValue() && reflected.hasValue());
      if (!law || !reflected) {
        continue;
      }
      const Scalar delta = alpha / std::hypot(1.0, alpha);
      const auto m = mean(law.value(), policy(), limits);
      const auto v = variance(law.value(), policy(), limits);
      VSS_CHECK(m.hasValue() && v.hasValue());
      if (m && v) {
        VSS_CHECK(std::abs(m.value() -
                           scale * delta * std::sqrt(2.0 / std::numbers::pi)) <=
                  1.0e-12);
        VSS_CHECK(std::abs(v.value() - scale * scale *
                                           (1.0 - 2.0 * delta * delta /
                                                      std::numbers::pi)) <=
                  1.0e-12);
      }
      for (Index j = 0; j < coordinates.size(); ++j) {
        const Scalar z = coordinates.at(j);
        const auto e = evaluate(law.value(), scale * z, policy());
        const auto r = evaluate(reflected.value(), -scale * z, policy());
        VSS_CHECK(e.hasValue() && r.hasValue());
        if (e && r) {
          const Scalar cdf = reference.at(i).at(j);
          const Scalar pdf = std::exp(-0.5 * z * z) *
                             std::erfc(-alpha * z / std::numbers::sqrt2) /
                             (scale * std::sqrt(2.0 * std::numbers::pi));
          VSS_CHECK(std::abs(e.value().cdf - cdf) <= 3.0e-12);
          VSS_CHECK(std::abs(e.value().survival - r.value().cdf) <= 3.0e-12);
          VSS_CHECK(std::abs(e.value().density_or_mass - pdf) <= 3.0e-12);
        }
      }
      for (const Scalar p : {0.01, 0.25, 0.5, 0.75, 0.99}) {
        const auto q = quantile(law.value(), p, policy());
        VSS_CHECK(q.hasValue());
        if (q) {
          const auto e = evaluate(law.value(), q.value(), policy());
          VSS_CHECK(e.hasValue());
          if (e) {
            VSS_CHECK(std::abs(e.value().cdf - p) <= 3.0e-10);
          }
        }
      }
      Rng rng(12345U);
      Rng replay(12345U);
      for (Index draw = 0; draw < 16U; ++draw) {
        const auto a = sample(law.value(), rng, policy());
        const auto b = sample(law.value(), replay, policy());
        VSS_CHECK(a.hasValue() && b.hasValue());
        if (a && b) {
          VSS_CHECK(a.value() == b.value() && std::isfinite(a.value()));
        }
      }
      VSS_CHECK(rng.next() == replay.next());
    }
  }
}
} // namespace

int main() {
  try {
    skewGrid();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
