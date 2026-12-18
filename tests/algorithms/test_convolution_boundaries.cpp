#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>
#include <utility>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;
constexpr Limits limits{.elements = 4096U,
                        .bytes = std::size_t{1024U} * 1024U,
                        .evaluations = 100000U};
constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

Scalar cdf(Scalar x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }
Scalar survival(Scalar x) { return 0.5 * std::erfc(x / std::numbers::sqrt2); }
void emptySum() {
  const std::array<Distribution, 0> terms{};
  const auto law = finiteConvolution(terms, policy, limits);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  VSS_CHECK(law.value().measure() == Measure::atom_mass);
  for (const Scalar x : {-1.0, 0.0, 1.0}) {
    const auto at = evaluate(law.value(), x, policy);
    VSS_CHECK(at.hasValue());
    if (at) {
      VSS_CHECK(at.value().density_or_mass == (x == 0.0 ? 1.0 : 0.0));
      VSS_CHECK(at.value().cdf == (x < 0.0 ? 0.0 : 1.0));
      VSS_CHECK(at.value().survival == (x < 0.0 ? 1.0 : 0.0));
    }
  }
}
template <std::size_t... I>
auto repeated(const Distribution& law, std::index_sequence<I...> /*indices*/) {
  return std::array<Distribution, sizeof...(I)>{((void)I, law)...};
}
void limitsAndMixedSum() {
  const auto gaussian = normal(0.0, 1.0);
  const auto coin = bernoulli(0.5);
  VSS_CHECK(gaussian.hasValue() && coin.hasValue());
  if (!gaussian || !coin) {
    return;
  }
  const auto maximum =
      repeated(gaussian.value(), std::make_index_sequence<32U>{});
  const auto excessive =
      repeated(gaussian.value(), std::make_index_sequence<33U>{});
  VSS_CHECK(finiteConvolution(maximum, policy, limits).hasValue());
  const auto rejected = finiteConvolution(excessive, policy, limits);
  VSS_CHECK(!rejected.hasValue() &&
            rejected.status().code() == ErrorCode::ResourceLimit);
  const std::array<Distribution, 2> terms{gaussian.value(), coin.value()};
  const auto mixed = finiteConvolution(terms, policy, limits);
  VSS_CHECK(mixed.hasValue());
  if (!mixed) {
    return;
  }
  for (const Scalar x : {-4.0, -1.0, 0.0, 0.5, 1.0, 3.0, 5.0}) {
    const auto at = evaluate(mixed.value(), x, policy);
    VSS_CHECK(at.hasValue());
    if (at) {
      VSS_CHECK(std::abs(at.value().cdf - (0.5 * (cdf(x) + cdf(x - 1.0)))) <
                2.0e-12);
      VSS_CHECK(std::abs(at.value().survival -
                         (0.5 * (survival(x) + survival(x - 1.0)))) < 2.0e-12);
    }
  }
}
} // namespace
int main() {
  emptySum();
  limitsAndMixedSum();
}
