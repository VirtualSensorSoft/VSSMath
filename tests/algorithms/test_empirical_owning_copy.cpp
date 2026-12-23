#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr Limits limits{.elements = 16U, .bytes = 1024U, .evaluations = 1000U};
constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

Result<Distribution> makeOwnedLaw() {
  std::array<Scalar, 2> atoms{0.0, 2.0};
  std::array<Scalar, 2> weights{1.0, 3.0};
  const auto values = ConstVectorView::create(atoms, atoms.size());
  const auto masses = ConstVectorView::create(weights, weights.size());
  VSS_CHECK(values && masses);
  if (!values || !masses) {
    return Result<Distribution>::failure(!values ? values.status().code()
                                                 : masses.status().code(),
                                         "failed to create input views");
  }
  auto law = empirical(values.value(), masses.value(), limits);
  // Overwrite the input storage before it leaves scope.
  atoms.fill(99.0);
  weights.fill(0.0);
  return law;
}

void checkOwnedLaw() {
  const auto law = makeOwnedLaw();
  VSS_CHECK(law);
  if (!law) {
    return;
  }
  for (const Scalar x : {0.0, 2.0}) {
    const auto value = evaluate(law.value(), x, policy);
    VSS_CHECK(value);
    if (value) {
      const Scalar mass = x == 0.0 ? 0.25 : 0.75;
      VSS_CHECK(value.value().density_or_mass == mass);
      VSS_CHECK(value.value().cdf == (x == 0.0 ? 0.25 : 1.0));
    }
  }
  const auto m = mean(law.value(), policy, limits);
  const auto v = variance(law.value(), policy, limits);
  VSS_CHECK(m && v);
  if (m && v) {
    VSS_CHECK(std::abs(m.value() - 1.5) <= 1.0e-14);
    VSS_CHECK(std::abs(v.value() - 0.75) <= 1.0e-14);
  }
  const auto lower = quantile(law.value(), 0.25, policy);
  const auto upper = quantile(law.value(), 0.5, policy);
  VSS_CHECK(lower && upper);
  if (lower && upper) {
    VSS_CHECK(lower.value() == 0.0 && upper.value() == 2.0);
  }
}
} // namespace

int main() {
  try {
    checkOwnedLaw();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
