#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Roots.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/linear/Iterative.hpp>
#include <vss/math/linear/SolvePolicy.hpp>

namespace {
using namespace vss::math;

constexpr IterPolicy policy{.abs = 1e-12,
                            .rel = 1e-12,
                            .max_iterations = 128U,
                            .max_evaluations = 512U,
                            .bracket = std::nullopt};
constexpr Limits limits{.elements = 100U, .bytes = 10000U, .evaluations = 512U};

Vector initial() { return Vector(std::array<Scalar, 2>{0.25, 2.0}); }

void vectorRootReference() {
  std::array<Scalar, 3> trials{};
  Index calls = 0U;
  const VectorFunction function = [&](ConstVectorView x) {
    if (calls < trials.size()) {
      trials.at(calls) = x.at(0U);
    }
    ++calls;
    Vector result(2U);
    result.at(0U) = (x.at(0U) * x.at(0U)) - 1.0;
    result.at(1U) = x.at(1U) - 2.0;
    return Result<Vector>::success(std::move(result));
  };
  const JacobianFunction jacobian = [](ConstVectorView x) {
    Matrix result(2U, 2U, 0.0);
    result.at(0U, 0U) = 2.0 * x.at(0U);
    result.at(1U, 1U) = 1.0;
    return Result<Matrix>::success(std::move(result));
  };
  auto oneStep = policy;
  oneStep.max_iterations = 1U;
  const auto step =
      findVectorRoot(function, jacobian, initial(), oneStep, limits);
  VSS_CHECK(step);
  if (!step) {
    return;
  }
  // At x=1/4 the Newton direction is 15/8. The full step increases
  // the residual, and the half step decreases it.
  VSS_CHECK(calls == 3U);
  VSS_CHECK(trials.at(0U) == 0.25);
  VSS_CHECK(std::abs(trials.at(1U) - 2.125) < 1e-14);
  VSS_CHECK(std::abs(trials.at(2U) - 1.1875) < 1e-14);
  VSS_CHECK(step.value().termination == Termination::cap);
  VSS_CHECK(std::abs(step.value().value.at(0U) - 1.1875) < 1e-14);
  VSS_CHECK(step.value().value.at(1U) == 2.0);
  VSS_CHECK(step.value().function_evaluations == calls);
  VSS_CHECK(step.value().jacobian_evaluations == 1U);
  const auto root =
      findVectorRoot(function, jacobian, initial(), policy, limits);
  VSS_CHECK(root);
  if (root) {
    VSS_CHECK(root.value().termination == Termination::converged);
    VSS_CHECK(std::abs(root.value().value.at(0U) - 1.0) < 1e-11);
    VSS_CHECK(std::abs(root.value().value.at(1U) - 2.0) < 1e-11);
    VSS_CHECK(root.value().residual_norm < 1e-11);
  }
  calls = 0U;
  const auto limited =
      findVectorRoot(function, jacobian, initial(), policy,
                     {.elements = 1U, .bytes = 10000U, .evaluations = 512U});
  VSS_CHECK(!limited && limited.status().code() == ErrorCode::ResourceLimit);
  VSS_CHECK(calls == 0U);
  auto invalid = initial();
  invalid.at(0U) = std::numeric_limits<Scalar>::infinity();
  const auto rejected =
      findVectorRoot(function, jacobian, std::move(invalid), policy, limits);
  VSS_CHECK(!rejected && rejected.status().code() == ErrorCode::NonFiniteInput);
  VSS_CHECK(calls == 0U);
}
} // namespace

int main() try {
  vectorRootReference();
  return 0;
} catch (...) {
  return 1;
}
