#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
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

Vector point(Scalar x, Scalar y) { return Vector(std::array<Scalar, 2>{x, y}); }

void vectorRootReference() {
  std::array<Scalar, 3> trials{};
  Index calls = 0U;
  Index jacobianCalls = 0U;
  const VectorFunction function = [&](ConstVectorView x) {
    if (calls < trials.size()) {
      trials.at(calls) = x.at(0U);
    }
    ++calls;
    Vector result(2U);
    result.at(0U) = (x.at(0U) * x.at(0U)) - 4.0;
    result.at(1U) = x.at(1U) - 3.0;
    return Result<Vector>::success(std::move(result));
  };
  const JacobianFunction jacobian = [&](ConstVectorView x) {
    ++jacobianCalls;
    Matrix result(2U, 2U, 0.0);
    result.at(0U, 0U) = 2.0 * x.at(0U);
    result.at(1U, 1U) = 1.0;
    return Result<Matrix>::success(std::move(result));
  };
  auto oneStep = policy;
  oneStep.max_iterations = 1U;
  const auto step =
      findVectorRoot(function, jacobian, point(0.5, 3.0), oneStep, limits);
  VSS_CHECK(step);
  if (!step) {
    return;
  }
  // The full Newton trial is 17/4. The accepted half-step is 19/8,
  // with residual 105/64. Three residual calls and one Jacobian call.
  VSS_CHECK(calls == 3U && jacobianCalls == 1U);
  VSS_CHECK(trials.at(0U) == 0.5);
  VSS_CHECK(std::abs(trials.at(1U) - (17.0 / 4.0)) < 1e-14);
  VSS_CHECK(std::abs(trials.at(2U) - (19.0 / 8.0)) < 1e-14);
  VSS_CHECK(step.value().termination == Termination::cap);
  VSS_CHECK(std::abs(step.value().value.at(0U) - (19.0 / 8.0)) < 1e-14);
  VSS_CHECK(step.value().value.at(1U) == 3.0);
  VSS_CHECK(std::abs(step.value().residual_norm - (105.0 / 64.0)) < 1e-14);
  VSS_CHECK(step.value().function_evaluations == calls);
  VSS_CHECK(step.value().jacobian_evaluations == jacobianCalls);

  const auto root =
      findVectorRoot(function, jacobian, point(1.0, 0.0), policy, limits);
  VSS_CHECK(root);
  if (root) {
    VSS_CHECK(root.value().termination == Termination::converged);
    VSS_CHECK(std::abs(root.value().value.at(0U) - 2.0) < 1e-11);
    VSS_CHECK(std::abs(root.value().value.at(1U) - 3.0) < 1e-11);
    VSS_CHECK(root.value().residual_norm < 1e-11);
  }
  const auto singular =
      findVectorRoot(function, jacobian, point(0.0, 0.0), policy, limits);
  VSS_CHECK(!singular && singular.status().code() == ErrorCode::RankDeficient);

  calls = 0U;
  const JacobianFunction forbidden = [](ConstVectorView) -> Result<Matrix> {
    throw std::runtime_error("Jacobian must not be evaluated at the root");
  };
  const auto exact =
      findVectorRoot(function, forbidden, point(2.0, 3.0), policy, limits);
  VSS_CHECK(exact);
  if (exact) {
    VSS_CHECK(exact.value().termination == Termination::converged);
    VSS_CHECK(exact.value().function_evaluations == 1U);
    VSS_CHECK(exact.value().jacobian_evaluations == 0U);
  }
  VSS_CHECK(calls == 1U);

  calls = 0U;
  const auto limited =
      findVectorRoot(function, jacobian, point(1.0, 0.0), policy,
                     {.elements = 1U, .bytes = 10000U, .evaluations = 512U});
  VSS_CHECK(!limited && limited.status().code() == ErrorCode::ResourceLimit);
  VSS_CHECK(calls == 0U);
  const auto rejected = findVectorRoot(
      function, jacobian, point(std::numeric_limits<Scalar>::infinity(), 0.0),
      policy, limits);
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
