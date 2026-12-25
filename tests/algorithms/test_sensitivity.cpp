#include "Test.hpp"
#include "vss/math/Core.hpp"
#include "vss/math/ProbabilityPolicy.hpp"
#include "vss/math/Result.hpp"
#include "vss/math/Vector.hpp"
#include "vss/math/VectorView.hpp"
#include "vss/math/covariance/Budget.hpp"
#include "vss/math/differentiation/FiniteDifference.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <utility>
#include <vss/math/Error.hpp>
#include <vss/math/covariance/Sensitivity.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::covariance;
using probability::Distribution;
using probability::Rng;

ProbabilityPolicy samplingPolicy(std::uint64_t draws) {
  return {.iteration = {.abs = 1.0e-12,
                        .rel = 1.0e-12,
                        .max_iterations = 4096U,
                        .max_evaluations = 100000U,
                        .bracket = std::nullopt},
          .max_draws = draws,
          .abs_log_error = 1.0e-10};
}

SensitivitySpec fullSpec(Index draws) {
  return {.draws = draws,
          .replicates = 64U,
          .output_dimension = 1U,
          .first_order = true,
          .total_order = true,
          .sampling = samplingPolicy(Index{2U} * 64U * draws * 2U)};
}

Vector scalarResult(Scalar value) {
  Vector result(1U);
  result.at(0U) = value;
  return result;
}

void checkIndependentlySeededSobolReplicates(bool interaction, Index draws,
                                             std::uint64_t seed) {
  const auto normal = probability::normal(0.0, 1.0);
  VSS_CHECK(normal);
  if (!normal) {
    return;
  }
  const std::array<Distribution, 2> marginals{normal.value(), normal.value()};
  const IndependentMarginals law{marginals};
  const SensitivitySpec spec = fullSpec(draws);
  const auto seedFor = [seed](Index replicate) {
    return seed + (std::uint64_t{0x9e3779b97f4a7c15ULL} *
                   static_cast<std::uint64_t>(replicate));
  };
  Rng rng(seedFor(0U));
  std::array<std::array<long double, 4>, 64> references{};
  std::array<long double, 2> firstSquares{};
  std::array<long double, 2> totalSquares{};
  long double pooledSum = 0.0L;
  long double pooledSquares = 0.0L;
  long double outputA = 0.0L;
  long double outputB = 0.0L;
  Index phase = 0U;
  Index row = 0U;
  Index replicate = 0U;

  // The callback observes the A, B, AB_0, AB_1 evaluations for each row.
  // At the end of each replicate, start a separately seeded stream and retain
  // an independently computed reference for its two first/total estimates.
  const differentiation::VectorFunction function =
      [&](ConstVectorView input) -> Result<Vector> {
    const Scalar value = interaction ? input.at(0U) * input.at(1U)
                                     : input.at(0U) + (2.0 * input.at(1U));
    const long double wide = value;
    if (phase < 2U) {
      pooledSum += wide;
      pooledSquares += wide * wide;
      if (phase == 0U) {
        outputA = wide;
      } else {
        outputB = wide;
      }
    } else {
      const Index coordinate = phase - 2U;
      const long double differenceB = outputB - wide;
      const long double differenceA = outputA - wide;
      firstSquares.at(coordinate) += differenceB * differenceB;
      totalSquares.at(coordinate) += differenceA * differenceA;
    }
    ++phase;
    if (phase == 4U) {
      phase = 0U;
      ++row;
      if (row == draws) {
        const long double count = 2.0L * static_cast<long double>(draws);
        const long double variance =
            (pooledSquares - (pooledSum * pooledSum / count)) / count;
        for (Index coordinate = 0U; coordinate < 2U; ++coordinate) {
          const long double denominator = count * variance;
          references.at(replicate).at(coordinate) =
              1.0L - (firstSquares.at(coordinate) / denominator);
          references.at(replicate).at(coordinate + 2U) =
              totalSquares.at(coordinate) / denominator;
        }
        ++replicate;
        if (replicate < spec.replicates) {
          rng = Rng(seedFor(replicate));
        }
        row = 0U;
        pooledSum = 0.0L;
        pooledSquares = 0.0L;
        firstSquares.fill(0.0L);
        totalSquares.fill(0.0L);
      }
    }
    return Result<Vector>::success(scalarResult(value));
  };

  const auto estimate = sensitivityIndices(
      function, law, spec, rng,
      {.elements = 4096U, .bytes = 1048576U, .evaluations = 40000000U});
  VSS_CHECK(estimate);
  VSS_CHECK(replicate == spec.replicates && row == 0U && phase == 0U);
  if (!estimate) {
    return;
  }
  const auto& result = estimate.value();
  VSS_CHECK(result.first_order.rows() == 1U &&
            result.first_order.columns() == 2U);
  VSS_CHECK(result.total_order.rows() == 1U &&
            result.total_order.columns() == 2U);
  VSS_CHECK(result.monte_carlo_error.rows() == 2U &&
            result.monte_carlo_error.columns() == 2U);
  bool outsideUnitInterval = false;
  for (Index coordinate = 0U; coordinate < 4U; ++coordinate) {
    long double mean = 0.0L;
    for (const auto& reference : references) {
      mean += reference.at(coordinate) /
              static_cast<long double>(references.size());
    }
    long double sumSquared = 0.0L;
    for (const auto& reference : references) {
      const long double delta = reference.at(coordinate) - mean;
      sumSquared += delta * delta;
    }
    const auto count = static_cast<long double>(references.size());
    const auto error =
        static_cast<Scalar>(std::sqrt(sumSquared / (count * (count - 1.0L))));
    const Index input = coordinate % 2U;
    const bool first = coordinate < 2U;
    const Scalar actual = first ? result.first_order.at(0U, input)
                                : result.total_order.at(0U, input);
    const Scalar reportedError =
        result.monte_carlo_error.at(first ? 0U : 1U, input);
    Scalar target = input == 0U ? 0.2 : 0.8;
    if (interaction) {
      target = first ? 0.0 : 1.0;
    }
    outsideUnitInterval = outsideUnitInterval || actual < 0.0 || actual > 1.0;
    VSS_CHECK(std::abs(actual - static_cast<Scalar>(mean)) < 1e-12);
    VSS_CHECK(std::abs(reportedError - error) < 1e-12);
    VSS_CHECK(std::abs(actual - target) <= 6.0 * error);
  }
  if (interaction) {
    VSS_CHECK(outsideUnitInterval);
  }
}

void replicatedAdditiveAndInteractionIndicesMatchAnalyticTargets() {
  const bool fullAcceptance =
      std::getenv("VSS_MATH_FULL_SENSITIVITY_ACCEPTANCE") != nullptr;
  checkIndependentlySeededSobolReplicates(
      false, fullAcceptance ? 131072U : 4096U, 0x51a17eULL);
  checkIndependentlySeededSobolReplicates(true, fullAcceptance ? 16384U : 4096U,
                                          0x1a2b3cULL);
}

void requestedShapesCallbackFailuresAndPreflightAreExplicit() {
  const auto lawValue = probability::normal(0.0, 1.0);
  VSS_CHECK(lawValue.hasValue());
  if (!lawValue) {
    return;
  }
  const std::array<Distribution, 2> marginals{lawValue.value(),
                                              lawValue.value()};
  const IndependentMarginals law{marginals};
  SensitivitySpec const spec{.draws = 16U,
                             .replicates = 4U,
                             .output_dimension = 2U,
                             .first_order = true,
                             .total_order = false,
                             .sampling = samplingPolicy(128U)};
  Rng rng(7U);
  Index evaluations = 0U;
  const differentiation::VectorFunction twoOutput =
      [&evaluations](ConstVectorView input) -> Result<Vector> {
    ++evaluations;
    Vector result(2U);
    result.at(0U) = input.at(0U) + input.at(1U);
    result.at(1U) = input.at(0U) - input.at(1U);
    return Result<Vector>::success(std::move(result));
  };
  const auto shapeResult = sensitivityIndices(
      twoOutput, law, spec, rng,
      {.elements = 128U, .bytes = 8192U, .evaluations = 256U});
  VSS_CHECK(shapeResult.hasValue());
  VSS_CHECK(evaluations == Index{4U} * 16U * 4U);
  if (shapeResult) {
    VSS_CHECK(shapeResult.value().first_order.rows() == 2U);
    VSS_CHECK(shapeResult.value().first_order.columns() == 2U);
    VSS_CHECK(shapeResult.value().total_order.rows() == 0U);
    VSS_CHECK(shapeResult.value().total_order.columns() == 0U);
    VSS_CHECK(shapeResult.value().monte_carlo_error.rows() == 2U);
    VSS_CHECK(shapeResult.value().monte_carlo_error.columns() == 2U);
  }

  Index calls = 0U;
  const differentiation::VectorFunction failing =
      [&calls](ConstVectorView) -> Result<Vector> {
    ++calls;
    return Result<Vector>::failure(ErrorCode::InvalidDomain, "injected");
  };
  Rng failureRng(8U);
  const auto failed = sensitivityIndices(
      failing, law, spec, failureRng,
      {.elements = 128U, .bytes = 8192U, .evaluations = 256U});
  VSS_CHECK(!failed.hasValue());
  VSS_CHECK(failed.status().code() == ErrorCode::CallbackFailure);
  VSS_CHECK(calls == 1U);

  calls = 0U;
  const differentiation::VectorFunction changingDimension =
      [&calls](ConstVectorView) -> Result<Vector> {
    ++calls;
    return Result<Vector>::success(Vector(calls == 1U ? 2U : 1U));
  };
  Rng changingRng(81U);
  const auto changed = sensitivityIndices(
      changingDimension, law, spec, changingRng,
      {.elements = 128U, .bytes = 8192U, .evaluations = 256U});
  VSS_CHECK(!changed.hasValue());
  VSS_CHECK(changed.status().code() == ErrorCode::DimensionMismatch);
  VSS_CHECK(calls == 2U);

  calls = 0U;
  const differentiation::VectorFunction failingAfterSuccess =
      [&calls](ConstVectorView input) -> Result<Vector> {
    ++calls;
    if (calls == 2U) {
      return Result<Vector>::failure(ErrorCode::InvalidDomain, "injected");
    }
    return Result<Vector>::success(Vector{std::array<Scalar, 2U>{
        input.at(0U) + input.at(1U), input.at(0U) - input.at(1U)}});
  };
  Rng failureAfterSuccessRng(82U);
  const auto failedAfterSuccess = sensitivityIndices(
      failingAfterSuccess, law, spec, failureAfterSuccessRng,
      {.elements = 128U, .bytes = 8192U, .evaluations = 256U});
  VSS_CHECK(!failedAfterSuccess.hasValue());
  VSS_CHECK(failedAfterSuccess.status().code() == ErrorCode::CallbackFailure);
  VSS_CHECK(calls == 2U);

  calls = 0U;
  const differentiation::VectorFunction constant =
      [&calls](ConstVectorView) -> Result<Vector> {
    ++calls;
    return Result<Vector>::success(scalarResult(4.0));
  };
  SensitivitySpec const small{.draws = 8U,
                              .replicates = 2U,
                              .output_dimension = 1U,
                              .first_order = true,
                              .total_order = true,
                              .sampling = samplingPolicy(64U)};
  Rng constantRng(9U);
  const auto zeroVariance = sensitivityIndices(
      constant, law, small, constantRng,
      {.elements = 128U, .bytes = 8192U, .evaluations = 64U});
  VSS_CHECK(!zeroVariance.hasValue());
  VSS_CHECK(zeroVariance.status().code() == ErrorCode::InvalidDomain);

  evaluations = 0U;
  Rng limitedRng(10U);
  const auto denied =
      sensitivityIndices(twoOutput, law, spec, limitedRng,
                         {.elements = 128U, .bytes = 8192U, .evaluations = 1U});
  VSS_CHECK(!denied.hasValue());
  VSS_CHECK(denied.status().code() == ErrorCode::ResourceLimit);
  VSS_CHECK(evaluations == 0U);

  evaluations = 0U;
  Rng storageLimitedRng(11U);
  const auto storageDenied =
      sensitivityIndices(twoOutput, law, spec, storageLimitedRng,
                         {.elements = 1U, .bytes = 8192U, .evaluations = 256U});
  VSS_CHECK(!storageDenied.hasValue());
  VSS_CHECK(storageDenied.status().code() == ErrorCode::ResourceLimit);
  VSS_CHECK(evaluations == 0U);
}

void uncertaintyBudgetAliasRetainsCrossTerms() {
  Matrix jacobian(1U, 2U, 1.0);
  Matrix left = Matrix(1U, 1U, 1.0);
  Matrix right = Matrix(1U, 1U, 1.0);
  Matrix crossCovariance = Matrix(1U, 1U, 0.5);
  const std::array<Index, 1U> leftCoordinate{0U};
  const std::array<Index, 1U> rightCoordinate{1U};
  const std::array<SourceBlock, 2U> sources{{
      {.id = 1U, .coordinates = leftCoordinate, .covariance = left.view()},
      {.id = 2U, .coordinates = rightCoordinate, .covariance = right.view()},
  }};
  const std::array<SourceCrossBlock, 1U> cross{{
      {.left = 1U, .right = 2U, .covariance = crossCovariance.view()},
  }};
  const auto result = uncertaintyBudget(
      jacobian.view(), sources, cross, DependencePolicy::exact_joint,
      {.elements = 128U, .bytes = 8192U, .evaluations = 0U});
  VSS_CHECK(result.hasValue());
  if (result) {
    VSS_CHECK(std::abs(result.value().covariance.at(0U, 0U) - 3.0) < 1.0e-12);
    const auto terms = result.value().terms.view();
    VSS_CHECK(terms.size() == 3U);
    if (terms.size() == 3U) {
      VSS_CHECK(terms[0U].left == 1U && terms[0U].right == 1U);
      VSS_CHECK(terms[1U].left == 1U && terms[1U].right == 2U);
      VSS_CHECK(terms[2U].left == 2U && terms[2U].right == 2U);
      VSS_CHECK(std::abs(terms[0U].contribution.at(0U, 0U) - 1.0) < 1.0e-12);
      VSS_CHECK(std::abs(terms[1U].contribution.at(0U, 0U) - 1.0) < 1.0e-12);
      VSS_CHECK(std::abs(terms[2U].contribution.at(0U, 0U) - 1.0) < 1.0e-12);
      const Scalar contributionSum = terms[0U].contribution.at(0U, 0U) +
                                     terms[1U].contribution.at(0U, 0U) +
                                     terms[2U].contribution.at(0U, 0U);
      VSS_CHECK(std::abs(contributionSum -
                         result.value().covariance.at(0U, 0U)) < 1.0e-12);
    }
  }
}

void finiteSensitivityEstimatesAreNotClipped() {
  const auto uniform = probability::uniform(0.0, 1.0);
  VSS_CHECK(uniform.hasValue());
  if (!uniform) {
    return;
  }
  const std::array<Distribution, 2U> marginals{uniform.value(),
                                               uniform.value()};
  const IndependentMarginals law{marginals};
  const SensitivitySpec spec{.draws = 8U,
                             .replicates = 8U,
                             .output_dimension = 1U,
                             .first_order = true,
                             .total_order = true,
                             .sampling = samplingPolicy(1024U)};
  const differentiation::VectorFunction interaction =
      [](ConstVectorView input) -> Result<Vector> {
    return Result<Vector>::success(scalarResult(input.at(0U) * input.at(1U)));
  };
  Rng rng(7U);
  const auto result = sensitivityIndices(
      interaction, law, spec, rng,
      {.elements = 4096U, .bytes = 1048576U, .evaluations = 4096U});
  VSS_CHECK(result.hasValue());
  if (result) {
    const Scalar finiteEstimate = result.value().first_order.at(0U, 1U);
    VSS_CHECK(std::isfinite(finiteEstimate));
    VSS_CHECK(finiteEstimate < 0.0);
  }
}
} // namespace

int main() try {
  replicatedAdditiveAndInteractionIndicesMatchAnalyticTargets();
  requestedShapesCallbackFailuresAndPreflightAreExplicit();
  uncertaintyBudgetAliasRetainsCrossTerms();
  finiteSensitivityEstimatesAreNotClipped();
} catch (...) {
  return 1;
}

// VSS-MATH-TRACEABILITY: C093 CASE-C093.sobol-additive-normal
// VSS-MATH-TRACEABILITY: C093 CASE-C093.sobol-callback-failure
// VSS-MATH-TRACEABILITY: C093 CASE-C093.sobol-interaction-normal
// VSS-MATH-TRACEABILITY: C093 CASE-C093.sobol-output-shape
// VSS-MATH-TRACEABILITY: C093 CASE-C093.sobol-zero-variance
// VSS-MATH-TRACEABILITY: C093 CASE-C093.uncertainty-budget.cross-term
