#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vss/math/AffineMaps.hpp>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/FirstMoment.hpp>
#include <vss/math/Geometry.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/MultivariateMoments.hpp>
#include <vss/math/Operations.hpp>
#include <vss/math/PrintOptions.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/SampleView.hpp>
#include <vss/math/Tensor.hpp>
#include <vss/math/TensorDecomposition.hpp>
#include <vss/math/TensorElementwise.hpp>
#include <vss/math/TensorOperations.hpp>
#include <vss/math/TensorShape.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/covariance/Conditioning.hpp>
#include <vss/math/covariance/Covariance.hpp>
#include <vss/math/covariance/Diagnostics.hpp>
#include <vss/math/covariance/PropagationResult.hpp>
#include <vss/math/covariance/Structured.hpp>
#include <vss/math/covariance/TaylorCertificate.hpp>
#include <vss/math/covariance/UncertaintySummary.hpp>
#include <vss/math/linear/Complex.hpp>
#include <vss/math/linear/Decomposition.hpp>
#include <vss/math/linear/FactorizationOptions.hpp>
#include <vss/math/linear/InverseDifferential.hpp>
#include <vss/math/linear/Iterative.hpp>
#include <vss/math/linear/LU.hpp>
#include <vss/math/linear/RankAware.hpp>
#include <vss/math/linear/Reduction.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/linear/Sparse.hpp>
#include <vss/math/linear/Structured.hpp>
#include <vss/math/probability/Composite.hpp>
#include <vss/math/probability/DistributionMoments.hpp>
#include <vss/math/probability/Gaussian.hpp>
#include <vss/math/probability/Likelihood.hpp>
#include <vss/math/probability/MomentBounds.hpp>
#include <vss/math/probability/SamplingDesign.hpp>
#include <vss/math/signal/Autoregression.hpp>
#include <vss/math/signal/ChangePoint.hpp>
#include <vss/math/signal/Dependence.hpp>
#include <vss/math/signal/FilterDesign.hpp>
#include <vss/math/signal/Filtering.hpp>
#include <vss/math/signal/Fourier.hpp>
#include <vss/math/signal/LaggedMoments.hpp>
#include <vss/math/signal/Series.hpp>
#include <vss/math/signal/Smoothing.hpp>
#include <vss/math/signal/Spectral.hpp>
#include <vss/math/signal/Stability.hpp>
#include <vss/math/signal/StateSpace.hpp>
#include <vss/math/signal/TemporalUtilities.hpp>
#include <vss/math/signal/TimeFrequency.hpp>
#include <vss/math/signal/Wavelet.hpp>
#include <vss/math/statistics/Circular.hpp>
#include <vss/math/statistics/Cumulants.hpp>
#include <vss/math/statistics/Dependence.hpp>
#include <vss/math/statistics/DependentInference.hpp>
#include <vss/math/statistics/Descriptive.hpp>
#include <vss/math/statistics/Diagnostics.hpp>
#include <vss/math/statistics/Empirical.hpp>
#include <vss/math/statistics/EstimatorDiagnostics.hpp>
#include <vss/math/statistics/Inference.hpp>
#include <vss/math/statistics/Missing.hpp>
#include <vss/math/statistics/MomentDiagnostics.hpp>
#include <vss/math/statistics/MomentState.hpp>
#include <vss/math/statistics/Moments.hpp>
#include <vss/math/statistics/Order.hpp>
#include <vss/math/statistics/Population.hpp>
#include <vss/math/statistics/QuantileState.hpp>
#include <vss/math/statistics/RatioEstimate.hpp>
#include <vss/math/statistics/Robust.hpp>
#include <vss/math/statistics/Weighted.hpp>
#include <vss/math/version.hpp>

namespace {

bool require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "math_consumer: " << message << '\n';
    return false;
  }
  return true;
}

template <class ResultType>
bool requireError(const ResultType& result, vss::math::ErrorCode code,
                  const char* message) {
  return require(!result.hasValue() && result.status().code() == code, message);
}

template <std::size_t N>
vss::math::Matrix
matrixFromArray(const std::array<vss::math::Scalar, N>& values,
                vss::math::Extent rows, vss::math::Extent columns) {
  vss::math::Matrix result(rows, columns);
  for (std::size_t index = 0U; index < N; ++index) {
    result.at(index / columns, index % columns) = values[index];
  }
  return result;
}

bool verifyInstalledGeometryAnchors() {
  using namespace vss::math;
  using Rotation =
      Result<Vector> (*)(ConstVectorView, ConstMatrixView, Tolerance, Limits);
  using Normalize = Result<VectorDifferential> (*)(ConstVectorView, Limits);
  using Wrap = Result<Scalar> (*)(Scalar, Scalar, Scalar);
  using LocalCovariance =
      Result<Matrix> (*)(ConstMatrixView, ConstMatrixView, Limits);
  static_assert(std::is_same_v<decltype(&rotationTransform), Rotation>);
  static_assert(
      std::is_same_v<decltype(&normalizeVectorDerivatives), Normalize>);
  static_assert(std::is_same_v<decltype(&wrappedAngularResidual), Wrap>);
  static_assert(
      std::is_same_v<decltype(&localCoordinateCovariance), LocalCovariance>);
  constexpr Limits limits{256U, 16384U, 100U};
  constexpr Tolerance tolerance{1.0e-13, 1.0e-13};
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  const Vector input{std::array{2.0, 0.0}};
  const Vector zero{std::array{0.0, 0.0}};
  const Vector nonfinite{std::array{infinity, 0.0}};
  const auto wrapped = wrappedAngularResidual(5.0, 355.0, 360.0);
  const auto tie = wrappedAngularResidual(180.0, 0.0, 360.0);
  if (!require(wrapped && wrapped.value() == 10.0 && tie &&
                   tie.value() == -180.0,
               "installed wrapped residual failed") ||
      !requireError(wrappedAngularResidual(infinity, 0.0, 360.0),
                    ErrorCode::NonFiniteInput,
                    "installed angle input failed") ||
      !requireError(wrappedAngularResidual(1.0, 0.0, 0.0),
                    ErrorCode::InvalidDomain,
                    "installed angle period failed")) {
    return false;
  }
  Matrix rotation(2U, 2U, 0.0);
  rotation.at(0U, 1U) = -1.0;
  rotation.at(1U, 0U) = 1.0;
  Matrix reflection(2U, 2U, 0.0);
  reflection.at(0U, 0U) = 1.0;
  reflection.at(1U, 1U) = -1.0;
  const auto rotated =
      rotationTransform(input.view(), rotation.view(), tolerance, limits);
  if (!require(rotated && rotated.value().size() == 2U &&
                   std::abs(rotated.value().at(0U)) < 1.0e-14 &&
                   std::abs(rotated.value().at(1U) - 2.0) < 1.0e-14,
               "installed rotation failed") ||
      !requireError(
          rotationTransform(input.view(), reflection.view(), tolerance, limits),
          ErrorCode::InvalidDomain, "installed reflection failed") ||
      !requireError(rotationTransform(nonfinite.view(), rotation.view(),
                                      tolerance, limits),
                    ErrorCode::NonFiniteInput,
                    "installed rotation input failed") ||
      !requireError(rotationTransform(input.view(), rotation.view(), tolerance,
                                      Limits{1U, 8U, 0U}),
                    ErrorCode::ResourceLimit,
                    "installed rotation limit failed")) {
    return false;
  }
  const auto normalized = normalizeVectorDerivatives(input.view(), limits);
  const std::array<Index, 3U> hessianIndex{0U, 1U, 1U};
  if (!require(normalized && normalized.value().value.size() == 2U &&
                   normalized.value().value.at(0U) == 1.0 &&
                   normalized.value().value.at(1U) == 0.0 &&
                   normalized.value().jacobian.at(1U, 1U) == 0.5 &&
                   normalized.value().hessian &&
                   normalized.value().hessian->at(hessianIndex) == -0.25,
               "installed normalization differential failed") ||
      !requireError(normalizeVectorDerivatives(zero.view(), limits),
                    ErrorCode::InvalidDomain, "installed zero norm failed") ||
      !requireError(normalizeVectorDerivatives(nonfinite.view(), limits),
                    ErrorCode::NonFiniteInput, "installed norm input failed") ||
      !requireError(
          normalizeVectorDerivatives(input.view(), Limits{1U, 8U, 0U}),
          ErrorCode::ResourceLimit, "installed norm limit failed")) {
    return false;
  }

  Matrix jacobian(2U, 2U, 1.0);
  jacobian.at(1U, 1U) = -1.0;
  Matrix covariance(2U, 2U, 0.0);
  covariance.at(0U, 0U) = 4.0;
  covariance.at(1U, 1U) = 9.0;
  const auto mapped =
      localCoordinateCovariance(jacobian.view(), covariance.view(), limits);
  Matrix wrong(3U, 3U, 0.0);
  Matrix overflowJacobian(2U, 2U, 0.0);
  overflowJacobian.at(0U, 0U) = std::numeric_limits<Scalar>::max() / 2.0;
  overflowJacobian.at(1U, 1U) = 1.0;
  Matrix unit(2U, 2U, 0.0);
  unit.at(0U, 0U) = 1.0;
  unit.at(1U, 1U) = 1.0;
  return require(mapped && mapped.value().at(0U, 0U) == 13.0 &&
                     mapped.value().at(0U, 1U) == -5.0 &&
                     mapped.value().at(1U, 0U) == -5.0 &&
                     mapped.value().at(1U, 1U) == 13.0,
                 "installed local covariance failed") &&
         requireError(
             localCoordinateCovariance(jacobian.view(), wrong.view(), limits),
             ErrorCode::DimensionMismatch,
             "installed covariance dimensions failed") &&
         requireError(localCoordinateCovariance(overflowJacobian.view(),
                                                unit.view(), limits),
                      ErrorCode::NonFiniteResult,
                      "installed covariance range failed");
}

bool verifyInstalledKnownErrorCovariance() {
  using namespace vss::math;
  Matrix difference(1U, 2U);
  difference.at(0U, 0U) = 1.0;
  difference.at(0U, 1U) = -1.0;
  Matrix observedError(2U, 2U);
  observedError.at(0U, 0U) = 7.0;
  observedError.at(0U, 1U) = 2.0;
  observedError.at(1U, 0U) = 2.0;
  observedError.at(1U, 1U) = 1.0;
  Matrix signalError(2U, 2U);
  signalError.at(0U, 0U) = 4.0;
  signalError.at(0U, 1U) = 1.0;
  signalError.at(1U, 0U) = 1.0;
  signalError.at(1U, 1U) = 1.0;
  const auto recovered =
      covariance::propagateCovariance(difference.view(), observedError.view());
  Matrix transform(2U, 2U);
  transform.at(0U, 0U) = 1.0;
  transform.at(0U, 1U) = 1.0;
  transform.at(1U, 1U) = 1.0;
  const auto reconstructed =
      covariance::propagateCovariance(transform.view(), signalError.view());
  if (!require(recovered && recovered.value().at(0U, 0U) == 4.0 &&
                   reconstructed && reconstructed.value().at(0U, 0U) == 7.0 &&
                   reconstructed.value().at(0U, 1U) == 2.0 &&
                   reconstructed.value().at(1U, 1U) == 1.0,
               "installed known-error covariance failed")) {
    return false;
  }
  Matrix independentObserved(2U, 2U);
  independentObserved.at(0U, 0U) = 7.0;
  independentObserved.at(1U, 1U) = 1.0;
  const auto omittedObserved = covariance::propagateCovariance(
      difference.view(), independentObserved.view());
  Matrix incompleteObserved(2U, 2U);
  incompleteObserved.at(0U, 0U) = 7.0;
  incompleteObserved.at(0U, 1U) = 1.0;
  incompleteObserved.at(1U, 0U) = 1.0;
  incompleteObserved.at(1U, 1U) = 1.0;
  const auto omittedSignalCross = covariance::propagateCovariance(
      difference.view(), incompleteObserved.view());
  Matrix indefinite(2U, 2U, 2.0);
  indefinite.at(0U, 0U) = 1.0;
  indefinite.at(1U, 1U) = 1.0;
  Matrix singular(2U, 2U, 1.0);
  const auto cancelled =
      covariance::propagateCovariance(difference.view(), singular.view());
  return require(omittedObserved && omittedObserved.value().at(0U, 0U) == 8.0 &&
                     omittedSignalCross &&
                     omittedSignalCross.value().at(0U, 0U) == 6.0 &&
                     cancelled && cancelled.value().at(0U, 0U) == 0.0,
                 "installed covariance cross terms failed") &&
         requireError(covariance::propagateCovariance(difference.view(),
                                                      indefinite.view()),
                      ErrorCode::NotPositiveSemidefinite,
                      "installed indefinite covariance accepted");
}

bool verifyInstalledCovarianceUncertaintyAnchors() {
  using namespace vss::math;
  using namespace vss::math::statistics;
  using CovarianceUncertainty = Result<Estimate<Matrix>> (*)(
      ConstMatrixView, Index, const CovarianceUncertaintySpec&, Limits);
  using CovarianceBootstrap = Result<BootstrapResult> (*)(
      const SampleView&, const BootstrapPolicy&, probability::Rng&, Limits);
  static_assert(std::is_same_v<decltype(&covarianceEstimatorUncertainty),
                               CovarianceUncertainty>);
  static_assert(std::is_same_v<decltype(&bootstrapCovarianceUncertainty),
                               CovarianceBootstrap>);
  constexpr Limits limits{4096U, 32768U, 4096U};
  const std::array<CovarianceEntry, 1U> scalarEntry{{{0U, 0U}}};
  const CovarianceUncertaintySpec scalarSpec{NormalIID{true}, false,
                                             scalarEntry};
  Matrix scalar(1U, 1U, 4.0);
  const auto model =
      covarianceEstimatorUncertainty(scalar.view(), 5U, scalarSpec, limits);
  if (!require(model && model.value().value.rows() == 1U &&
                   model.value().value.columns() == 1U &&
                   model.value().value.at(0U, 0U) == 8.0 &&
                   model.value().diagnostics.estimand == Estimand::estimate &&
                   model.value().diagnostics.weight == WeightRule::fixed_iid &&
                   model.value().diagnostics.center == CenterRule::estimated &&
                   model.value().diagnostics.approximation ==
                       Approximation::exact &&
                   model.value().diagnostics.global.input == 5U &&
                   model.value().diagnostics.global.valid == 5U &&
                   model.value().diagnostics.global.degrees_of_freedom == 4.0 &&
                   !model.value().diagnostics.sampling_error &&
                   model.value().diagnostics.algorithm ==
                       "Gaussian-IID model covariance of covariance" &&
                   model.value().diagnostics.premises.find("true Sigma") !=
                       std::string::npos &&
                   !model.value().error_covariance,
               "installed model covariance uncertainty failed") ||
      !requireError(
          covarianceEstimatorUncertainty(scalar.view(), 1U, scalarSpec, limits),
          ErrorCode::InvalidDomain, "installed covariance count failed") ||
      !requireError(covarianceEstimatorUncertainty(
                        scalar.view(), 5U,
                        {NormalIID{false}, false, scalarEntry}, limits),
                    ErrorCode::InvalidDomain,
                    "installed covariance premise failed")) {
    return false;
  }

  Matrix diagonal(2U, 2U, 0.0);
  diagonal.at(0U, 0U) = 1.0;
  diagonal.at(1U, 1U) = 2.0;
  const std::array<CovarianceEntry, 3U> selected{
      {{0U, 0U}, {1U, 1U}, {0U, 1U}}};
  const auto selectedModel = covarianceEstimatorUncertainty(
      diagonal.view(), 5U, {NormalIID{true}, false, selected}, limits);
  if (!require(selectedModel && selectedModel.value().value.rows() == 3U &&
                   selectedModel.value().value.columns() == 3U,
               "installed selected covariance shape failed")) {
    return false;
  }
  constexpr std::array<std::array<Scalar, 3U>, 3U> expected{
      {{{0.5, 0.0, 0.0}}, {{0.0, 2.0, 0.0}}, {{0.0, 0.0, 0.5}}}};
  for (Index row = 0U; row < 3U; ++row) {
    for (Index column = 0U; column < 3U; ++column) {
      if (!require(std::abs(selectedModel.value().value.at(row, column) -
                            expected.at(row).at(column)) < 1.0e-12,
                   "installed selected covariance ordering failed")) {
        return false;
      }
    }
  }

  Matrix rows(3U, 2U);
  for (Index row = 0U; row < 3U; ++row) {
    rows.at(row, 0U) = static_cast<Scalar>(row + 1U);
    rows.at(row, 1U) = 2.0 * rows.at(row, 0U);
  }
  const std::array<Index, 1U> shape{2U};
  const SampleView sample{rows.view(), shape, {}};
  const BootstrapPolicy policy{.kind = BootstrapKind::iid,
                               .block_length = 1U,
                               .draws = 32U,
                               .confidence = 0.8,
                               .interval = QuantileInterval::percentile,
                               .invalid = InvalidDraw::reject};
  probability::Rng rng(71U);
  const auto paired =
      bootstrapCovarianceUncertainty(sample, policy, rng, limits);
  if (!require(paired && paired.value().estimates.rows() == policy.draws &&
                   paired.value().estimates.columns() == 4U &&
                   paired.value().intervals.rows() == 4U &&
                   paired.value().intervals.columns() == 2U &&
                   paired.value().rejected == 0U,
               "installed covariance bootstrap shape failed")) {
    return false;
  }
  for (Index row = 0U; row < policy.draws; ++row) {
    const Scalar variance = paired.value().estimates.at(row, 0U);
    if (!require(std::abs(paired.value().estimates.at(row, 1U) -
                          2.0 * variance) < 1.0e-12 &&
                     std::abs(paired.value().estimates.at(row, 3U) -
                              4.0 * variance) < 1.0e-12,
                 "installed covariance bootstrap pairing failed")) {
      return false;
    }
  }
  for (Index endpoint = 0U; endpoint < 2U; ++endpoint) {
    const Scalar variance = paired.value().intervals.at(0U, endpoint);
    if (!require(std::abs(paired.value().intervals.at(1U, endpoint) -
                          2.0 * variance) < 1.0e-12 &&
                     std::abs(paired.value().intervals.at(3U, endpoint) -
                              4.0 * variance) < 1.0e-12,
                 "installed covariance bootstrap interval pairing failed")) {
      return false;
    }
  }
  for (Index row = 0U; row < 3U; ++row) {
    rows.at(row, 0U) = 4.0;
    rows.at(row, 1U) = -2.0;
  }
  probability::Rng constantRng(72U);
  const auto constant =
      bootstrapCovarianceUncertainty(sample, policy, constantRng, limits);
  if (!require(constant && constant.value().rejected == 0U,
               "installed constant covariance bootstrap failed")) {
    return false;
  }
  for (Index row = 0U; row < constant.value().intervals.rows(); ++row) {
    for (Index column = 0U; column < constant.value().intervals.columns();
         ++column) {
      if (!require(constant.value().intervals.at(row, column) == 0.0,
                   "installed constant covariance interval failed")) {
        return false;
      }
    }
  }
  return true;
}

bool verifyRobustOrderStatisticContracts() {
  using namespace vss::math;

  constexpr Limits ample{4096U, 262144U, 0U};
  const Vector values{std::array<Scalar, 4U>{1.0, 2.0, 3.0, 5.0}};
  const auto mad =
      statistics::medianAbsoluteDeviation(values.view(), 1.0, ample);
  const auto linearIqr = statistics::interquartileRange(
      values.view(), QuantileRule::linear, ample);
  const auto inverseIqr = statistics::interquartileRange(
      values.view(), QuantileRule::inverse_empirical, ample);
  if (!require(mad.hasValue() && mad.value() == 1.0 && linearIqr.hasValue() &&
                   linearIqr.value() == 1.75 && inverseIqr.hasValue() &&
                   inverseIqr.value() == 2.0,
               "installed MAD/IQR rules disagree with their contracts")) {
    return false;
  }

  const Vector empty;
  if (!requireError(
          statistics::medianAbsoluteDeviation(empty.view(), 1.0, ample),
          ErrorCode::InsufficientSamples,
          "installed MAD accepted an empty sample") ||
      !requireError(statistics::interquartileRange(empty.view(),
                                                   QuantileRule::linear, ample),
                    ErrorCode::InsufficientSamples,
                    "installed IQR accepted an empty sample") ||
      !requireError(
          statistics::medianAbsoluteDeviation(values.view(), -1.0, ample),
          ErrorCode::InvalidDomain,
          "installed MAD accepted a negative scale")) {
    return false;
  }

  const auto zeroScale =
      statistics::medianAbsoluteDeviation(values.view(), 0.0, ample);
  if (!require(zeroScale.hasValue() && zeroScale.value() == 0.0,
               "installed MAD rejected the valid zero scale")) {
    return false;
  }

  const Vector nonfinite{
      std::array<Scalar, 2U>{1.0, std::numeric_limits<Scalar>::infinity()}};
  if (!requireError(
          statistics::medianAbsoluteDeviation(nonfinite.view(), 1.0, ample),
          ErrorCode::NonFiniteInput,
          "installed MAD accepted non-finite input") ||
      !requireError(statistics::interquartileRange(nonfinite.view(),
                                                   QuantileRule::linear, ample),
                    ErrorCode::NonFiniteInput,
                    "installed IQR accepted non-finite input")) {
    return false;
  }
  constexpr Limits tooSmall{1U, 262144U, 0U};
  if (!requireError(statistics::interquartileRange(
                        values.view(), QuantileRule::linear, tooSmall),
                    ErrorCode::ResourceLimit,
                    "installed IQR ignored its element limit")) {
    return false;
  }

  const Scalar maximum = std::numeric_limits<Scalar>::max();
  const Vector wideMad{std::array<Scalar, 4U>{-1.0, 1.0, 3.0, 5.0}};
  if (!requireError(
          statistics::medianAbsoluteDeviation(wideMad.view(), maximum, ample),
          ErrorCode::NonFiniteResult,
          "installed MAD returned an unrepresentable result")) {
    return false;
  }
  const Vector wideIqr{
      std::array<Scalar, 4U>{-maximum, -maximum, maximum, maximum}};
  return requireError(statistics::interquartileRange(
                          wideIqr.view(), QuantileRule::linear, ample),
                      ErrorCode::NonFiniteResult,
                      "installed IQR returned an unrepresentable range");
}

bool verifyPopulationCovarianceContracts() {
  using namespace vss::math;

  constexpr Limits ample{4096U, 262144U, 0U};
  constexpr statistics::PopulationPolicy empirical{
      .normalization = statistics::VarianceMode::empirical,
      .missingness = statistics::MissingMode::reject,
      .estimand = Estimand::observed};
  constexpr statistics::PopulationPolicy samplePolicy{
      .normalization = statistics::VarianceMode::iid_sample,
      .missingness = statistics::MissingMode::reject,
      .estimand = Estimand::observed};
  constexpr statistics::CenterSpec estimated{.rule = CenterRule::estimated,
                                             .center = std::nullopt};

  const Matrix left = matrixFromArray(
      std::array<Scalar, 6U>{0.0, 1.0, 1.0, 0.0, 2.0, 2.0}, 3U, 2U);
  const Matrix right = matrixFromArray(
      std::array<Scalar, 6U>{2.0, 0.0, 1.0, 4.0, 5.0, 1.0}, 3U, 2U);
  constexpr std::array<Index, 1U> shape{2U};
  const SampleView leftView{
      .rows = left.view(), .observation_shape = shape, .valid = {}};
  const SampleView rightView{
      .rows = right.view(), .observation_shape = shape, .valid = {}};
  const auto cross = statistics::crossCovariance(leftView, rightView, estimated,
                                                 estimated, empirical, ample);
  const auto reverse = statistics::crossCovariance(
      rightView, leftView, estimated, estimated, empirical, ample);
  if (!require(
          cross.hasValue() && reverse.hasValue() &&
              cross.value().value.rows() == 2U &&
              cross.value().value.columns() == 2U &&
              cross.value().value.at(0U, 0U) == 1.0 &&
              std::abs(cross.value().value.at(0U, 1U) - 1.0 / 3.0) < 1.0e-12 &&
              std::abs(cross.value().value.at(1U, 0U) - 4.0 / 3.0) < 1.0e-12 &&
              cross.value().value.at(1U, 1U) == -1.0 &&
              reverse.value().value.rows() == 2U &&
              reverse.value().value.columns() == 2U &&
              reverse.value().value.at(0U, 0U) ==
                  cross.value().value.at(0U, 0U) &&
              reverse.value().value.at(0U, 1U) ==
                  cross.value().value.at(1U, 0U) &&
              reverse.value().value.at(1U, 0U) ==
                  cross.value().value.at(0U, 1U) &&
              reverse.value().value.at(1U, 1U) ==
                  cross.value().value.at(1U, 1U),
          "installed cross-covariance lost shape, values, or orientation")) {
    return false;
  }

  const Matrix scalarLeft =
      matrixFromArray(std::array<Scalar, 3U>{1.0, 2.0, 4.0}, 3U, 1U);
  const Matrix scalarRight =
      matrixFromArray(std::array<Scalar, 3U>{2.0, 1.0, 5.0}, 3U, 1U);
  const auto scalarEmpirical =
      statistics::crossCovariance(SampleView{.rows = scalarLeft.view()},
                                  SampleView{.rows = scalarRight.view()},
                                  estimated, estimated, empirical, ample);
  const auto scalarSample =
      statistics::crossCovariance(SampleView{.rows = scalarLeft.view()},
                                  SampleView{.rows = scalarRight.view()},
                                  estimated, estimated, samplePolicy, ample);
  if (!require(
          scalarEmpirical.hasValue() && scalarSample.hasValue() &&
              std::abs(scalarEmpirical.value().value.at(0U, 0U) - 16.0 / 9.0) <
                  1.0e-12 &&
              std::abs(scalarSample.value().value.at(0U, 0U) - 8.0 / 3.0) <
                  1.0e-12,
          "installed scalar cross-covariance normalization is incorrect")) {
    return false;
  }

  Matrix retained = matrixFromArray(
      std::array<Scalar, 6U>{1.0, 2.0, 3.0, 6.0, 100.0, 200.0}, 3U, 2U);
  constexpr std::array<std::uint8_t, 6U> valid{1U, 1U, 1U, 1U, 0U, 0U};
  constexpr std::array<Index, 1U> vectorShape{2U};
  const SampleView masked{.rows = retained.view(),
                          .observation_shape = vectorShape,
                          .valid = valid};
  const statistics::PopulationPolicy commonSupport{
      .normalization = statistics::VarianceMode::empirical,
      .missingness = statistics::MissingMode::complete_row,
      .estimand = Estimand::observed};
  const statistics::PopulationPolicy commonSample{
      .normalization = statistics::VarianceMode::iid_sample,
      .missingness = statistics::MissingMode::complete_row,
      .estimand = Estimand::observed};
  const auto retainedCovariance =
      statistics::covarianceMatrix(masked, estimated, commonSupport, ample);
  const auto retainedSampleCovariance =
      statistics::covarianceMatrix(masked, estimated, commonSample, ample);
  Vector origin(2U, 0.0);
  const statistics::CenterSpec knownOrigin{.rule = CenterRule::known,
                                           .center = origin.view()};
  const statistics::PopulationPolicy knownCenter{
      .normalization = statistics::VarianceMode::known_center,
      .missingness = statistics::MissingMode::complete_row,
      .estimand = Estimand::observed};
  const auto knownCenterCovariance =
      statistics::covarianceMatrix(masked, knownOrigin, knownCenter, ample);
  if (!require(retainedCovariance.hasValue() &&
                   retainedCovariance.value().diagnostics.global.valid == 2U &&
                   retainedCovariance.value().value.at(0U, 1U) == 2.0 &&
                   retainedSampleCovariance.hasValue() &&
                   retainedSampleCovariance.value().value.at(0U, 1U) == 4.0 &&
                   knownCenterCovariance.hasValue() &&
                   knownCenterCovariance.value().value.at(0U, 1U) == 10.0,
               "installed covariance did not retain common complete rows")) {
    return false;
  }

  const Matrix oneRow = matrixFromArray(std::array<Scalar, 1U>{1.0}, 1U, 1U);
  const Matrix twoRows =
      matrixFromArray(std::array<Scalar, 2U>{1.0, 2.0}, 2U, 1U);
  const auto mismatch = statistics::crossCovariance(
      SampleView{.rows = oneRow.view()}, SampleView{.rows = twoRows.view()},
      estimated, estimated, empirical, ample);
  return requireError(mismatch, ErrorCode::DimensionMismatch,
                      "installed cross-covariance accepted mismatched rows");
}

bool verifyCorrelationContracts() {
  using namespace vss::math;

  constexpr Limits ample{4096U, 262144U, 0U};
  SolvePolicy policy{};
  policy.iteration.max_iterations = 128U;
  policy.rank = RankPolicy::supported_subspace;
  policy.reciprocal_condition_floor = 0.5;
  const Matrix covariance =
      matrixFromArray(std::array<Scalar, 4U>{4.0, 3.0, 3.0, 9.0}, 2U, 2U);
  const auto correlation =
      statistics::correlationMatrix(covariance.view(), policy, ample);
  if (!require(
          correlation.hasValue() && correlation.value().rank == 2U &&
              correlation.value().classification ==
                  covariance::CovarianceKind::ill_conditioned &&
              std::abs(correlation.value().covariance.at(0U, 1U) - 0.5) <
                  1.0e-12 &&
              std::abs(correlation.value().reciprocal_condition.value_or(0.0) -
                       1.0 / 3.0) < 1.0e-12,
          "installed correlation scaling/conditioning is incorrect")) {
    return false;
  }

  const Matrix singular =
      matrixFromArray(std::array<Scalar, 4U>{1.0, -1.0, -1.0, 1.0}, 2U, 2U);
  const auto singularCorrelation =
      statistics::correlationMatrix(singular.view(), policy, ample);
  if (!require(singularCorrelation.hasValue() &&
                   singularCorrelation.value().rank == 1U &&
                   singularCorrelation.value().covariance.at(0U, 1U) == -1.0,
               "installed correlation rejected a valid singular matrix")) {
    return false;
  }

  const Matrix redundant = matrixFromArray(
      std::array<Scalar, 16U>{1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 0.5, 0.5, 0.5, 0.5,
                              1.0, 1.0, 0.5, 0.5, 1.0, 1.0},
      4U, 4U);
  constexpr std::array<Index, 2U> selected{0U, 1U};
  constexpr std::array<Index, 2U> conditioned{2U, 3U};
  auto strictPolicy = policy;
  strictPolicy.rank = RankPolicy::reject;
  strictPolicy.reciprocal_condition_floor = 0.0;
  const auto strictResult = statistics::partialCorrelation(
      redundant.view(), selected, conditioned, strictPolicy, ample);
  auto supportedPolicy = policy;
  supportedPolicy.reciprocal_condition_floor = 0.0;
  const auto supportedResult = statistics::partialCorrelation(
      redundant.view(), selected, conditioned, supportedPolicy, ample);
  if (!requireError(
          strictResult, ErrorCode::RankDeficient,
          "installed strict partial correlation accepted a rank loss") ||
      !require(supportedResult.hasValue() &&
                   std::abs(supportedResult.value().covariance.at(0U, 1U) -
                            1.0 / 3.0) < 1.0e-12,
               "installed partial correlation mishandled redundant support")) {
    return false;
  }

  const Matrix identical =
      matrixFromArray(std::array<Scalar, 4U>{1.0, 1.0, 1.0, 1.0}, 2U, 2U);
  constexpr std::array<Index, 1U> oneSelected{0U};
  constexpr std::array<Index, 1U> oneConditioned{1U};
  if (!requireError(
          statistics::partialCorrelation(identical.view(), oneSelected,
                                         oneConditioned, supportedPolicy,
                                         ample),
          ErrorCode::InvalidDomain,
          "installed partial correlation accepted zero residual variance")) {
    return false;
  }

  const Matrix zeroVariance =
      matrixFromArray(std::array<Scalar, 4U>{0.0, 0.0, 0.0, 1.0}, 2U, 2U);
  return requireError(
      statistics::correlationMatrix(zeroVariance.view(), policy, ample),
      ErrorCode::InvalidDomain,
      "installed correlation fabricated zero-variance units");
}

bool verifyWeightedPopulationContracts() {
  using namespace vss::math;

  constexpr Limits ample{4096U, 262144U, 0U};
  const Matrix values =
      matrixFromArray(std::array<Scalar, 5U>{1.0, 2.0, 4.0, 8.0, 16.0}, 5U, 1U);
  const Vector masses{std::array<Scalar, 5U>{0.1, 0.15, 0.2, 0.25, 0.3}};
  const SampleView sample{.rows = values.view()};
  const statistics::WeightSpec empirical{.rule = WeightRule::empirical,
                                         .rowWeights = masses.view(),
                                         .componentWeights = std::nullopt,
                                         .frequencyCounts = {}};
  const statistics::WeightSpec fixed{.rule = WeightRule::fixed_iid,
                                     .rowWeights = masses.view(),
                                     .componentWeights = std::nullopt,
                                     .frequencyCounts = {}};
  const auto mean = statistics::weightedMean(sample, empirical, ample);
  const auto covariance =
      statistics::weightedEmpiricalCovariance(sample, empirical, ample);
  const auto unbiasedCovariance =
      statistics::unbiasedFixedWeightedCovariance(sample, fixed, ample);
  if (!require(mean.hasValue() && mean.value().value.at(0U) == 8.0 &&
                   covariance.hasValue() &&
                   std::abs(covariance.value().value.at(0U, 0U) - 32.7) <
                       1.0e-12 &&
                   unbiasedCovariance.hasValue() &&
                   std::abs(unbiasedCovariance.value().value.at(0U, 0U) -
                            1308.0 / 31.0) < 1.0e-12,
               "installed weighted mean/covariance estimators are incorrect")) {
    return false;
  }

  const Matrix componentValues =
      matrixFromArray(std::array<Scalar, 4U>{2.0, 10.0, 8.0, 20.0}, 2U, 2U);
  const Matrix componentMasses =
      matrixFromArray(std::array<Scalar, 4U>{1.0, 2.0, 3.0, 0.0}, 2U, 2U);
  constexpr std::array<Index, 1U> vectorShape{2U};
  const SampleView componentSample{.rows = componentValues.view(),
                                   .observation_shape = vectorShape};
  const statistics::WeightSpec componentwise{.rule = WeightRule::componentwise,
                                             .rowWeights = std::nullopt,
                                             .componentWeights =
                                                 componentMasses.view(),
                                             .frequencyCounts = {}};
  const auto componentMean =
      statistics::weightedMean(componentSample, componentwise, ample);
  if (!require(componentMean.hasValue() &&
                   componentMean.value().value.at(0U) == 6.5 &&
                   componentMean.value().value.at(1U) == 10.0 &&
                   componentMean.value()
                           .diagnostics.coordinate_support.view()
                           .size() == 2U &&
                   componentMean.value()
                           .diagnostics.coordinate_support.view()[1U]
                           .positive == 1U,
               "installed componentwise weighting lost channel support")) {
    return false;
  }

  const Matrix jointValues =
      matrixFromArray(std::array<Scalar, 4U>{0.0, 6.0, 6.0, 0.0}, 2U, 2U);
  const SampleView jointSample{.rows = jointValues.view(),
                               .observation_shape = vectorShape};
  const Vector jointMasses{std::array<Scalar, 2U>{0.25, 0.75}};
  const statistics::WeightSpec jointWeights{.rule = WeightRule::empirical,
                                            .rowWeights = jointMasses.view(),
                                            .componentWeights = std::nullopt,
                                            .frequencyCounts = {}};
  const auto jointCovariance =
      statistics::weightedEmpiricalCovariance(jointSample, jointWeights, ample);
  if (!require(
          jointCovariance.hasValue() &&
              jointCovariance.value().value.rows() == 2U &&
              jointCovariance.value().value.columns() == 2U &&
              jointCovariance.value().value.at(0U, 1U) == -27.0 / 4.0,
          "installed joint weighted covariance lost shared-row correlation")) {
    return false;
  }
  const auto componentCovariance = statistics::weightedEmpiricalCovariance(
      jointSample, componentwise, ample);
  if (!requireError(componentCovariance, ErrorCode::InvalidDomain,
                    "installed covariance accepted componentwise weights")) {
    return false;
  }

  const Matrix twoRows =
      matrixFromArray(std::array<Scalar, 4U>{0.0, 0.0, 2.0, -4.0}, 2U, 2U);
  const SampleView vectorSample{.rows = twoRows.view(),
                                .observation_shape = vectorShape};
  const Vector dominantMasses{std::array<Scalar, 2U>{1.0, 1.0e6}};
  const statistics::WeightSpec dominantWeights{.rule = WeightRule::fixed_iid,
                                               .rowWeights =
                                                   dominantMasses.view(),
                                               .componentWeights = std::nullopt,
                                               .frequencyCounts = {}};
  const auto dominant = statistics::unbiasedFixedWeightedCovariance(
      vectorSample, dominantWeights, ample);
  if (!require(dominant.hasValue() &&
                   dominant.value().value.at(0U, 0U) == 2.0 &&
                   dominant.value().value.at(0U, 1U) == -4.0 &&
                   dominant.value().value.at(1U, 1U) == 8.0,
               "installed fixed-weight covariance mishandled extreme ratios")) {
    return false;
  }

  const Vector negativeMasses{std::array<Scalar, 2U>{1.0, -1.0}};
  const statistics::WeightSpec negativeWeights{.rule = WeightRule::empirical,
                                               .rowWeights =
                                                   negativeMasses.view(),
                                               .componentWeights = std::nullopt,
                                               .frequencyCounts = {}};
  const Vector zeroMasses{std::array<Scalar, 2U>{0.0, 0.0}};
  const statistics::WeightSpec zeroWeights{.rule = WeightRule::empirical,
                                           .rowWeights = zeroMasses.view(),
                                           .componentWeights = std::nullopt,
                                           .frequencyCounts = {}};
  const Matrix scalarPair =
      matrixFromArray(std::array<Scalar, 2U>{1.0, 3.0}, 2U, 1U);
  const SampleView scalarSample{.rows = scalarPair.view()};
  if (!requireError(
          statistics::weightedMean(scalarSample, negativeWeights, ample),
          ErrorCode::InvalidDomain,
          "installed empirical mean accepted negative mass") ||
      !requireError(statistics::weightedMean(scalarSample, zeroWeights, ample),
                    ErrorCode::InsufficientSamples,
                    "installed empirical mean accepted zero support") ||
      !requireError(statistics::unbiasedFixedWeightedCovariance(
                        vectorSample,
                        statistics::WeightSpec{.rule = WeightRule::fixed_iid,
                                               .rowWeights = zeroMasses.view(),
                                               .componentWeights = std::nullopt,
                                               .frequencyCounts = {}},
                        ample),
                    ErrorCode::InsufficientSamples,
                    "installed fixed covariance accepted zero support")) {
    return false;
  }

  const Vector equalMasses{std::array<Scalar, 3U>{1.0, 1.0, 1.0}};
  const Matrix equalValues =
      matrixFromArray(std::array<Scalar, 3U>{1.0, 2.0, 4.0}, 3U, 1U);
  const statistics::WeightSpec equalWeights{.rule = WeightRule::empirical,
                                            .rowWeights = equalMasses.view(),
                                            .componentWeights = std::nullopt,
                                            .frequencyCounts = {}};
  const auto equalMean = statistics::weightedMean(
      SampleView{.rows = equalValues.view()}, equalWeights, ample);
  return require(equalMean.hasValue() &&
                     equalMean.value().diagnostics.global.effective_count ==
                         3.0,
                 "installed equal-mass effective sample count is incorrect");
}

bool verifyInstalledGroupedDiagnosticsAnchors() {
  using namespace vss::math;
  using namespace vss::math::statistics;
  using Grouped = Result<Estimate<Vector>> (*)(
      const SampleView&, std::span<const Index>, const WeightSpec&,
      const MomentRequest&, Limits);
  static_assert(std::is_same_v<decltype(&groupedStatistics), Grouped>);
  constexpr Limits limits{512U, 65536U, 0U};
  const MomentRequest request{.orders = 0x01U,
                              .representation = MomentRepresentation::component,
                              .selected = {},
                              .contraction = std::nullopt};
  Matrix rows(4U, 1U);
  rows.at(0U, 0U) = 1.0;
  rows.at(1U, 0U) = 2.0;
  rows.at(2U, 0U) = 4.0;
  rows.at(3U, 0U) = 8.0;
  const std::array<Index, 4U> groups{8U, 3U, 8U, 3U};
  const Vector weights(std::array{1.0, 1.0, 2.0, 3.0});
  const WeightSpec weighted{
      WeightRule::empirical, weights.view(), std::nullopt, {}};
  const SampleView sample{rows.view(), {}, {}};
  const auto grouped =
      groupedStatistics(sample, groups, weighted, request, limits);
  if (!require(
          grouped && grouped.value().value.size() == 2U &&
              grouped.value().value.at(0U) == 6.5 &&
              grouped.value().value.at(1U) == 3.0 &&
              !grouped.value().diagnostics.global.weight_mass &&
              !grouped.value().diagnostics.global.effective_count &&
              grouped.value().diagnostics.coordinate_support.view().size() ==
                  2U,
          "installed grouped diagnostics failed")) {
    return false;
  }
  const auto support = grouped.value().diagnostics.coordinate_support.view();
  if (!require(support[0U].input == 2U && support[0U].valid == 2U &&
                   support[0U].weight_mass == 4.0 && support[1U].input == 2U &&
                   support[1U].valid == 2U && support[1U].weight_mass == 3.0,
               "installed grouped support failed")) {
    return false;
  }
  const std::array<Index, 2U> wrongGroups{1U, 1U};
  const std::array<std::uint8_t, 4U> valid{1U, 0U, 1U, 0U};
  if (!requireError(
          groupedStatistics(sample, wrongGroups, weighted, request, limits),
          ErrorCode::DimensionMismatch, "installed group count failed") ||
      !requireError(groupedStatistics(SampleView{rows.view(), {}, valid},
                                      groups, weighted, request, limits),
                    ErrorCode::InsufficientSamples,
                    "installed empty group failed")) {
    return false;
  }

  Matrix scalarRows(3U, 1U);
  scalarRows.at(0U, 0U) = 1.0;
  scalarRows.at(1U, 0U) = 4.0;
  scalarRows.at(2U, 0U) = 100.0;
  const SampleView scalarSample{scalarRows.view(), {}, {}};
  const Vector scalarWeights(std::array{1.0, 2.0, 0.0});
  const auto mean = weightedMean(
      scalarSample,
      {WeightRule::empirical, scalarWeights.view(), std::nullopt, {}}, limits);
  const std::array<std::uint64_t, 3U> frequencies{1U, 2U, 0U};
  const auto frequency = frequencyWeightedCovariance(
      scalarSample, frequencies, VarianceMode::empirical, limits);
  if (!require(mean && mean.value().value.at(0U) == 3.0 && frequency,
               "installed weighted diagnostics failed")) {
    return false;
  }
  const auto& empirical = mean.value().diagnostics.global;
  const auto& replicated = frequency.value().diagnostics.global;
  if (!require(empirical.input == 3U && empirical.valid == 3U &&
                   empirical.positive == 2U && empirical.weight_mass == 3.0 &&
                   empirical.squared_weight_mass == 5.0 &&
                   empirical.normalized_weight_powers[0U] == 5.0 / 9.0 &&
                   empirical.normalized_weight_powers[1U] == 1.0 / 3.0 &&
                   empirical.normalized_weight_powers[2U] == 17.0 / 81.0 &&
                   empirical.effective_count &&
                   std::abs(*empirical.effective_count - 9.0 / 5.0) < 1.0e-14 &&
                   !empirical.degrees_of_freedom && replicated.input == 3U &&
                   replicated.positive == 2U &&
                   replicated.frequency_mass == 3U &&
                   replicated.effective_count == 3.0 &&
                   replicated.normalized_weight_powers[0U] == 1.0 / 3.0 &&
                   replicated.normalized_weight_powers[1U] == 1.0 / 9.0 &&
                   replicated.normalized_weight_powers[2U] == 1.0 / 27.0,
               "installed weighted support semantics failed")) {
    return false;
  }

  Matrix pairRows(5U, 3U);
  const std::array<std::uint8_t, 15U> mask{1U, 1U, 0U, 1U, 0U, 1U, 0U, 1U,
                                           1U, 1U, 1U, 1U, 1U, 0U, 0U};
  const MissingPolicy pairwise{.mode = MissingMode::pairwise,
                               .policy = {},
                               .minimum_support = 2U,
                               .initial_mean = std::nullopt,
                               .initial_covariance = std::nullopt};
  const auto covariance = covarianceWithMissing(
      SampleView{pairRows.view(), {}, mask}, pairwise, limits);
  if (!require(
          covariance && !covariance.value().diagnostics.global.weight_mass &&
              covariance.value().diagnostics.tuple_support.view().size() == 6U,
          "installed pairwise support shape failed")) {
    return false;
  }
  constexpr std::array<Index, 6U> counts{4U, 2U, 2U, 3U, 2U, 3U};
  constexpr std::array<std::array<Index, 2U>, 6U> coordinates{
      {{{0U, 0U}}, {{0U, 1U}}, {{0U, 2U}}, {{1U, 1U}}, {{1U, 2U}}, {{2U, 2U}}}};
  const auto tuples = covariance.value().diagnostics.tuple_support.view();
  for (Index i = 0U; i < counts.size(); ++i) {
    const auto actual = tuples[i].coordinates.view();
    if (!require(tuples[i].support.input == 5U &&
                     tuples[i].support.valid == counts[i] &&
                     tuples[i].support.positive == counts[i] &&
                     actual.size() == 2U && actual[0U] == coordinates[i][0U] &&
                     actual[1U] == coordinates[i][1U],
                 "installed pairwise support counts failed")) {
      return false;
    }
  }
  return true;
}

bool verifyInstalledInnovationStatisticsContract() {
  using namespace vss::math;
  const signal::StateEstimate prior{.state = Vector(1U, 3.0),
                                    .covariance = Matrix(1U, 1U, 9.0)};
  const Vector observation(1U, 7.0);
  const Matrix observationMatrix(1U, 1U, 1.0);
  const Matrix observationCovariance(1U, 1U, 3.0);
  SolvePolicy policy{};
  policy.iteration.abs = 1.0e-12;
  policy.iteration.rel = 1.0e-10;
  policy.iteration.max_iterations = 64U;
  policy.iteration.max_evaluations = 10'000U;
  policy.rank_rel = 1.0e-12;
  constexpr Limits limits{
      .elements = 4096U, .bytes = 262144U, .evaluations = 0U};
  const auto statistics = signal::innovationStatistics(
      observation.view(), observationMatrix.view(), prior,
      observationCovariance.view(), policy, limits);
  return require(
      statistics.hasValue() &&
          std::abs(statistics.value().residual.at(0U) - 4.0) < 1.0e-12 &&
          std::abs(statistics.value().covariance.at(0U, 0U) - 12.0) < 1.0e-12 &&
          std::abs(statistics.value().squared_mahalanobis - (4.0 / 3.0)) <
              1.0e-12 &&
          statistics.value().rank == 1U &&
          !statistics.value().log_likelihood.has_value(),
      "installed innovation-statistics API failed");
}

bool verifyInstalledDiagnosticWarningAnchors() {
  using namespace vss::math;
  using namespace vss::math::statistics;
  constexpr Limits limits{512U, 65536U, 0U};
  Matrix rows(2U, 1U);
  rows.at(0U, 0U) = 1.0;
  rows.at(1U, 0U) = 3.0;
  Matrix variances(2U, 1U);
  variances.at(0U, 0U) = 1.0;
  variances.at(1U, 0U) = 3.0;
  const auto precision = precisionWeightedMean(SampleView{rows.view(), {}, {}},
                                               variances.view(), limits);
  if (!require(
          precision && precision.value().value.at(0U) == 1.5 &&
              precision.value().error_covariance &&
              precision.value().error_covariance->at(0U, 0U) == 0.75 &&
              precision.value().diagnostics.weight == WeightRule::precision &&
              precision.value().diagnostics.estimand == Estimand::estimate &&
              !precision.value().diagnostics.global.effective_count &&
              !precision.value().diagnostics.global.degrees_of_freedom,
          "installed precision diagnostics failed")) {
    return false;
  }

  Matrix disjoint(6U, 3U, 0.0);
  disjoint.at(1U, 0U) = 1.0;
  disjoint.at(1U, 1U) = 1.0;
  disjoint.at(3U, 0U) = 1.0;
  disjoint.at(3U, 2U) = 1.0;
  disjoint.at(4U, 2U) = 1.0;
  disjoint.at(5U, 1U) = 1.0;
  const std::array<std::uint8_t, 18U> mask{1U, 1U, 0U, 1U, 1U, 0U, 1U, 0U, 1U,
                                           1U, 0U, 1U, 0U, 1U, 1U, 0U, 1U, 1U};
  const MissingPolicy policy{.mode = MissingMode::pairwise,
                             .policy = {},
                             .minimum_support = 2U,
                             .initial_mean = std::nullopt,
                             .initial_covariance = std::nullopt};
  const auto pairwise = covarianceWithMissing(
      SampleView{disjoint.view(), {}, mask}, policy, limits);
  if (!require(pairwise &&
                   pairwise.value().diagnostics.warnings.view().size() == 1U &&
                   pairwise.value().diagnostics.warnings.view()[0U] ==
                       ErrorCode::NotPositiveSemidefinite,
               "installed pairwise covariance warning failed")) {
    return false;
  }
  auto diagnostics = pairwise.value().diagnostics;
  const auto validated =
      validateEstimatorDiagnostics(diagnostics, DiagnosticErrorEvidence{});
  if (!require(validated && validated.value().warnings.view().size() == 1U &&
                   validated.value().warnings.view()[0U] ==
                       ErrorCode::NotPositiveSemidefinite,
               "installed covariance warning preservation failed")) {
    return false;
  }
  const std::array<ErrorCode, 1U> fatal{ErrorCode::Singular};
  const auto fatalWarnings = Array<ErrorCode>::copy(fatal, limits);
  if (!require(fatalWarnings.hasValue(),
               "installed warning allocation failed")) {
    return false;
  }
  diagnostics.warnings = fatalWarnings.value();
  return requireError(
      validateEstimatorDiagnostics(diagnostics, DiagnosticErrorEvidence{}),
      ErrorCode::InvalidDomain, "installed fatal warning rejection failed");
}

bool verifyInstalledMomentStateContracts() {
  using namespace vss::math;
  constexpr Limits limits{4096U, 262144U, 0U};
  const statistics::MomentRequest request{
      .orders = 0x0eU,
      .representation = statistics::MomentRepresentation::component,
      .selected = {},
      .contraction = std::nullopt};
  auto left = statistics::makeOnlineMoments({}, request, limits);
  auto right = statistics::makeOnlineMoments({}, request, limits);
  const Vector one{std::array<Scalar, 1U>{1.0}};
  const Vector two{std::array<Scalar, 1U>{2.0}};
  if (!require(left.hasValue() && right.hasValue(),
               "installed online moment factories failed")) {
    return false;
  }
  if (!require(statistics::add(left.value(), one.view(), 1.0).ok() &&
                   statistics::add(right.value(), two.view(), 1.0).ok() &&
                   statistics::merge(left.value(), right.value()).ok(),
               "installed online add/merge failed")) {
    return false;
  }
  const auto online =
      statistics::finalize(left.value(), WeightRule::empirical, limits);
  if (!require(online.hasValue() &&
                   std::abs(online.value().terms.view()[0].values.at(0U) -
                            0.25) < 1.0e-12,
               "installed online finalize failed")) {
    return false;
  }
  auto rolling = statistics::makeRollingMoments({}, 2U, request, limits);
  if (!require(rolling.hasValue(), "installed rolling factory failed")) {
    return false;
  }
  const Vector four{std::array<Scalar, 1U>{4.0}};
  if (!require(statistics::add(rolling.value(), one.view(), 1.0).ok() &&
                   statistics::add(rolling.value(), two.view(), 1.0).ok() &&
                   statistics::add(rolling.value(), four.view(), 1.0).ok(),
               "installed rolling add failed")) {
    return false;
  }
  auto window =
      statistics::finalize(rolling.value(), WeightRule::empirical, limits);
  if (!require(window.hasValue() &&
                   window.value().population_mean->at(0U) == 3.0 &&
                   statistics::evict(rolling.value()).ok() &&
                   statistics::reset(rolling.value()).ok() &&
                   statistics::reset(left.value()).ok(),
               "installed rolling finalize/evict/reset failed")) {
    return false;
  }
  return requireError(
      statistics::finalize(left.value(), WeightRule::empirical, limits),
      ErrorCode::InsufficientSamples,
      "installed reset retained old online samples");
}

bool verifyInstalledMomentBoundsAnchors() {
  using namespace vss::math;
  using namespace vss::math::probability;
  using Bound = Result<Scalar> (*)(Scalar, Scalar);
  static_assert(std::is_same_v<decltype(&chebyshevBound), Bound>);
  static_assert(std::is_same_v<decltype(&cantelliBound), Bound>);
  const Scalar epsilon = std::numeric_limits<Scalar>::epsilon();
  const Scalar smallest = std::numeric_limits<Scalar>::denorm_min();
  const Scalar largest = std::numeric_limits<Scalar>::max();
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  const Scalar nan = std::numeric_limits<Scalar>::quiet_NaN();
  const auto cheb = chebyshevBound(1.0, 2.0);
  const auto cant = cantelliBound(1.0, 1.0);
  const auto below = cantelliBound(4.0, 1.0);
  const auto above = cantelliBound(1.0, 2.0);
  const auto zero = chebyshevBound(0.0, 3.0);
  const auto capped = chebyshevBound(9.0, 1.0);
  const auto midpoint = chebyshevBound(4.0, 2.0);
  const auto tinyCheb = chebyshevBound(smallest, largest);
  const auto tinyCant = cantelliBound(smallest, largest);
  return require(cheb && cheb.value() >= 0.25 &&
                     cheb.value() <= 0.25 * (1.0 + 16.0 * epsilon) && cant &&
                     cant.value() >= 0.5 &&
                     cant.value() <= 0.5 * (1.0 + 16.0 * epsilon) && below &&
                     below.value() >= 0.8 &&
                     below.value() <= 0.8 * (1.0 + 16.0 * epsilon) && above &&
                     above.value() >= 0.2 &&
                     above.value() <= 0.2 * (1.0 + 16.0 * epsilon),
                 "installed conservative moment bounds failed") &&
         require(
             zero && zero.value() == 0.0 && capped && capped.value() == 1.0 &&
                 midpoint && midpoint.value() == 1.0 && tinyCheb &&
                 tinyCheb.value() > 0.0 && tinyCant && tinyCant.value() > 0.0,
             "installed moment bound extremes failed") &&
         requireError(chebyshevBound(-1.0, 1.0), ErrorCode::InvalidDomain,
                      "installed negative variance failed") &&
         requireError(cantelliBound(1.0, 0.0), ErrorCode::InvalidDomain,
                      "installed zero radius failed") &&
         requireError(chebyshevBound(nan, 1.0), ErrorCode::NonFiniteInput,
                      "installed NaN variance failed") &&
         requireError(cantelliBound(1.0, infinity), ErrorCode::NonFiniteInput,
                      "installed infinite radius failed");
}

bool verifyInstalledProbabilityAndSamplingContracts() {
  using namespace vss::math;
  using namespace vss::math::probability;
  const ProbabilityPolicy policy{
      {1.0e-12, 1.0e-12, 4096U, 100000U, std::nullopt}, 100000U, 1.0e-10};
  const auto standardNormal = normal(0.0, 1.0);
  const auto uniformLaw = uniform(0.0, 2.0);
  if (!require(standardNormal.hasValue() && uniformLaw.hasValue(),
               "installed probability constructors failed")) {
    return false;
  }
  const std::array<WeightedLaw, 2U> mixtureTerms{
      {{standardNormal.value(), 1.0}, {standardNormal.value(), 1.0}}};
  const auto mixed = mixture(mixtureTerms, policy);
  if (!require(mixed.hasValue(), "installed mixture construction failed")) {
    return false;
  }
  const auto logDensity = mixtureLogPdf(mixed.value(), 0.0, policy);
  const auto truncated = truncatedDistribution(
      uniformLaw.value(), IntervalSupport{0.0, 1.0, true, true}, policy);
  const auto event = censoredLogProbability(
      standardNormal.value(),
      IntervalSupport{-std::numeric_limits<Scalar>::infinity(), 0.0, false,
                      true},
      policy);
  const auto bin = quantizedLikelihood(
      standardNormal.value(), IntervalSupport{-0.5, 0.5, true, true}, policy);
  if (!verifyInstalledMomentBoundsAnchors()) {
    return false;
  }
  if (!require(truncated.hasValue(),
               "installed truncation constructor failed")) {
    return false;
  }
  const auto median = quantile(truncated.value(), 0.5, policy);
  if (!require(mixed.hasValue() && logDensity.hasValue() &&
                   std::abs(logDensity.value() +
                            0.5 * std::log(2.0 * std::numbers::pi)) < 2.0e-12 &&
                   median.hasValue() &&
                   std::abs(median.value() - 0.5) < 2.0e-10 &&
                   event.hasValue() &&
                   std::abs(event.value() - std::log(0.5)) < 1.0e-14 &&
                   bin.hasValue(),
               "installed composite probability APIs failed")) {
    return false;
  }

  const auto sobol = sobolDesign(2U, 2U, 42U, true, Limits{32U, 32768U, 0U});
  Rng generator(42U);
  const auto latin = latinHypercube(2U, 4U, generator, Limits{32U, 8192U, 0U});
  if (!require(sobol.hasValue() && latin.hasValue(),
               "installed sampling-design constructors failed")) {
    return false;
  }
  if (!require(sobol.value().provenance.has_value() &&
                   latin.value().provenance.has_value() &&
                   sobol.value().points.rows() == 4U &&
                   sobol.value().points.columns() == 2U &&
                   sobol.value().provenance->digital_shift &&
                   sobol.value().provenance->seed == 42U &&
                   latin.value().points.rows() == 4U &&
                   latin.value().points.columns() == 2U &&
                   latin.value().provenance->kind ==
                       SamplingDesignKind::latin_hypercube,
               "installed sampling-design APIs failed")) {
    return false;
  }
  return true;
}

bool verifyInstalledPositionalMeanAndRatioFloor() {
  using namespace vss::math;
  using namespace vss::math::probability;
  using namespace vss::math::statistics;
  constexpr Limits limits{256U, 32768U, 512U};
  const ProbabilityPolicy probabilityPolicy{
      {1.0e-12, 1.0e-12, 32U, 256U, std::nullopt}, 256U, 1.0e-10};
  const std::array<int, 4U> labels{40, -30, 20, 10};
  const std::array<Scalar, 4U> location{4.0, -3.0, 2.0, 1.0};
  const std::array<Index, 4U> permutation{2U, 0U, 3U, 1U};
  const std::array<Scalar, 4U> direction{1.0, 2.0, -1.0, 3.0};
  Vector center(4U), permutedCenter(4U);
  Matrix covarianceMatrix(4U, 4U), permutedCovariance(4U, 4U);
  for (Index i = 0U; i < 4U; ++i) {
    center.at(i) = location.at(i);
    permutedCenter.at(i) = location.at(permutation.at(i));
    for (Index j = 0U; j < 4U; ++j) {
      covarianceMatrix.at(i, j) =
          direction.at(i) * direction.at(j) + (i == j ? 1.0 : 0.0);
    }
  }
  for (Index i = 0U; i < 4U; ++i) {
    for (Index j = 0U; j < 4U; ++j) {
      permutedCovariance.at(i, j) =
          covarianceMatrix.at(permutation.at(i), permutation.at(j));
    }
  }
  const auto law = multivariateNormal(center.view(), covarianceMatrix.view(),
                                      SolvePolicy{}, limits);
  const auto permutedLaw = multivariateNormal(
      permutedCenter.view(), permutedCovariance.view(), SolvePolicy{}, limits);
  if (!require(law.hasValue() && permutedLaw.hasValue(),
               "installed positional law construction failed")) {
    return false;
  }
  auto meanValue = probability::mean(law.value(), probabilityPolicy, limits);
  const auto permutedMean =
      probability::mean(permutedLaw.value(), probabilityPolicy, limits);
  const auto spread =
      probability::covariance(law.value(), probabilityPolicy, limits);
  const auto permutedSpread =
      probability::covariance(permutedLaw.value(), probabilityPolicy, limits);
  if (!require(meanValue.hasValue() && permutedMean.hasValue() &&
                   spread.hasValue() && permutedSpread.hasValue(),
               "installed positional moments failed")) {
    return false;
  }
  // These small integer fixtures are exactly representable. Allow 1e-12
  // for covariance validation and factorization roundoff.
  const auto close = [](Scalar a, Scalar b) {
    return std::abs(a - b) < 1.0e-12;
  };
  const std::array<int, 4U> expectedPermutedLabels{20, 40, 10, -30};
  using Propagate = Result<PropagationResult> (*)(
      const RatioModel&, const JointUncertaintyInput&, const PropagationPolicy&,
      Limits);
  static_assert(std::is_same_v<decltype(&propagateWeightedRatio), Propagate>);
  const std::array<Scalar, 4U> expectedPermuted{2.0, 4.0, 1.0, -3.0};
  for (Index i = 0U; i < 4U; ++i) {
    if (!require(
            labels.at(permutation.at(i)) == expectedPermutedLabels.at(i) &&
                close(meanValue.value().at(i), location.at(i)) &&
                close(permutedMean.value().at(i), expectedPermuted.at(i)) &&
                close(permutedMean.value().at(i),
                      location.at(permutation.at(i))),
            "installed positional mean order failed")) {
      return false;
    }
    for (Index j = 0U; j < 4U; ++j) {
      if (!require(close(spread.value().at(i, j), covarianceMatrix.at(i, j)) &&
                       close(permutedSpread.value().at(i, j),
                             spread.value().at(permutation.at(i),
                                               permutation.at(j))),
                   "installed positional covariance order failed")) {
        return false;
      }
    }
  }
  meanValue.value().at(0U) = 123.0;
  const auto freshMean =
      probability::mean(law.value(), probabilityPolicy, limits);
  if (!require(freshMean.hasValue() && close(freshMean.value().at(0U), 4.0),
               "installed mean aliases law")) {
    return false;
  }

  const RatioModel model{.rows = 1U,
                         .observation_shape = {},
                         .parameter_count = 0U,
                         .observations =
                             [](ConstVectorView joint) {
                               Vector value(1U);
                               value.at(0U) = joint.at(0U);
                               return Result<Vector>::success(std::move(value));
                             },
                         .weights =
                             [](ConstVectorView joint) {
                               Vector value(1U);
                               value.at(0U) = joint.at(1U);
                               return Result<Vector>::success(std::move(value));
                             }};
  Vector ratioCenter(2U, 1.0);
  Matrix ratioCovariance(2U, 2U, 0.0);
  const JointUncertaintyInput input{ratioCenter.view(), ratioCovariance.view()};
  const PropagationPolicy policy{.method = Approximation::first_order,
                                 .denominator_floor = 1.0,
                                 .solve = {}};
  const auto rejected = propagateWeightedRatio(model, input, policy, limits);
  return require(!rejected.hasValue() &&
                     rejected.status().code() == ErrorCode::InvalidDomain,
                 "installed ratio denominator floor equality must fail");
}

bool verifyInstalledEmpiricalJointContract() {
  using namespace vss::math;
  using namespace vss::math::probability;
  using EmpiricalJointFactory = Result<JointDistribution> (*)(
      const SampleView&, const statistics::WeightSpec&, Limits);
  static_assert(std::is_same_v<decltype(static_cast<EmpiricalJointFactory>(
                                   &empiricalJoint)),
                               EmpiricalJointFactory>);

  Matrix rows(2U, 2U, 0.0);
  rows.at(1U, 0U) = 2.0;
  rows.at(1U, 1U) = 4.0;
  const std::array<Index, 1U> shape{2U};
  const SampleView observations{rows.view(), shape, {}};
  Vector masses{std::array<Scalar, 2U>{1.0, 3.0}};
  const ConstVectorView massView = masses.view();
  const statistics::WeightSpec weights{.rule = WeightRule::empirical,
                                       .rowWeights = massView,
                                       .componentWeights = std::nullopt,
                                       .frequencyCounts = {}};
  constexpr Limits limits{16U, 1024U, 0U};
  const auto law = empiricalJoint(observations, weights, limits);
  if (!require(law.hasValue() && law.value().dimension() == 2U &&
                   law.value().family() == JointFamily::empirical_joint &&
                   law.value().location().size() == 0U &&
                   law.value().scale().rows() == 0U,
               "installed empirical joint construction/accessors failed")) {
    return false;
  }
  const ProbabilityPolicy policy{
      {1.0e-12, 1.0e-12, 32U, 256U, std::nullopt}, 256U, 1.0e-10};
  const std::array<Scalar, 2U> second{2.0, 4.0};
  const auto secondView = ConstVectorView::create(second, 2U);
  using JointSampler = Result<Vector> (*)(const JointDistribution&, Rng&,
                                          ProbabilityPolicy, Limits);
  using ScalarSampler =
      Result<Scalar> (*)(const Distribution&, Rng&, ProbabilityPolicy);
  const auto jointSampler = static_cast<JointSampler>(&sample);
  const auto scalarSampler = static_cast<ScalarSampler>(&sample);
  Rng jointRng(42U), scalarRng(42U);
  const auto scalarLaw = normal(0.0, 1.0);
  auto samplingPolicy = policy;
  samplingPolicy.iteration.max_iterations = 1000U;
  samplingPolicy.iteration.max_evaluations = 10000U;
  const auto draw =
      jointSampler(law.value(), jointRng, samplingPolicy, {2U, 4096U, 10000U});
  const auto scalarDraw =
      scalarLaw ? scalarSampler(scalarLaw.value(), scalarRng, samplingPolicy)
                : Result<Scalar>::failure(ErrorCode::InvalidDomain, "normal");
  if (!require(draw.hasValue() && scalarDraw.hasValue() &&
                   draw.value().size() == 2U,
               "installed joint and scalar sampling failed")) {
    return false;
  }
  const auto atomMass = logLikelihood(law.value(), secondView.value(), policy);
  const auto estimate = probability::mean(law.value(), policy, {2U, 64U, 0U});
  const auto spread =
      probability::covariance(law.value(), policy, {4U, 128U, 0U});
  return require(atomMass.hasValue() && estimate.hasValue() &&
                     spread.hasValue() &&
                     std::abs(atomMass.value() - std::log(0.75)) < 1.0e-14 &&
                     std::abs(estimate.value().at(0U) - 1.5) < 1.0e-14 &&
                     std::abs(estimate.value().at(1U) - 3.0) < 1.0e-14 &&
                     std::abs(spread.value().at(0U, 0U) - 0.75) < 1.0e-14 &&
                     std::abs(spread.value().at(0U, 1U) - 1.5) < 1.0e-14 &&
                     std::abs(spread.value().at(1U, 1U) - 3.0) < 1.0e-14,
                 "installed empirical joint queries failed");
}

bool verifyInstalledDiagnosticCounts() {
  using namespace vss::math;
  using namespace statistics;

  const Matrix rows =
      matrixFromArray(std::array<Scalar, 3U>{1.0, 2.0, 4.0}, 3U, 1U);
  const CenterSpec center{.rule = CenterRule::estimated,
                          .center = std::nullopt};
  const PopulationPolicy policy{.normalization = VarianceMode::iid_sample,
                                .missingness = MissingMode::complete_row,
                                .estimand = Estimand::observed};
  const auto covariance = covarianceMatrix(
      SampleView{.rows = rows.view(), .observation_shape = {}, .valid = {}},
      center, policy, Limits{128U, 16384U, 0U});
  if (!require(
          covariance && covariance.value().diagnostics.global.valid == 3U &&
              covariance.value().diagnostics.center == CenterRule::estimated &&
              covariance.value().diagnostics.global.degrees_of_freedom == 2.0,
          "installed covariance degrees of freedom failed")) {
    return false;
  }
  auto diagnostics = covariance.value().diagnostics;
  if (!require(validateEstimatorDiagnostics(diagnostics).hasValue(),
               "installed covariance diagnostics failed validation")) {
    return false;
  }
  diagnostics.global.degrees_of_freedom = 3.0;
  if (!requireError(
          validateEstimatorDiagnostics(diagnostics), ErrorCode::InvalidDomain,
          "installed diagnostic validator accepted inconsistent df")) {
    return false;
  }

  auto empiricalPolicy = policy;
  empiricalPolicy.normalization = VarianceMode::empirical;
  const SampleView sample{
      .rows = rows.view(), .observation_shape = {}, .valid = {}};
  constexpr Limits limits{128U, 16384U, 0U};
  const auto empirical =
      covarianceMatrix(sample, center, empiricalPolicy, limits);
  constexpr std::array<std::uint64_t, 3U> counts{1U, 2U, 0U};
  const auto frequency = frequencyWeightedCovariance(
      sample, counts, VarianceMode::iid_sample, limits);
  const auto frequencyEmpirical = frequencyWeightedCovariance(
      sample, counts, VarianceMode::empirical, limits);
  if (!require(empirical &&
                   !empirical.value().diagnostics.global.degrees_of_freedom &&
                   frequency &&
                   frequency.value().diagnostics.global.frequency_mass == 3U &&
                   frequency.value().diagnostics.global.degrees_of_freedom ==
                       2.0 &&
                   frequencyEmpirical &&
                   !frequencyEmpirical.value()
                        .diagnostics.global.degrees_of_freedom &&
                   validateEstimatorDiagnostics(frequency.value().diagnostics)
                       .hasValue() &&
                   validateEstimatorDiagnostics(
                       frequencyEmpirical.value().diagnostics)
                       .hasValue(),
               "installed covariance normalization diagnostics failed")) {
    return false;
  }
  auto frequencyDiagnostics = frequency.value().diagnostics;
  frequencyDiagnostics.global.degrees_of_freedom = 3.0;
  return requireError(validateEstimatorDiagnostics(frequencyDiagnostics),
                      ErrorCode::InvalidDomain,
                      "installed frequency validator accepted inconsistent df");
}

bool verifyInstalledDiagnosticRangeAnchors() {
  using namespace vss::math;
  using namespace vss::math::statistics;
  using Validator = Result<EstimatorDiagnostics> (*)(
      const EstimatorDiagnostics&, const DiagnosticErrorEvidence&);
  [[maybe_unused]] constexpr Validator validate = &validateEstimatorDiagnostics;
  constexpr Limits limits{128U, 16384U, 0U};
  Matrix rows(2U, 1U);
  rows.at(0U, 0U) = 1.0;
  rows.at(1U, 0U) = 3.0;
  const Scalar largest = std::numeric_limits<Scalar>::max();
  const Vector weights(std::array{largest, largest});
  const WeightSpec spec{
      WeightRule::empirical, weights.view(), std::nullopt, {}};
  const auto mean = weightedMean(SampleView{rows.view(), {}, {}}, spec, limits);
  if (!require(mean && mean.value().value.at(0U) == 2.0,
               "installed extreme weight mean failed")) {
    return false;
  }
  const auto& support = mean.value().diagnostics.global;
  if (!require(!support.weight_mass && !support.squared_weight_mass &&
                   support.normalized_weight_powers[0U] == 0.5 &&
                   support.normalized_weight_powers[1U] == 0.25 &&
                   support.normalized_weight_powers[2U] == 0.125 &&
                   support.effective_count == 2.0 &&
                   mean.value().diagnostics.premises.find("unrepresentable") !=
                       std::string::npos,
               "installed extreme weight support failed")) {
    return false;
  }

  auto diagnostics = mean.value().diagnostics;
  diagnostics.numerical_error = 1.0e-12;
  diagnostics.sampling_error = 0.1;
  DiagnosticErrorEvidence evidence{.norm = DiagnosticNorm::absolute_scalar,
                                   .result_units = "m",
                                   .calibration = SamplingCalibration::analytic,
                                   .model = "independent normal",
                                   .calibration_method = "sigma/sqrt(n)"};
  const auto checked = validate(diagnostics, evidence);
  if (!require(checked && checked.value().numerical_error == 1.0e-12 &&
                   checked.value().sampling_error == 0.1,
               "installed diagnostic error evidence failed")) {
    return false;
  }
  evidence.result_units.clear();
  if (!requireError(validate(diagnostics, evidence), ErrorCode::InvalidDomain,
                    "installed diagnostic units failed")) {
    return false;
  }
  evidence.result_units = "m";
  evidence.calibration = SamplingCalibration::unavailable;
  if (!requireError(validate(diagnostics, evidence), ErrorCode::InvalidDomain,
                    "installed diagnostic calibration failed")) {
    return false;
  }
  evidence.calibration = SamplingCalibration::analytic;
  evidence.model.clear();
  return requireError(validate(diagnostics, evidence), ErrorCode::InvalidDomain,
                      "installed diagnostic model failed");
}

bool verifyInstalledU06StatisticsContracts() {
  using namespace vss::math;

  constexpr Limits ample{4096U, 262144U, 1000000U};
  const Vector values{std::array<Scalar, 4U>{1.0, 2.0, 3.0, 4.0}};
  const Matrix rows =
      matrixFromArray(std::array<Scalar, 4U>{1.0, 2.0, 3.0, 4.0}, 4U, 1U);
  const SampleView sample{
      .rows = rows.view(), .observation_shape = {}, .valid = {}};

  statistics::RobustPolicy robust{.huber_cutoff = 1.345,
                                  .scale_factor = 1.0,
                                  .fixed_scale = std::nullopt,
                                  .metric = std::nullopt,
                                  .iteration = {.abs = 1.0e-10,
                                                .rel = 1.0e-10,
                                                .max_iterations = 128U,
                                                .max_evaluations = 0U,
                                                .bracket = std::nullopt},
                                  .center = std::nullopt};
  const auto scale = statistics::robustScale(sample, robust, ample);
  const auto location = statistics::robustLocation(sample, robust, ample);
  if (!require(scale.hasValue() && location.hasValue(),
               "installed robust estimators failed")) {
    return false;
  }

  statistics::MissingPolicy missing{.mode = statistics::MissingMode::reject,
                                    .policy = {},
                                    .minimum_support = 2U,
                                    .initial_mean = std::nullopt,
                                    .initial_covariance = std::nullopt};
  const auto selected =
      statistics::sampleWithMissingPolicy(sample, missing, ample);
  const auto covariance =
      statistics::covarianceWithMissing(sample, missing, ample);
  if (!require(selected.hasValue() && selected.value().data.rows() == 4U &&
                   covariance.hasValue(),
               "installed missing-data APIs failed")) {
    return false;
  }

  const Vector edges{std::array<Scalar, 3U>{0.0, 2.0, 5.0}};
  const Vector weights{std::array<Scalar, 4U>{1.0, 1.0, 2.0, 2.0}};
  const auto counts =
      statistics::histogram(values.view(), edges.view(),
                            statistics::HistogramNormalization::counts, ample);
  const auto weighted = statistics::weightedHistogram(
      values.view(), weights.view(), edges.view(),
      statistics::HistogramNormalization::mass, ample);
  const std::array<Vector, 1U> axes{edges};
  const statistics::WeightSpec unweighted{.rule = WeightRule::unweighted,
                                          .rowWeights = std::nullopt,
                                          .componentWeights = std::nullopt,
                                          .frequencyCounts = {}};
  const auto multidimensional = statistics::histogramND(
      sample, axes, unweighted, statistics::HistogramNormalization::counts,
      ample);
  const Vector bandwidth{std::array<Scalar, 1U>{1.0}};
  const statistics::KernelSpec kernel{.kernel =
                                          statistics::KernelKind::gaussian,
                                      .bandwidth = bandwidth.view(),
                                      .reflection_bounds = std::nullopt};
  const auto density = statistics::kernelDensityEstimate(sample, unweighted,
                                                         sample, kernel, ample);
  if (!require(counts.hasValue() && weighted.hasValue() &&
                   multidimensional.hasValue() && density.hasValue(),
               "installed empirical distribution APIs failed")) {
    return false;
  }

  const Vector x{std::array<Scalar, 4U>{1.0, 2.0, 3.0, 4.0}};
  const Vector y{std::array<Scalar, 4U>{2.0, 4.0, 6.0, 8.0}};
  const auto spearman =
      statistics::spearmanCorrelation(x.view(), y.view(), ample);
  const auto kendall = statistics::kendallTau(x.view(), y.view(), ample);
  const Matrix yRows =
      matrixFromArray(std::array<Scalar, 4U>{2.0, 4.0, 6.0, 8.0}, 4U, 1U);
  const SampleView ySample{
      .rows = yRows.view(), .observation_shape = {}, .valid = {}};
  const auto distance = statistics::distanceCorrelation(sample, ySample, ample);
  if (!require(spearman.hasValue() && kendall.hasValue() && distance.hasValue(),
               "installed dependence APIs failed")) {
    return false;
  }

  auto sketch = statistics::makeStreamingQuantile(0.1, 64U, ample);
  if (!require(sketch.hasValue(),
               "installed quantile sketch creation failed")) {
    return false;
  }
  for (Extent index = 0U; index < values.size(); ++index) {
    if (!require(statistics::add(sketch.value(), values.at(index)).ok(),
                 "installed quantile sketch update failed")) {
      return false;
    }
  }
  const auto estimate = statistics::streamingQuantile(sketch.value(), 0.5);
  const auto rolling = statistics::rollingQuantile(values.view(), 0.5,
                                                   QuantileRule::linear, ample);
  return require(estimate.hasValue() && rolling.hasValue() &&
                     std::abs(rolling.value() - 2.5) < 1.0e-12,
                 "installed streaming or rolling quantile APIs failed");
}

bool verifyInstalledDiagnosticContracts() {
  using namespace vss::math;
  using namespace vss::math::statistics;
  using namespace vss::math::probability;
  using GoodnessFunction =
      Result<TestResult> (*)(const SampleView&, const Distribution&,
                             const GoodnessSpec&, Rng&, Limits);
  static_assert(
      std::is_same_v<decltype(&aic), Result<Scalar> (*)(Scalar, Index)>);
  static_assert(
      std::is_same_v<decltype(&bic), Result<Scalar> (*)(Scalar, Index, Index)>);
  [[maybe_unused]] constexpr GoodnessFunction ksFunction = &ks;
  [[maybe_unused]] constexpr GoodnessFunction adFunction = &andersonDarling;

  const auto aicValue = aic(-10.0, 2U);
  const auto bicValue = bic(-10.0, 2U, 4U);
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  const Scalar largest = std::numeric_limits<Scalar>::max();
  if (!require(aicValue && aicValue.value() == 24.0 && bicValue &&
                   std::abs(bicValue.value() - (20.0 + 2.0 * std::log(4.0))) <
                       1.0e-12,
               "installed information criteria failed") ||
      !requireError(aic(infinity, 0U), ErrorCode::NonFiniteInput,
                    "installed AIC input validation failed") ||
      !requireError(aic(largest, 0U), ErrorCode::NonFiniteResult,
                    "installed AIC range validation failed") ||
      !requireError(bic(-1.0, 1U, 0U), ErrorCode::InvalidDomain,
                    "installed BIC count validation failed") ||
      !requireError(bic(infinity, 0U, 1U), ErrorCode::NonFiniteInput,
                    "installed BIC input validation failed") ||
      !requireError(bic(largest, 0U, 1U), ErrorCode::NonFiniteResult,
                    "installed BIC range validation failed")) {
    return false;
  }

  const auto uniformLaw = uniform(0.0, 1.0);
  const auto discreteLaw = bernoulli(0.5);
  if (!require(uniformLaw && discreteLaw, "installed goodness laws failed")) {
    return false;
  }
  Matrix rows(2U, 1U);
  rows.at(0U, 0U) = 0.25;
  rows.at(1U, 0U) = 0.75;
  const SampleView sample{rows.view(), {}, {}};
  const GoodnessSpec statisticOnly{.statistic_only = true};
  constexpr Limits limits{32U, 4096U, 100U};
  Rng rng(22U);
  const auto ksValue =
      ksFunction(sample, uniformLaw.value(), statisticOnly, rng, limits);
  const auto adValue =
      adFunction(sample, uniformLaw.value(), statisticOnly, rng, limits);
  const Scalar expectedAd =
      -2.0 - 0.5 * std::log(1.0 / 16.0) - 1.5 * std::log(9.0 / 16.0);
  if (!require(ksValue && ksValue.value().statistic == 0.25 &&
                   !ksValue.value().p_value &&
                   !ksValue.value().sampling_error && adValue &&
                   std::abs(adValue.value().statistic - expectedAd) < 1.0e-12 &&
                   !adValue.value().p_value && !adValue.value().sampling_error,
               "installed continuous goodness statistics failed")) {
    return false;
  }
  rows.at(0U, 0U) = 0.5;
  rows.at(1U, 0U) = 0.5;
  const auto tied =
      ksFunction(sample, uniformLaw.value(), statisticOnly, rng, limits);
  rows.at(0U, 0U) = 1.5;
  const auto outside =
      ksFunction(sample, uniformLaw.value(), statisticOnly, rng, limits);
  rows.at(0U, 0U) = 0.0;
  const auto boundary =
      adFunction(sample, uniformLaw.value(), statisticOnly, rng, limits);
  rows.at(1U, 0U) = 1.0;
  const auto discrete =
      adFunction(sample, discreteLaw.value(), statisticOnly, rng, limits);
  return require(tied && tied.value().statistic == 0.5 && outside &&
                     std::isinf(outside.value().statistic) && boundary &&
                     std::isinf(boundary.value().statistic) && discrete &&
                     discrete.value().statistic == 0.0,
                 "installed goodness boundary or discrete statistic failed");
}

bool verifyInstalledGeometryAndAffineContracts() {
  using namespace vss::math;

  constexpr Limits ample{256U, 16384U, 0U};
  constexpr Tolerance tolerance{1.0e-12, 1.0e-12};
  Matrix identity(3U, 3U, 0.0);
  for (Extent i = 0U; i < 3U; ++i) {
    identity.at(i, i) = 1.0;
  }
  Matrix pointRows(1U, 3U, 0.0);
  pointRows.at(0U, 0U) = 1.0;
  const Vector translation{std::array{1.0, 2.0, 3.0}};
  const auto moved = rigidTransform(pointRows.view(), identity.view(),
                                    translation.view(), tolerance, ample);
  const auto jacobian = rigidResidualJacobian(
      Vector{std::array{1.0, 0.0, 0.0}}.view(), identity.view(), ample);
  Matrix covariance(2U, 2U, 0.0);
  covariance.at(0U, 0U) = 4.0;
  covariance.at(1U, 1U) = 9.0;
  Matrix coordinateMap(1U, 2U, 1.0);
  const auto mappedCovariance =
      localCoordinateCovariance(coordinateMap.view(), covariance.view(), ample);
  if (!require(moved.hasValue() && moved.value().at(0U, 2U) == 3.0 &&
                   jacobian.hasValue() && jacobian.value().columns() == 6U &&
                   mappedCovariance.hasValue() &&
                   mappedCovariance.value().at(0U, 0U) == 13.0,
               "installed rigid-transform or local covariance API failed")) {
    return false;
  }

  const std::array<Extent, 1U> inputShape{2U};
  const auto tensorShape = TensorShape::create(inputShape);
  auto tensor = Tensor::create(tensorShape.value(), 0.0, TensorLimits(16U));
  tensor.value().data()[0U] = 1.0;
  tensor.value().data()[1U] = 2.0;
  Matrix affine(1U, 2U);
  affine.at(0U, 0U) = 1.0;
  affine.at(0U, 1U) = 2.0;
  const Vector offset{std::array{3.0}};
  const std::array<Extent, 1U> outputShape{1U};
  const auto mapped = applyAffine(tensor.value(), affine.view(), offset.view(),
                                  outputShape, ample);
  const WeightSpec unit{.rule = WeightRule::unweighted,
                        .rowWeights = std::nullopt,
                        .componentWeights = std::nullopt,
                        .frequencyCounts = {}};
  const std::array<Scalar, 2U> angles{0.0, 90.0};
  const auto circular = circularStatistics(
      ConstVectorView::create(angles, 2U).value(), unit, 360.0, ample);
  MomentEstimate emptyMoments{};
  const MomentRequest secondOrder{.orders = 0x02U,
                                  .representation =
                                      statistics::MomentRepresentation::dense,
                                  .selected = {},
                                  .contraction = std::nullopt};
  Matrix scalarLinear(1U, 1U, 1.0);
  const auto emptyTransform = transformMoments(
      emptyMoments, scalarLinear.view(), offset.view(), secondOrder, ample);
  return require(mapped.hasValue() && mapped.value().data()[0U] == 8.0 &&
                     circular.hasValue() && circular.value().direction &&
                     std::abs(*circular.value().direction - 45.0) < 1.0e-12 &&
                     !emptyTransform.hasValue() &&
                     emptyTransform.status().code() == ErrorCode::InvalidDomain,
                 "installed affine or circular/moment API failed");
}

bool verifyInstalledFilteringContracts() {
  using namespace vss::math;

  constexpr Limits ample{.elements = 32U, .bytes = 4096U, .evaluations = 0U};
  const Vector input(std::array{1.0, 2.0, 3.0});
  const Vector taps(std::array{0.5, 0.5});
  const Vector history(std::array{0.0});
  const auto fir =
      signal::firFilter(input.view(), taps.view(), history.view(), ample);
  if (!require(fir.hasValue() && fir.value().rows.size() == 3U &&
                   fir.value().rows.at(0U) == 0.5 &&
                   fir.value().rows.at(1U) == 1.5 &&
                   fir.value().rows.at(2U) == 2.5,
               "installed FIR filtering API failed")) {
    return false;
  }

  const std::array sections{signal::SOS{.b0 = 0.5}};
  const std::array state{signal::SOSState{}};
  SolvePolicy policy{};
  policy.iteration.abs = 1.0e-12;
  policy.iteration.rel = 1.0e-12;
  const auto iir =
      signal::iirFilterSOS(input.view(), sections, state, policy, ample);
  if (!require(iir.hasValue() && iir.value().rows.size() == 3U &&
                   iir.value().rows.at(0U) == 0.5 &&
                   iir.value().rows.at(1U) == 1.0 &&
                   iir.value().rows.at(2U) == 1.5,
               "installed SOS IIR filtering API failed")) {
    return false;
  }

  Matrix filter(2U, 3U);
  filter.at(0U, 0U) = 0.5;
  filter.at(0U, 1U) = 0.5;
  filter.at(1U, 1U) = 0.5;
  filter.at(1U, 2U) = 0.5;
  Matrix covariance(3U, 3U);
  for (Index i = 0U; i < 3U; ++i) {
    covariance.at(i, i) = 1.0;
  }
  const auto propagated = signal::filterCovariance(
      filter.view(), covariance.view(),
      Limits{.elements = 256U, .bytes = 32768U, .evaluations = 0U});
  if (!require(propagated.hasValue() &&
                   std::abs(propagated.value().at(0U, 1U) - 0.25) < 1.0e-12,
               "installed covariance filtering API failed")) {
    return false;
  }

  using Transform = Result<signal::Series> (*)(
      const SeriesView&, const signal::LinearSeriesSpec&, Limits);
  static_assert(
      std::is_same_v<decltype(&signal::linearTransformSeries), Transform>);
  const Vector times(std::array{0.0, 1.0, 2.0});
  Matrix rows(3U, 2U);
  for (Index i = 0U; i < 3U; ++i) {
    rows.at(i, 0U) = 1.0 + static_cast<Scalar>(i);
    rows.at(i, 1U) = 6.0 + 2.0 * static_cast<Scalar>(i);
  }
  const Vector targets(std::array{0.25, 0.5, 1.75});
  std::array<Scalar, 2U> firstValues{};
  Index calls = 0U;
  const linear::LinearMap map{
      .rows = 3U,
      .columns = 3U,
      .apply =
          [&](ConstVectorView channel) {
            if (calls < firstValues.size()) {
              firstValues.at(calls) = channel.at(0U);
            }
            ++calls;
            return Result<Vector>::success(Vector{
                std::array{0.75 * channel.at(0U) + 0.25 * channel.at(1U),
                           0.5 * (channel.at(0U) + channel.at(1U)),
                           0.25 * channel.at(1U) + 0.75 * channel.at(2U)}});
          },
      .transpose = {}};
  const signal::LinearSeriesSpec transform{map, targets.view()};
  constexpr Limits transformLimits{128U, 8192U, 2U};
  const SeriesView source{times.view(), rows.view(), {}, std::nullopt};
  const auto transformed =
      signal::linearTransformSeries(source, transform, transformLimits);
  if (!require(transformed && calls == 2U && firstValues[0U] == 1.0 &&
                   firstValues[1U] == 6.0 &&
                   transformed.value().times.size() == 3U &&
                   transformed.value().times.at(0U) == 0.25 &&
                   transformed.value().times.at(1U) == 0.5 &&
                   transformed.value().times.at(2U) == 1.75 &&
                   !transformed.value().uniform_step &&
                   transformed.value().valid.view().size() == 3U &&
                   transformed.value().valid.view()[1U] == 1U &&
                   transformed.value().rows.at(0U, 0U) == 1.25 &&
                   transformed.value().rows.at(1U, 0U) == 1.5 &&
                   transformed.value().rows.at(2U, 0U) == 2.75 &&
                   transformed.value().rows.at(0U, 1U) == 6.5 &&
                   transformed.value().rows.at(1U, 1U) == 7.0 &&
                   transformed.value().rows.at(2U, 1U) == 9.5,
               "installed linear series target grid failed")) {
    return false;
  }

  calls = 0U;
  const std::array<std::uint8_t, 3U> valid{1U, 0U, 1U};
  const SeriesView missing{times.view(), rows.view(), valid, std::nullopt};
  if (!requireError(
          signal::linearTransformSeries(missing, transform, transformLimits),
          ErrorCode::InvalidDomain, "installed series mask failed") ||
      !requireError(signal::linearTransformSeries(source, transform,
                                                  Limits{128U, 8192U, 0U}),
                    ErrorCode::ResourceLimit,
                    "installed series limit failed") ||
      !require(calls == 0U, "installed series preflight invoked callback")) {
    return false;
  }
  auto failureMap = map;
  failureMap.apply = [&](ConstVectorView) {
    ++calls;
    return calls == 2U
               ? Result<Vector>::failure(ErrorCode::InvalidDomain, "sentinel")
               : Result<Vector>::success(Vector{std::array{1.0, 2.0, 3.0}});
  };
  const auto failed = signal::linearTransformSeries(
      source, signal::LinearSeriesSpec{failureMap, targets.view()},
      transformLimits);
  if (!requireError(failed, ErrorCode::InvalidDomain,
                    "installed series callback error failed") ||
      !require(calls == 2U && failed.status().message() == "sentinel",
               "installed series callback error propagation failed")) {
    return false;
  }
  failureMap.apply = [](ConstVectorView) -> Result<Vector> {
    throw std::runtime_error("callback failure");
  };
  if (!requireError(
          signal::linearTransformSeries(
              source, signal::LinearSeriesSpec{failureMap, targets.view()},
              transformLimits),
          ErrorCode::CallbackFailure, "installed series exception failed")) {
    return false;
  }
  failureMap.apply = [](ConstVectorView) {
    return Result<Vector>::success(Vector{std::array{1.0}});
  };
  if (!requireError(
          signal::linearTransformSeries(
              source, signal::LinearSeriesSpec{failureMap, targets.view()},
              transformLimits),
          ErrorCode::DimensionMismatch, "installed series shape failed")) {
    return false;
  }
  failureMap.apply = [](ConstVectorView) {
    return Result<Vector>::success(
        Vector{std::array{1.0, std::numeric_limits<Scalar>::infinity(), 3.0}});
  };
  return requireError(signal::linearTransformSeries(
                          source,
                          signal::LinearSeriesSpec{failureMap, targets.view()},
                          transformLimits),
                      ErrorCode::NonFiniteInput,
                      "installed series callback finite check failed");
}

} // namespace

int main() {
  using namespace vss::math;

  {
    using namespace statistics;
    using Validator = Result<EstimatorDiagnostics> (*)(
        const EstimatorDiagnostics&, const DiagnosticErrorEvidence&);
    const Validator validate = &validateEstimatorDiagnostics;
    EstimatorDiagnostics diagnostics{};
    DiagnosticErrorEvidence evidence{};
    if (!require(!validate(diagnostics, evidence).hasValue(),
                 "installed diagnostic validator accepted empty diagnostics")) {
      return 1;
    }
  }

  {
    const Vector times{std::array<Scalar, 2U>{0.0, 2.0}};
    Matrix observations(2U, 1U);
    observations.at(0U, 0U) = 1.0;
    observations.at(1U, 0U) = 3.0;
    const SeriesView series{times.view(), observations.view(), {}, 2.0};
    constexpr std::array<Index, 1U> factors{1U};
    const auto allan = signal::allanDeviation(
        series, factors, signal::AllanKind::overlapping,
        Limits{.elements = 64U, .bytes = 1024U, .evaluations = 0U});
    if (!require(allan.hasValue() && allan.value().interval.at(0U) == 2.0 &&
                     std::abs(allan.value().deviation.at(0U) -
                              std::numbers::sqrt2) < 1.0e-12 &&
                     allan.value().eligible_pairs.view().front() == 1U &&
                     !allan.value().intervals,
                 "installed Allan deviation API failed")) {
      return 1;
    }
  }

  {
    const Vector observations{
        std::array<Scalar, 6U>{0.0, 1.0, 1.5, 1.75, 1.875, 1.9375}};
    SolvePolicy solve{};
    solve.iteration.max_iterations = 128U;
    solve.rank = RankPolicy::reject;
    const auto estimate = signal::fitAR(
        observations.view(), 1U, solve,
        Limits{.elements = 4096U, .bytes = 64U * 1024U, .evaluations = 0U});
    Matrix coefficients(2U, 1U);
    coefficients.at(0U, 0U) = 1.0;
    coefficients.at(1U, 0U) = 0.5;
    Matrix history(1U, 1U, 4.0);
    Matrix innovation(1U, 1U, 2.0);
    const auto forecast = signal::forecastVAR(
        coefficients.view(), history.view(), innovation.view(), 2U, solve,
        Limits{.elements = 128U, .bytes = 8192U, .evaluations = 0U});
    if (!require(estimate.hasValue() &&
                     std::abs(estimate.value().parameters.at(0U, 0U) - 1.0) <
                         1.0e-12 &&
                     std::abs(estimate.value().parameters.at(1U, 0U) - 0.5) <
                         1.0e-12 &&
                     forecast.hasValue() &&
                     forecast.value().mean.at(0U, 0U) == 3.0 &&
                     forecast.value().mean.at(1U, 0U) == 2.5 &&
                     forecast.value().stable_dynamics &&
                     forecast.value().marginal_covariance.at(
                         std::array<Index, 3U>{1U, 0U, 0U}) == 2.5,
                 "installed autoregression fit/forecast APIs failed")) {
      return 1;
    }
  }

  {
    const Vector observations{
        std::array<Scalar, 6U>{0.0, 0.0, 0.0, 1.0, 1.0, 1.0}};
    probability::Rng rng(41U);
    const statistics::BootstrapPolicy calibration{
        .kind = statistics::BootstrapKind::iid,
        .block_length = 1U,
        .draws = 127U,
        .confidence = 0.95,
        .interval = statistics::QuantileInterval::percentile,
        .invalid = statistics::InvalidDraw::reject};
    const auto test = signal::changePointTest(
        observations.view(), {2U, calibration}, rng,
        Limits{.elements = 64U, .bytes = 4096U, .evaluations = 127U});
    if (!require(test.hasValue() && test.value().p_value.has_value() &&
                     std::abs(test.value().statistic - std::sqrt(6.0)) <
                         1.0e-12 &&
                     !test.value().effective_df,
                 "installed C058 change-point API failed")) {
      return 1;
    }
  }

  {
    const Vector input(std::array{1.0, 2.0, 3.0});
    const auto prefixes =
        signal::cumulativeSum(input.view(), Limits{64U, 1024U, 0U});
    if (!require(prefixes.hasValue() && prefixes.value().size() == 3U &&
                     prefixes.value().at(2U) == 6.0,
                 "installed temporal utilities API failed")) {
      return 1;
    }
  }

  {
    const auto shape = TensorShape::create(std::array<Extent, 2U>{2U, 2U});
    auto input = Tensor::create(shape.value(), 0.0, TensorLimits{4U});
    input.value().data()[0U] = 1.0;
    input.value().data()[1U] = 2.0;
    input.value().data()[2U] = 3.0;
    input.value().data()[3U] = 4.0;
    SolvePolicy policy{};
    policy.rank_abs = 1.0e-14;
    policy.rank_rel = 1.0e-12;
    policy.iteration.max_iterations = 64U;
    const Limits limits{1024U, 65536U, 0U};
    const auto factors = tuckerHOSVD(
        input.value(), std::array<Extent, 2U>{2U, 2U}, policy, limits);
    const auto reconstructed =
        factors.hasValue()
            ? reconstructTucker(factors.value(), limits)
            : Result<Tensor>::failure(ErrorCode::InvalidDomain,
                                      "installed HOSVD setup failed");
    if (!require(factors.hasValue() && reconstructed.hasValue() &&
                     reconstructed.value().shape().extent(0U) == 2U &&
                     reconstructed.value().shape().extent(1U) == 2U &&
                     std::abs(reconstructed.value().data()[0U] - 1.0) <
                         1.0e-10 &&
                     std::abs(reconstructed.value().data()[3U] - 4.0) < 1.0e-10,
                 "installed Tucker/HOSVD API failed")) {
      return 1;
    }
  }

  {
    const Vector samples{std::array<Scalar, 5U>{0.0, 1.0, 4.0, 9.0, 16.0}};
    constexpr Limits limits{64U, 1U << 16U, 0U};
    const auto smooth =
        signal::savitzkyGolay(samples.view(), 3U, 2U, 0U, 0.5, limits);
    const auto slope =
        signal::savitzkyGolay(samples.view(), 3U, 2U, 1U, 0.5, limits);
    if (!require(smooth.hasValue() && slope.hasValue() &&
                     std::abs(smooth.value().at(4U) - 16.0) < 1.0e-11 &&
                     std::abs(slope.value().at(4U) - 16.0) < 1.0e-10,
                 "installed C085 Savitzky-Golay API failed")) {
      return 1;
    }
  }

  {
    const Vector times{std::array<Scalar, 3U>{0.0, 1.0, 3.0}};
    Matrix values(3U, 1U);
    values.at(0U, 0U) = 0.0;
    values.at(1U, 0U) = 2.0;
    values.at(2U, 0U) = 6.0;
    const SeriesView series{times.view(), values.view(), {}, std::nullopt};
    constexpr Limits limits{4096U, 1U << 20U, 0U};
    const auto integral = cumulativeIntegral(series, limits);
    const WeightSpec unit{.rule = WeightRule::unweighted,
                          .rowWeights = std::nullopt,
                          .componentWeights = std::nullopt,
                          .frequencyCounts = {}};
    SolvePolicy policy{};
    policy.iteration.max_iterations = 64U;
    policy.rank = RankPolicy::minimum_norm;
    const auto fitted = trend(series, 1U, unit, policy, limits);
    if (!require(integral.hasValue() && integral.value().at(2U) == 9.0 &&
                     fitted.hasValue() &&
                     std::abs(fitted.value().parameters.at(0U, 0U)) < 1.0e-12 &&
                     std::abs(fitted.value().parameters.at(1U, 0U) - 2.0) <
                         1.0e-12,
                 "installed C115 series API failed")) {
      return 1;
    }
  }

  {
    const Vector times{std::array<Scalar, 4U>{0.0, 1.0, 2.0, 3.0}};
    Matrix first(4U, 1U);
    Matrix second(4U, 1U);
    for (Index row = 0U; row < 4U; ++row) {
      first.at(row, 0U) = static_cast<Scalar>(row + 1U);
      second.at(row, 0U) = static_cast<Scalar>(row) - 1.0;
    }
    const SeriesView x{times.view(), first.view(), {}, 1.0};
    const SeriesView y{times.view(), second.view(), {}, 1.0};
    constexpr std::array<std::int64_t, 1U> lags{0};
    constexpr std::array<Index, 2U> pair{0U, 1U};
    const std::array<IndexList, 1U> components{IndexList{pair}};
    const std::array<IndexList, 1U> selected{IndexList{pair}};
    const statistics::MomentRequest request{
        .orders = 0b0010U,
        .representation = statistics::MomentRepresentation::selected,
        .selected = selected,
        .contraction = std::nullopt};
    const signal::LagMomentSpec spec{.lags = lags,
                                     .components = components,
                                     .center = CenterRule::estimated,
                                     .request = request};
    constexpr Limits limits{4096U, 1U << 20U, 0U};
    const auto moments = signal::laggedHigherMoments(x, y, spec, limits);
    if (!require(moments.hasValue() &&
                     moments.value().diagnostics.global.valid == 4U &&
                     std::abs(moments.value().terms.view()[0U].values.at(0U) -
                              1.25) < 1.0e-12,
                 "installed C082 lagged-moment API failed")) {
      return 1;
    }
  }

  {
    const Vector samples{std::array<Scalar, 3U>{0.0, 1.0, 2.0}};
    constexpr std::array<Index, 3U> lags{0U, 1U, 2U};
    constexpr Limits limits{64U, 1024U, 0U};
    const auto covariance = signal::autocovariance(
        samples.view(), lags, signal::LagNormalization::full_count, limits);
    const auto correlation = signal::autocorrelation(
        samples.view(), lags, signal::LagNormalization::overlap_count, limits);
    if (!require(covariance.hasValue() && correlation.hasValue() &&
                     std::abs(covariance.value().values().at(0U) - 2.0 / 3.0) <
                         1.0e-12 &&
                     correlation.value().values().at(0U) == 1.0 &&
                     std::abs(correlation.value().values().at(2U) + 1.5) <
                         1.0e-12,
                 "installed finite-lag dependence API failed")) {
      return 1;
    }
  }

  {
    const Vector first{std::array<Scalar, 3U>{1.0, 0.0, 0.0}};
    const Vector second{std::array<Scalar, 3U>{0.0, 1.0, 0.0}};
    constexpr std::array<std::int64_t, 2U> signedLags{1, -1};
    constexpr Limits limits{64U, 1024U, 0U};
    const auto correlation =
        signal::crossCorrelation(first.view(), second.view(), signedLags,
                                 signal::LagNormalization::full_count, limits);
    if (!require(correlation.hasValue() &&
                     std::abs(correlation.value().values().at(0U) + 1.0 / 6.0) <
                         1.0e-12 &&
                     std::abs(correlation.value().values().at(1U) - 5.0 / 6.0) <
                         1.0e-12,
                 "installed signed cross-correlation API failed")) {
      return 1;
    }
  }

  {
    const Vector autocovariance{std::array<Scalar, 3U>{1.0, 0.5, 0.25}};
    SolvePolicy policy{};
    policy.iteration.max_iterations = 2U;
    constexpr Limits limits{64U, 1024U, 0U};
    const auto partial = signal::partialAutocorrelation(autocovariance.view(),
                                                        2U, policy, limits);
    if (!require(partial.hasValue() && partial.value().size() == 2U &&
                     std::abs(partial.value().at(0U) - 0.5) < 1.0e-12 &&
                     std::abs(partial.value().at(1U)) < 1.0e-12,
                 "installed partial-autocorrelation API failed")) {
      return 1;
    }
  }

  {
    const Vector autocovariance{std::array<Scalar, 3U>{1.0, 0.5, 0.25}};
    const auto variance =
        signal::meanVarianceWithAutocorrelation(autocovariance.view(), 3U);
    if (!require(variance.hasValue() &&
                     std::abs(variance.value() - (11.0 / 18.0)) < 1.0e-12,
                 "installed mean-variance-with-autocorrelation API failed")) {
      return 1;
    }
  }

  {
    const std::array<Complex, 4U> values{
        {{2.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}, {2.0, 0.0}}};
    const linear::ComplexMatrixView matrix{values, 2U, 2U, 2U, 1U};
    constexpr Limits limits{256U, 32768U, 0U};
    SolvePolicy policy{};
    policy.iteration.abs = 1.0e-12;
    policy.iteration.rel = 1.0e-12;
    policy.iteration.max_iterations = 64U;
    policy.rank_rel = 1.0e-12;
    const auto product = linear::multiply(matrix, matrix, limits);
    const auto adjoint = linear::conjugateTranspose(matrix, limits);
    const auto solution = linear::solveComplex(matrix, matrix, policy, limits);
    const auto eigen = linear::eigenHermitian(matrix, policy, limits);
    const auto svd = linear::factorComplexSVD(matrix, policy, limits);
    if (!require(product.hasValue() && adjoint.hasValue() &&
                     solution.hasValue() && eigen.hasValue() && svd.hasValue(),
                 "installed complex linear algebra API failed")) {
      return 1;
    }
  }

  if (!verifyInstalledKnownErrorCovariance() ||
      !verifyInstalledCovarianceUncertaintyAnchors() ||
      !verifyInstalledGeometryAnchors() ||
      !verifyRobustOrderStatisticContracts() ||
      !verifyPopulationCovarianceContracts() || !verifyCorrelationContracts()) {
    return 1;
  }
  if (!verifyWeightedPopulationContracts()) {
    return 1;
  }
  if (!verifyInstalledGroupedDiagnosticsAnchors()) {
    return 1;
  }
  if (!verifyInstalledInnovationStatisticsContract()) {
    return 1;
  }
  if (!verifyInstalledDiagnosticWarningAnchors()) {
    return 1;
  }
  if (!verifyInstalledMomentStateContracts()) {
    return 1;
  }
  if (!verifyInstalledProbabilityAndSamplingContracts()) {
    return 1;
  }
  if (!verifyInstalledPositionalMeanAndRatioFloor()) {
    return 1;
  }
  if (!verifyInstalledEmpiricalJointContract()) {
    return 1;
  }
  if (!verifyInstalledDiagnosticCounts()) {
    return 1;
  }
  if (!verifyInstalledDiagnosticRangeAnchors()) {
    return 1;
  }
  if (!verifyInstalledU06StatisticsContracts()) {
    return 1;
  }
  if (!verifyInstalledDiagnosticContracts()) {
    return 1;
  }
  if (!verifyInstalledGeometryAndAffineContracts()) {
    return 1;
  }
  if (!verifyInstalledFilteringContracts()) {
    return 1;
  }

  {
    const Vector retainedSample(std::array{1.0, 2.0, 4.0});
    const auto retainedMean = statistics::mean(retainedSample.view());
    const auto retainedPopulationVariance =
        statistics::populationVariance(retainedSample.view());
    const auto retainedSampleVariance =
        statistics::sampleVariance(retainedSample.view());
    const auto retainedPopulationStandardDeviation =
        statistics::populationStandardDeviation(retainedSample.view());
    const auto retainedSampleStandardDeviation =
        statistics::sampleStandardDeviation(retainedSample.view());
    if (!require(retainedMean.hasValue() &&
                     std::abs(retainedMean.value() - 7.0 / 3.0) < 1.0e-12 &&
                     retainedPopulationVariance.hasValue() &&
                     std::abs(retainedPopulationVariance.value() - 14.0 / 9.0) <
                         1.0e-12 &&
                     retainedSampleVariance.hasValue() &&
                     std::abs(retainedSampleVariance.value() - 7.0 / 3.0) <
                         1.0e-12 &&
                     retainedPopulationStandardDeviation.hasValue() &&
                     std::abs(retainedPopulationStandardDeviation.value() -
                              std::sqrt(14.0) / 3.0) < 1.0e-12 &&
                     retainedSampleStandardDeviation.hasValue() &&
                     std::abs(retainedSampleStandardDeviation.value() -
                              std::sqrt(7.0 / 3.0)) < 1.0e-12,
                 "installed retained descriptive APIs failed")) {
      return 1;
    }

    const Vector emptySample;
    if (!requireError(statistics::mean(emptySample.view()),
                      ErrorCode::InvalidExtent,
                      "installed retained mean accepted an empty sample") ||
        !requireError(statistics::populationVariance(emptySample.view()),
                      ErrorCode::InvalidExtent,
                      "installed retained population variance accepted an "
                      "empty sample") ||
        !requireError(
            statistics::sampleVariance(emptySample.view()),
            ErrorCode::InvalidExtent,
            "installed retained sample variance accepted an empty sample")) {
      return 1;
    }

    const Vector singletonSample(std::array{5.0});
    if (!require(
            statistics::populationVariance(singletonSample.view()).hasValue() &&
                statistics::populationVariance(singletonSample.view())
                        .value() == 0.0,
            "installed retained population variance singleton failed") ||
        !requireError(
            statistics::sampleVariance(singletonSample.view()),
            ErrorCode::InsufficientSamples,
            "installed retained sample variance accepted a singleton")) {
      return 1;
    }
  }

  const std::array<Extent, 2> tensorExtents{2U, 2U};
  const auto tensorShape = TensorShape::create(tensorExtents);
  if (!require(tensorShape.hasValue(), "tensor shape construction failed")) {
    return 1;
  }
  auto tensor = Tensor::create(tensorShape.value(), 0.0, TensorLimits{4U});
  if (!require(tensor.hasValue(), "tensor allocation failed")) {
    return 1;
  }
  tensor.value().at(std::array<Index, 2>{1U, 1U}) = 5.0;
  if (!require(tensor.value().at(std::array<Index, 2>{1U, 1U}) == 5.0,
               "installed tensor access failed")) {
    return 1;
  }

  const Limits limits{.elements = 64U, .bytes = 4096U, .evaluations = 64U};
  {
    const Vector input(std::array{2.0, 3.0});
    const Vector diagonal(std::array{4.0, 5.0});
    const auto action =
        linear::apply(linear::DiagonalMatrix{diagonal}, input.view(), limits);
    const auto structured = covariance::structuredCovariance(
        {covariance::StructureKind::diagonal_low_rank,
         diagonal.view(),
         std::nullopt,
         {},
         std::nullopt,
         std::nullopt},
        SolvePolicy{}, limits);
    if (!require(
            action.hasValue() && action.value().at(0) == 8 &&
                structured.hasValue(),
            "installed structured construction or diagonal action failed")) {
      return 1;
    }
    const auto applied = covariance::applyStructuredCovariance(
        structured.value(), input.view(), limits);
    if (!require(applied.hasValue() && applied.value().at(1) == 15,
                 "installed structured covariance action failed")) {
      return 1;
    }
    const auto sparse = linear::sparseCSRFromTriplets(
        2, 2, std::array{linear::Triplet{0, 1, 4}}, limits);
    if (!require(sparse.hasValue(), "installed sparse construction failed")) {
      return 1;
    }
    const auto sparse_product =
        linear::apply(sparse.value(), input.view(), limits);
    if (!require(sparse_product.hasValue() &&
                     sparse_product.value().at(0) == 12,
                 "installed sparse action failed")) {
      return 1;
    }
    const Vector iterative_rhs(std::array{2.0, 8.0});
    const Vector iterative_start(2U);
    const linear::LinearMap iterative_map{
        2U,
        2U,
        [](ConstVectorView x) {
          return Result<Vector>::success(
              Vector{std::array{2.0 * x.at(0U), 4.0 * x.at(1U)}});
        },
        {}};
    SolvePolicy iterative_policy;
    iterative_policy.iteration.abs = 1e-12;
    iterative_policy.iteration.rel = 1e-12;
    iterative_policy.iteration.max_iterations = 4U;
    iterative_policy.iteration.max_evaluations = limits.evaluations;
    iterative_policy.restart = 2U;
    const auto iterative =
        linear::cg(iterative_map, iterative_rhs.view(), iterative_start.view(),
                   nullptr, iterative_policy, limits);
    if (!require(iterative.hasValue() &&
                     iterative.value().termination == Termination::converged &&
                     std::abs(iterative.value().value.at(0U) - 1.0) < 1e-12 &&
                     std::abs(iterative.value().value.at(1U) - 2.0) < 1e-12,
                 "installed iterative solver API failed")) {
      return 1;
    }
  }
  const auto tensorProduct = hadamard(tensor.value(), tensor.value(), limits);
  if (!require(tensorProduct.hasValue() &&
                   tensorProduct.value().at(std::array<Index, 2>{1U, 1U}) ==
                       25.0,
               "installed tensor Hadamard API failed")) {
    return 1;
  }
  const auto tensorQuotient = divide(tensor.value(), 5.0, limits);
  if (!require(tensorQuotient.hasValue() &&
                   tensorQuotient.value().at(std::array<Index, 2>{1U, 1U}) ==
                       1.0,
               "installed tensor division API failed")) {
    return 1;
  }
  const std::array<Extent, 2> broadcastShape{2U, 2U};
  const std::array<Index, 2> broadcastAxes{0U, 1U};
  const auto broadcast =
      broadcastTo(tensor.value(), broadcastShape, broadcastAxes, limits);
  if (!require(broadcast.hasValue() &&
                   broadcast.value().at(std::array<Index, 2>{1U, 1U}) == 5.0,
               "installed tensor broadcast API failed")) {
    return 1;
  }
  const auto transformed = transformElements(
      tensor.value(),
      [](Scalar value) -> Result<Scalar> {
        return Result<Scalar>::success(value + 1.0);
      },
      limits);
  if (!require(transformed.hasValue() &&
                   transformed.value().at(std::array<Index, 2>{1U, 1U}) == 6.0,
               "installed tensor transform API failed")) {
    return 1;
  }

  Matrix matrix(2U, 2U);
  matrix.at(0U, 0U) = 1.0;
  matrix.at(0U, 1U) = 2.0;
  matrix.at(1U, 0U) = 3.0;
  matrix.at(1U, 1U) = 4.0;
  const auto matrixProduct = hadamard(matrix.view(), matrix.view(), limits);
  if (!require(matrixProduct.hasValue() &&
                   matrixProduct.value().at(1U, 1U) == 16.0,
               "installed matrix Hadamard API failed")) {
    return 1;
  }
  const auto matrixNorm = frobenius(matrix.view());
  if (!require(matrixNorm.hasValue() && matrixNorm.value() > 5.47 &&
                   matrixNorm.value() < 5.48,
               "installed matrix Frobenius API failed")) {
    return 1;
  }
  using MatrixInner = Result<Scalar> (*)(ConstMatrixView, ConstMatrixView);
  using TensorInner = Result<Scalar> (*)(const Tensor&, const Tensor&);
  static_assert(
      std::is_same_v<decltype(static_cast<MatrixInner>(&frobeniusInner)),
                     MatrixInner>);
  static_assert(
      std::is_same_v<decltype(static_cast<TensorInner>(&frobeniusInner)),
                     TensorInner>);
  const auto matrixInner = frobeniusInner(matrix.view(), matrix.view());
  if (!require(matrixInner.hasValue() && matrixInner.value() == 30.0,
               "installed matrix Frobenius inner-product API failed")) {
    return 1;
  }
  const auto tensorNorm = frobenius(tensor.value());
  const auto tensorInner = frobeniusInner(tensor.value(), tensor.value());
  if (!require(tensorNorm.hasValue() && tensorInner.hasValue() &&
                   tensorInner.value() == 25.0,
               "installed tensor Frobenius APIs failed")) {
    return 1;
  }

  Vector vector(2U);
  vector.at(0U) = 5.0;
  vector.at(1U) = 6.0;
  const auto vectorProduct = hadamard(vector.view(), vector.view(), limits);
  if (!require(vectorProduct.hasValue() &&
                   vectorProduct.value().at(0U) == 25.0 &&
                   vectorProduct.value().at(1U) == 36.0,
               "installed vector Hadamard API failed")) {
    return 1;
  }

  PrintOptions printOptions;
  printOptions.maxElements = 2U;
  std::ostringstream formatted;
  print(formatted, tensor.value(), printOptions);
  if (!require(formatted.str().find("2 omitted") != std::string::npos,
               "installed bounded tensor printing failed")) {
    return 1;
  }
  const std::array<Extent, 1> scalarExtents{1U};
  const auto scalarShape = TensorShape::create(scalarExtents);
  if (!require(scalarShape.hasValue(), "scalar shape construction failed")) {
    return 1;
  }
  auto scalarTensor =
      Tensor::create(scalarShape.value(), 12.0, TensorLimits{1U});
  if (!require(scalarTensor.hasValue(), "scalar tensor allocation failed")) {
    return 1;
  }
  auto firstMoment = FirstMoment::create(scalarTensor.value());
  auto moments = MultivariateMoments::create(1U);
  if (!require(firstMoment.hasValue() && moments.hasValue(),
               "installed moment API construction failed")) {
    return 1;
  }
  if (!require(moments.value().setFirstMoment(firstMoment.value()).ok(),
               "installed moment setter failed")) {
    return 1;
  }
  formatted << vector << matrix << tensor.value() << tensorShape.value()
            << firstMoment.value() << moments.value();
  if (!require(formatted.str().find("MultivariateMoments(") !=
                   std::string::npos,
               "installed stream insertion symbols failed to link")) {
    return 1;
  }

  const auto result = multiply(matrix.view(), vector.view());
  if (!require(result.hasValue(), "matrix-vector multiplication failed")) {
    return 1;
  }
  if (!require(result.value().size() == 2U, "unexpected result size")) {
    return 1;
  }
  if (!require(result.value().at(0U) == 17.0 && result.value().at(1U) == 39.0,
               "unexpected matrix-vector result")) {
    return 1;
  }

  Matrix diagonal(2U, 2U);
  diagonal.at(0U, 0U) = 2.0;
  diagonal.at(1U, 1U) = 3.0;
  Vector diagonalInput(2U);
  diagonalInput.at(0U) = 2.0;
  diagonalInput.at(1U) = 3.0;
  const auto diagonalResult = multiply(diagonal.view(), diagonalInput.view());
  if (!require(diagonalResult.hasValue(),
               "diagonal matrix-vector multiplication failed")) {
    return 1;
  }
  if (!require(diagonalResult.value().at(0U) == 4.0 &&
                   diagonalResult.value().at(1U) == 9.0,
               "unexpected diagonal matrix-vector result")) {
    return 1;
  }

  Vector rightHandSide(2U);
  rightHandSide.at(0U) = 4.0;
  rightHandSide.at(1U) = 9.0;
  const auto factorized = vss::math::linear::factorizeLU(diagonal.view());
  if (!require(factorized.hasValue(), "LU factorization failed")) {
    return 1;
  }
  const auto solved = factorized.value().solve(rightHandSide.view());
  if (!require(solved.hasValue(), "LU solve failed")) {
    return 1;
  }
  if (!require(solved.value().solution().at(0U) == 2.0 &&
                   solved.value().solution().at(1U) == 3.0,
               "unexpected LU solution")) {
    return 1;
  }
  if (!require(solved.value().conditionReport().has_value(),
               "LU solve did not return condition diagnostics")) {
    return 1;
  }

  Matrix generalizedA(2U, 2U);
  generalizedA.at(0U, 0U) = 2.0;
  generalizedA.at(1U, 1U) = 12.0;
  Matrix generalizedB(2U, 2U);
  generalizedB.at(0U, 0U) = 1.0;
  generalizedB.at(1U, 1U) = 3.0;
  SolvePolicy generalizedPolicy{};
  generalizedPolicy.iteration.max_iterations = 64U;
  const auto generalized = linear::factorGeneralizedSymmetric(
      generalizedA.view(), generalizedB.view(), generalizedPolicy,
      Limits{.elements = 100'000U,
             .bytes = std::size_t{8U} * 1024U * 1024U,
             .evaluations = 0U});
  if (!require(generalized.hasValue(),
               "installed generalized eigen API failed")) {
    return 1;
  }
  if (!require(std::abs(generalized.value().values.at(0U) - 2.0) < 1.0e-12 &&
                   std::abs(generalized.value().values.at(1U) - 4.0) < 1.0e-12,
               "installed generalized eigen values are incorrect")) {
    return 1;
  }

  const std::array<Index, 2> indices{4U, 9U};
  const auto ownedIndices = Array<Index>::copy(indices, limits);
  if (!require(ownedIndices.hasValue() &&
                   ownedIndices.value().view().size() == indices.size() &&
                   ownedIndices.value().view()[1] == 9U,
               "installed immutable Array copy failed")) {
    return 1;
  }

  Matrix exchange(2U, 2U);
  exchange.at(0U, 1U) = 1.0;
  exchange.at(1U, 0U) = 1.0;
  SolvePolicy decompositionPolicy;
  decompositionPolicy.iteration.max_iterations = 64U;
  const auto indefiniteFactor =
      linear::factorLDLT(exchange.view(), decompositionPolicy, limits);
  if (!require(indefiniteFactor.hasValue() &&
                   indefiniteFactor.value().rank == 2U &&
                   indefiniteFactor.value().pivot_sizes.view().size() == 1U &&
                   indefiniteFactor.value().pivot_sizes.view()[0] == 2U,
               "installed symmetric-indefinite LDLT factorization failed")) {
    return 1;
  }

  Matrix singular(2U, 2U);
  const auto singularFactor = linear::factorizeLU(singular.view());
  if (!require(singularFactor.hasValue() && singularFactor.value().isSingular(),
               "zero matrix did not produce a singular LU diagnostic")) {
    return 1;
  }
  Vector nanVector(2U);
  nanVector.at(0U) = std::numeric_limits<Scalar>::quiet_NaN();
  nanVector.at(1U) = 1.0;
  if (!requireError(singularFactor.value().solve(nanVector.view()),
                    ErrorCode::NonFiniteInput,
                    "singular vector solve did not prioritize NaN input")) {
    return 1;
  }
  Matrix infiniteMatrix(2U, 1U);
  infiniteMatrix.at(0U, 0U) = std::numeric_limits<Scalar>::infinity();
  infiniteMatrix.at(1U, 0U) = 1.0;
  if (!requireError(singularFactor.value().solve(infiniteMatrix.view()),
                    ErrorCode::NonFiniteInput,
                    "singular matrix solve did not prioritize infinity")) {
    return 1;
  }
  Matrix emptyColumns(2U, 0U);
  if (!requireError(singularFactor.value().solve(emptyColumns.view()),
                    ErrorCode::InvalidExtent,
                    "singular matrix solve accepted an empty RHS")) {
    return 1;
  }

  Matrix illConditionedInput(2U, 2U);
  illConditionedInput.at(0U, 0U) = 1.0;
  illConditionedInput.at(1U, 1U) = 1.0e-8;
  linear::FactorizationOptions factorizationOptions;
  factorizationOptions.conditionLimit = 2.0;
  const auto illConditionedFactor =
      linear::factorizeLU(illConditionedInput.view(), factorizationOptions);
  if (!require(
          illConditionedFactor.hasValue() &&
              illConditionedFactor.value().conditionReport().classification ==
                  linear::ConditionClassification::IllConditioned,
          "configured ill-conditioned LU factorization did not succeed")) {
    return 1;
  }
  if (!requireError(
          illConditionedFactor.value().solve(nanVector.view()),
          ErrorCode::NonFiniteInput,
          "ill-conditioned vector solve did not prioritize NaN input")) {
    return 1;
  }
  if (!requireError(
          illConditionedFactor.value().solve(infiniteMatrix.view()),
          ErrorCode::NonFiniteInput,
          "ill-conditioned matrix solve did not prioritize infinity")) {
    return 1;
  }

  using InverseDifferentialFunction =
      Result<linear::FixedRankInverseDifferential> (*)(
          const linear::FixedRankInverseRequest&, Limits);
  const InverseDifferentialFunction inverseDifferential =
      &linear::fixedRankInverseDifferential;
  Matrix inverseResponse(1U, 1U, 2.0);
  Vector inverseObserved(1U, 4.0);
  Matrix inverseCovariance(2U, 2U, 0.0);
  inverseCovariance.at(0U, 0U) = 1.0;
  inverseCovariance.at(1U, 1U) = 1.0;
  SolvePolicy inversePolicy{};
  inversePolicy.iteration.max_iterations = 64U;
  const auto inverseResult =
      inverseDifferential({inverseResponse.view(), inverseObserved.view(),
                           inverseCovariance.view(), 0.5, 0.0, inversePolicy},
                          Limits{4096U, 65536U, 0U});
  if (!require(inverseResult.hasValue() &&
                   inverseResult.value().retained_rank == 1U &&
                   std::abs(inverseResult.value().value.at(0U) - 2.0) <
                       1.0e-12 &&
                   std::abs(inverseResult.value().jacobian.at(0U, 0U) + 1.0) <
                       1.0e-12,
               "installed fixed-rank inverse differential failed")) {
    return 1;
  }

  Matrix rankAwareDesign(1U, 2U, 1.0);
  Matrix rankAwareObservations(1U, 1U, 4.0);
  SolvePolicy rankAwarePolicy;
  rankAwarePolicy.iteration.max_iterations = 64U;
  rankAwarePolicy.rank = RankPolicy::minimum_norm;
  const auto rankAware = linear::leastSquaresMinNorm(
      rankAwareDesign.view(), rankAwareObservations.view(), rankAwarePolicy,
      limits);
  if (!require(rankAware.hasValue() && rankAware.value().rank == 1U &&
                   rankAware.value().identified_basis.has_value() &&
                   std::abs(rankAware.value().parameters.at(0U, 0U) - 2.0) <
                       1.0e-12 &&
                   std::abs(rankAware.value().parameters.at(1U, 0U) - 2.0) <
                       1.0e-12 &&
                   rankAware.value().residual_norms.at(0U) < 1.0e-12,
               "installed rank-aware minimum-norm least-squares API failed")) {
    return 1;
  }
  const auto pseudoinverse = linear::pseudoinverseSolve(
      rankAwareDesign.view(), rankAwareObservations.view(), rankAwarePolicy,
      limits);
  if (!require(pseudoinverse.hasValue() && pseudoinverse.value().rank == 1U &&
                   pseudoinverse.value().rank_cutoff ==
                       rankAware.value().rank_cutoff &&
                   std::abs(pseudoinverse.value().parameters.at(0U, 0U) -
                            rankAware.value().parameters.at(0U, 0U)) <
                       1.0e-12 &&
                   std::abs(pseudoinverse.value().parameters.at(1U, 0U) -
                            rankAware.value().parameters.at(1U, 0U)) < 1.0e-12,
               "installed cutoff pseudoinverse API failed")) {
    return 1;
  }
  const auto nullBasis =
      linear::nullSpace(rankAwareDesign.view(), rankAwarePolicy, limits);
  if (!require(nullBasis.hasValue() && nullBasis.value().rows() == 2U &&
                   nullBasis.value().columns() == 1U &&
                   std::abs(nullBasis.value().at(0U, 0U) +
                            nullBasis.value().at(1U, 0U)) < 1.0e-12 &&
                   std::abs(std::hypot(nullBasis.value().at(0U, 0U),
                                       nullBasis.value().at(1U, 0U)) -
                            1.0) < 1.0e-12,
               "installed right-null-space API failed")) {
    return 1;
  }

  Matrix fullQrInput(3U, 2U);
  fullQrInput.at(0U, 0U) = 1.0;
  fullQrInput.at(1U, 1U) = 2.0;
  fullQrInput.at(2U, 0U) = 1.0;
  fullQrInput.at(2U, 1U) = 1.0;
  SolvePolicy fullQrPolicy{};
  fullQrPolicy.iteration.max_iterations = 128U;
  const auto fullQr = linear::factorFullQR(
      fullQrInput.view(), linear::QRColumnOrder::pivoted, fullQrPolicy, limits);
  if (!require(fullQr.hasValue() && fullQr.value().orthogonal.rows() == 3U &&
                   fullQr.value().orthogonal.columns() == 3U &&
                   fullQr.value().upper.rows() == 3U &&
                   fullQr.value().upper.columns() == 2U &&
                   fullQr.value().permutation.view()[0U] == 1U &&
                   fullQr.value().rank == 2U,
               "installed full QR API failed")) {
    return 1;
  }

  Matrix jointCovariance(2U, 2U);
  jointCovariance.at(0U, 0U) = 4.0;
  jointCovariance.at(0U, 1U) = 3.0;
  jointCovariance.at(1U, 0U) = 3.0;
  jointCovariance.at(1U, 1U) = 9.0;
  const std::array<Index, 1U> kept{0U};
  const std::array<Index, 1U> conditioned{1U};
  const auto conditional = covariance::conditionalCovariance(
      jointCovariance.view(), kept, conditioned, decompositionPolicy, limits);
  if (!require(conditional.hasValue() && conditional.value().rank == 1U &&
                   std::abs(conditional.value().covariance.at(0U, 0U) - 3.0) <
                       1.0e-12,
               "installed conditional covariance API failed")) {
    return 1;
  }
  const Vector whiteningInput{std::array<Scalar, 2U>{2.0, 3.0}};
  const auto whitening =
      covariance::whitenSupported(jointCovariance.view(), whiteningInput.view(),
                                  decompositionPolicy, limits);
  const auto mahalanobis =
      whitening.hasValue()
          ? covariance::mahalanobisSquared(whitening.value(),
                                           whiteningInput.view())
          : Result<Scalar>::failure(ErrorCode::InvalidDomain,
                                    "whitening consumer setup failed");
  if (!require(whitening.hasValue() && mahalanobis.hasValue() &&
                   std::abs(mahalanobis.value() - (4.0 / 3.0)) < 1.0e-12,
               "installed covariance whitening APIs failed")) {
    return 1;
  }

  Matrix glsDesign(2U, 1U, 1.0);
  Matrix glsObservations(2U, 1U);
  glsObservations.at(0U, 0U) = 1.0;
  glsObservations.at(1U, 0U) = 3.0;
  Matrix glsCovariance(2U, 2U);
  glsCovariance.at(0U, 0U) = 4.0;
  glsCovariance.at(0U, 1U) = 1.0;
  glsCovariance.at(1U, 0U) = 1.0;
  glsCovariance.at(1U, 1U) = 1.0;
  SolvePolicy glsPolicy = decompositionPolicy;
  glsPolicy.rank = RankPolicy::supported_subspace;
  const auto gls = linear::generalizedLinearEstimate(
      glsDesign.view(), glsObservations.view(), glsCovariance.view(), glsPolicy,
      limits);
  if (!require(gls.hasValue() && gls.value().covariance.has_value() &&
                   std::abs(gls.value().parameters.at(0U, 0U) - 3.0) <
                       1.0e-12 &&
                   std::abs(gls.value().covariance->at(0U, 0U) - 1.0) < 1.0e-12,
               "installed known-covariance GLS API failed")) {
    return 1;
  }

  Matrix reductionInput(2U, 2U);
  reductionInput.at(0U, 0U) = 3.0;
  const Limits reductionLimits{
      .elements = 4096U, .bytes = 262144U, .evaluations = 64U};
  const auto reduced = linear::lowRankApproximation(reductionInput.view(), 1U,
                                                    glsPolicy, reductionLimits);
  if (!require(reduced.hasValue() && reduced.value().singular.at(0U) == 3.0 &&
                   reduced.value().residual_frobenius == 0.0,
               "installed low-rank approximation API failed")) {
    return 1;
  }
  const auto excessiveRank = linear::lowRankApproximation(
      reductionInput.view(), 3U, glsPolicy, reductionLimits);
  if (!require(
          !excessiveRank &&
              excessiveRank.status().code() == ErrorCode::InvalidExtent,
          "installed excessive approximation rank must be invalid extent")) {
    return 1;
  }
  Matrix sampleRows(4U, 2U);
  sampleRows.at(0U, 0U) = 2.0;
  sampleRows.at(1U, 0U) = -2.0;
  sampleRows.at(2U, 1U) = 1.0;
  sampleRows.at(3U, 1U) = -1.0;
  const std::array<Index, 1U> sampleShape{2U};
  const SampleView sampleView{
      .rows = sampleRows.view(), .observation_shape = sampleShape, .valid = {}};
  const auto principal =
      linear::pca(sampleView, 1U, true, glsPolicy, reductionLimits);
  if (!require(principal.hasValue() &&
                   std::abs(principal.value().explained_variance.at(0U) -
                            (8.0 / 3.0)) < 1.0e-12,
               "installed centered PCA API failed")) {
    return 1;
  }

  Matrix propagatedCovariance(2U, 2U);
  propagatedCovariance.at(0U, 0U) = 4.0;
  propagatedCovariance.at(1U, 1U) = 9.0;
  const PropagationResult propagated{
      .mean = Vector{std::array<Scalar, 2U>{2.0, -3.0}},
      .covariance = propagatedCovariance,
      .method = Approximation::exact,
      .diagnostics = {},
      .covariance_check = PropagationCovarianceCheck::positive_semidefinite};
  const auto uncertainty = covariance::summarizeUncertainty(
      propagated, 2.0, std::nullopt, std::nullopt, reductionLimits);
  if (!require(uncertainty.hasValue() &&
                   uncertainty.value().standard.at(0U) == 2.0 &&
                   uncertainty.value().expanded.at(1U) == 6.0,
               "installed uncertainty summary API failed")) {
    return 1;
  }

  const std::array<Index, 1U> marginalIndex{1U};
  const auto marginal = covariance::marginalCovariance(
      jointCovariance.view(), marginalIndex, glsPolicy, reductionLimits);
  const auto inverseRoot = covariance::inverseSquareRoot(
      jointCovariance.view(), glsPolicy, reductionLimits);
  if (!require(marginal.hasValue() && marginal.value().at(0U, 0U) == 9.0 &&
                   inverseRoot.hasValue() && inverseRoot.value().rank == 2U,
               "installed covariance diagnostic APIs failed")) {
    return 1;
  }

  const auto jointDeterminant = covariance::determinant(
      jointCovariance.view(), glsPolicy, reductionLimits);
  const auto jointLogDeterminant = covariance::logAbsoluteDeterminant(
      jointCovariance.view(), glsPolicy, reductionLimits);
  if (!require(jointDeterminant.hasValue() && jointLogDeterminant.hasValue() &&
                   std::abs(jointDeterminant.value() - 27.0) < 1.0e-12 &&
                   std::abs(jointLogDeterminant.value() - std::log(27.0)) <
                       1.0e-12,
               "installed determinant diagnostic APIs failed")) {
    return 1;
  }

  Matrix leftMap(1U, 1U, 2.0);
  Matrix sourceCross(1U, 1U, 0.5);
  Matrix rightMap(1U, 1U, 3.0);
  const auto transformedCross = covariance::crossCovarianceFromMaps(
      leftMap.view(), sourceCross.view(), rightMap.view(), reductionLimits);
  if (!require(transformedCross.hasValue() &&
                   transformedCross.value().at(0U, 0U) == 3.0,
               "installed cross-covariance transformation API failed")) {
    return 1;
  }

  const Vector orderSample{std::array<Scalar, 4U>{1.0, 2.0, 4.0, 8.0}};
  constexpr Limits orderLimits{64U, 4096U, 0U};
  const auto installedQuantile = statistics::quantile(
      orderSample.view(), 0.25, QuantileRule::linear, orderLimits);
  const auto installedInverseQuantile = statistics::quantile(
      orderSample.view(), 0.25, QuantileRule::inverse_empirical, orderLimits);
  const auto installedLowerQuantile = statistics::quantile(
      orderSample.view(), 0.0, QuantileRule::linear, orderLimits);
  const auto installedUpperQuantile = statistics::quantile(
      orderSample.view(), 1.0, QuantileRule::linear, orderLimits);
  const auto installedMedian =
      statistics::median(orderSample.view(), orderLimits);
  const auto installedTrimmed =
      statistics::trimmedMean(orderSample.view(), 0.25, orderLimits);
  const auto installedWinsorized =
      statistics::winsorizedMean(orderSample.view(), 0.25, orderLimits);
  const Vector nominalOrderSample{std::array<Scalar, 4U>{1.0, 2.0, 3.0, 5.0}};
  const auto installedNominalMedian =
      statistics::median(nominalOrderSample.view(), orderLimits);
  const auto installedNominalTrimmed =
      statistics::trimmedMean(nominalOrderSample.view(), 0.25, orderLimits);
  const auto installedNominalWinsorized =
      statistics::winsorizedMean(nominalOrderSample.view(), 0.25, orderLimits);
  const auto installedGeometric = statistics::geometricMean(orderSample.view());
  const auto installedHarmonic = statistics::harmonicMean(orderSample.view());
  const auto installedMad =
      statistics::medianAbsoluteDeviation(orderSample.view(), 1.0, orderLimits);
  const auto installedIqr = statistics::interquartileRange(
      orderSample.view(), QuantileRule::linear, orderLimits);
  if (!require(
          installedQuantile.hasValue() && installedQuantile.value() == 1.75 &&
              installedInverseQuantile.hasValue() &&
              installedInverseQuantile.value() == 1.0 &&
              installedLowerQuantile.hasValue() &&
              installedLowerQuantile.value() == 1.0 &&
              installedUpperQuantile.hasValue() &&
              installedUpperQuantile.value() == 8.0 &&
              installedMedian.hasValue() && installedMedian.value() == 3.0 &&
              installedTrimmed.hasValue() && installedTrimmed.value() == 3.0 &&
              installedWinsorized.hasValue() &&
              installedWinsorized.value() == 3.0 &&
              installedNominalMedian.hasValue() &&
              installedNominalMedian.value() == 2.5 &&
              installedNominalTrimmed.hasValue() &&
              installedNominalTrimmed.value() == 2.5 &&
              installedNominalWinsorized.hasValue() &&
              installedNominalWinsorized.value() == 2.5 &&
              installedGeometric.hasValue() &&
              std::abs(installedGeometric.value() - std::sqrt(8.0)) < 1.0e-12 &&
              installedHarmonic.hasValue() &&
              std::abs(installedHarmonic.value() - 32.0 / 15.0) < 1.0e-12 &&
              installedMad.hasValue() && installedMad.value() == 1.5 &&
              installedIqr.hasValue() && installedIqr.value() == 3.25,
          "installed order-statistics API failed")) {
    return 1;
  }

  const Vector geometricMeanSample{std::array<Scalar, 2U>{1.0, 4.0}};
  const Vector harmonicMeanSample{std::array<Scalar, 2U>{1.0, 3.0}};
  const auto installedGeometricMean =
      statistics::geometricMean(geometricMeanSample.view());
  const auto installedHarmonicMean =
      statistics::harmonicMean(harmonicMeanSample.view());
  if (!require(installedGeometricMean.hasValue() &&
                   installedGeometricMean.value() == 2.0 &&
                   installedHarmonicMean.hasValue() &&
                   installedHarmonicMean.value() == 1.5,
               "installed geometric or harmonic mean API failed")) {
    return 1;
  }

  Matrix summaryRows(3U, 1U);
  summaryRows.at(0U, 0U) = 1.0;
  summaryRows.at(1U, 0U) = 2.0;
  summaryRows.at(2U, 0U) = 4.0;
  const SampleView summarySample{summaryRows.view(), {}, {}};
  const std::array<Scalar, 3U> summaryProbabilities{0.25, 0.5, 0.75};
  const statistics::WeightSpec noSummaryWeights{.rule = WeightRule::unweighted,
                                                .rowWeights = std::nullopt,
                                                .componentWeights =
                                                    std::nullopt,
                                                .frequencyCounts = {}};
  const auto installedSummary = statistics::descriptiveSummary(
      summarySample, noSummaryWeights,
      {.quantile_probabilities = summaryProbabilities,
       .variance_mode = statistics::VarianceMode::empirical},
      limits);
  if (!require(installedSummary.hasValue() &&
                   installedSummary.value().sum.at(0U) == 7.0 &&
                   installedSummary.value().range.at(0U) == 3.0 &&
                   std::abs(installedSummary.value().mean.at(0U) - 7.0 / 3.0) <
                       1.0e-12 &&
                   installedSummary.value().quantiles.at(0U, 1U) == 2.0,
               "installed weighted descriptive summary API failed")) {
    return 1;
  }

  using ApplyAffine =
      Result<Tensor> (*)(const Tensor&, ConstMatrixView, ConstVectorView,
                         std::span<const Extent>, Limits);
  using TransformMoments =
      Result<MomentEstimate> (*)(const MomentEstimate&, ConstMatrixView,
                                 ConstVectorView, const MomentRequest&, Limits);
  static_assert(std::is_same_v<decltype(&applyAffine), ApplyAffine>);
  static_assert(std::is_same_v<decltype(&transformMoments), TransformMoments>);
  constexpr Limits affineAnchorLimits{65536U, 16U * 1024U * 1024U, 64U};
  const std::array<Extent, 1U> affineShape{1U};
  const auto affineTensorShape = TensorShape::create(affineShape);
  if (!require(affineTensorShape.hasValue(), "installed affine shape failed")) {
    return 1;
  }
  const auto affineValue =
      Tensor::create(affineTensorShape.value(), 3.0, TensorLimits(1U));
  if (!require(affineValue.hasValue(), "installed affine tensor failed")) {
    return 1;
  }
  const Matrix affineGain(1U, 1U, 2.0);
  const Vector affineOffset(1U, 4.0);
  const auto affineMapped =
      applyAffine(affineValue.value(), affineGain.view(), affineOffset.view(),
                  affineShape, affineAnchorLimits);
  static_assert(std::is_same_v<decltype(affineMapped), const Result<Tensor>>);
  if (!require(affineMapped.hasValue() &&
                   affineMapped.value().data()[0U] == 10.0,
               "installed affine value anchor failed")) {
    return 1;
  }

  Matrix affineRows(3U, 1U);
  affineRows.at(0U, 0U) = -1.0;
  affineRows.at(1U, 0U) = 0.0;
  affineRows.at(2U, 0U) = 1.0;
  const SampleView affineSample{affineRows.view(), {}, {}};
  const statistics::MomentRequest affineRequest{
      .orders = 0x02U,
      .representation = statistics::MomentRepresentation::dense,
      .selected = {},
      .contraction = std::nullopt};
  const auto affineSource = statistics::estimateCentralMoments(
      affineSample, noSummaryWeights, statistics::CenterSpec{}, affineRequest,
      affineAnchorLimits);
  if (!require(affineSource.hasValue(), "installed affine source failed")) {
    return 1;
  }
  const auto affineMoments =
      transformMoments(affineSource.value(), affineGain.view(),
                       affineOffset.view(), affineRequest, affineAnchorLimits);
  static_assert(
      std::is_same_v<decltype(affineMoments), const Result<MomentEstimate>>);
  if (!require(
          affineMoments.hasValue() &&
              affineMoments.value().population_mean.has_value() &&
              affineMoments.value().population_mean->size() == 1U &&
              affineMoments.value().population_mean->at(0U) == 4.0 &&
              affineMoments.value().terms.view().size() == 1U &&
              affineMoments.value().terms.view()[0U].order == 2U &&
              affineMoments.value().terms.view()[0U].values.size() == 1U &&
              std::abs(affineMoments.value().terms.view()[0U].values.at(0U) -
                       8.0 / 3.0) < 1.0e-14,
          "installed affine mean or covariance anchor failed")) {
    return 1;
  }

  Matrix transformRows(3U, 2U);
  transformRows.at(0U, 0U) = 0.0;
  transformRows.at(0U, 1U) = 5.0;
  transformRows.at(1U, 0U) = 1.0;
  transformRows.at(1U, 1U) = 5.0;
  transformRows.at(2U, 0U) = 2.0;
  transformRows.at(2U, 1U) = 5.0;
  const std::array<Index, 1U> transformShape{2U};
  const SampleView transformSample{transformRows.view(), transformShape, {}};
  constexpr Limits transformLimits{65536U, 16U * 1024U * 1024U, 64U};
  const statistics::MomentRequest transformSourceRequest{
      .orders = 0x0eU,
      .representation = statistics::MomentRepresentation::dense,
      .selected = {},
      .contraction = std::nullopt};
  const auto transformSource = statistics::estimateCentralMoments(
      transformSample, noSummaryWeights, statistics::CenterSpec{},
      transformSourceRequest, transformLimits);
  static_assert(std::is_same_v<decltype(transformSource),
                               const Result<statistics::MomentEstimate>>);
  static_assert(!std::is_same_v<decltype(transformSource),
                                const Result<statistics::Estimate<Matrix>>>);
  using ComponentMoment = Result<Scalar> (MultivariateMoments::*)(Index) const;
  static_assert(
      std::is_same_v<decltype(&MultivariateMoments::componentSkewness),
                     ComponentMoment>);
  static_assert(
      std::is_same_v<decltype(&MultivariateMoments::componentKurtosis),
                     ComponentMoment>);
  static_assert(
      std::is_same_v<decltype(&MultivariateMoments::componentExcessKurtosis),
                     ComponentMoment>);
  if (!transformSource.hasValue()) {
    std::cerr << "math_consumer: source moment code="
              << static_cast<int>(transformSource.status().code()) << ", "
              << transformSource.status().message() << '\n';
  }
  if (!require(transformSource.hasValue() &&
                   transformSource.value().observation_shape.view().size() ==
                       1U &&
                   transformSource.value().observation_shape.view()[0U] == 2U &&
                   transformSource.value().terms.view().size() == 3U &&
                   transformSource.value().diagnostics.global.positive == 3U,
               "installed source moment estimate API failed")) {
    return 1;
  }
  const auto centralTerms = transformSource.value().terms.view();
  if (!require(centralTerms[0U].order == 2U && centralTerms[1U].order == 3U &&
                   centralTerms[2U].order == 4U &&
                   centralTerms[0U].layout ==
                       statistics::MomentRepresentation::dense &&
                   centralTerms[1U].layout ==
                       statistics::MomentRepresentation::dense &&
                   centralTerms[2U].layout ==
                       statistics::MomentRepresentation::dense,
               "installed central moment orders/layouts were not retained")) {
    return 1;
  }
  const std::array<Index, 1U> selectedCoordinate{0U};
  auto marginalRequest = transformSourceRequest;
  marginalRequest.orders = 0x0aU;
  const auto installedMarginal =
      statistics::marginalMoments(transformSource.value(), selectedCoordinate,
                                  marginalRequest, transformLimits);
  const std::array<Index, 4U> selectedFourthTuple{0U, 0U, 0U, 0U};
  const std::array<std::span<const Index>, 1U> selectedFourthTuples{
      std::span<const Index>{selectedFourthTuple}};
  const statistics::MomentRequest selectedFourthRequest{
      .orders = 0x08U,
      .representation = statistics::MomentRepresentation::selected,
      .selected = selectedFourthTuples,
      .contraction = std::nullopt};
  const auto installedStandardized = statistics::standardizedMoments(
      transformSource.value(), selectedFourthRequest, transformLimits);
  Matrix standardizedMap(1U, 2U);
  standardizedMap.at(0U, 0U) = 1.0;
  standardizedMap.at(0U, 1U) = 0.0;
  const statistics::MomentRequest projectedStandardizedRequest{
      .orders = 0x0aU,
      .representation = statistics::MomentRepresentation::contraction,
      .selected = {},
      .contraction = standardizedMap.view()};
  const auto installedProjectedStandardized = statistics::standardizedMoments(
      transformSource.value(), projectedStandardizedRequest, transformLimits);
  if (!require(
          installedMarginal.hasValue() && installedStandardized.hasValue() &&
              installedProjectedStandardized.hasValue() &&
              installedMarginal.value().observation_shape.view()[0U] == 1U &&
              std::abs(
                  installedMarginal.value().terms.view()[0U].values.at(0U) -
                  2.0 / 3.0) < 1.0e-12 &&
              std::abs(
                  installedStandardized.value().terms.view()[0U].values.at(0U) -
                  1.5) < 1.0e-12,
          "installed marginal/standardized moment APIs failed") ||
      !require(
          std::abs(
              installedProjectedStandardized.value().terms.view()[0U].values.at(
                  0U) -
              1.0) < 1.0e-12 &&
              std::abs(installedProjectedStandardized.value()
                           .terms.view()[1U]
                           .values.at(0U) -
                       1.5) < 1.0e-12,
          "installed projected standardization API failed")) {
    return 1;
  }

  Matrix populationRows(3U, 1U);
  populationRows.at(0U, 0U) = -1.0;
  populationRows.at(1U, 0U) = 0.0;
  populationRows.at(2U, 0U) = 1.0;
  const Matrix& immutablePopulationRows = populationRows;
  const SampleView populationSample{immutablePopulationRows.view(), {}, {}};
  const statistics::CenterSpec estimatedCenter{CenterRule::estimated,
                                               std::nullopt};
  const statistics::PopulationPolicy populationPolicy{
      statistics::VarianceMode::empirical, statistics::MissingMode::reject,
      Estimand::observed};
  const auto populationEstimate =
      statistics::covarianceMatrix(populationSample, estimatedCenter,
                                   populationPolicy, Limits{16U, 1024U, 0U});
  if (!require(populationEstimate.hasValue() &&
                   std::abs(populationEstimate.value().value.at(0U, 0U) -
                            2.0 / 3.0) < 1.0e-12,
               "installed population covariance API failed")) {
    return 1;
  }

  Matrix weightedRows(2U, 1U);
  weightedRows.at(0U, 0U) = 0.0;
  weightedRows.at(1U, 0U) = 3.0;
  const Vector rowWeights{std::array<Scalar, 2U>{1.0, 2.0}};
  const statistics::WeightSpec empiricalWeights{
      WeightRule::empirical, rowWeights.view(), std::nullopt, {}};
  const statistics::WeightSpec fixedWeights{
      WeightRule::fixed_iid, rowWeights.view(), std::nullopt, {}};
  const SampleView weightedSample{weightedRows.view(), {}, {}};
  const statistics::MomentRequest rawMomentRequest{
      .orders = 0x03U,
      .representation = statistics::MomentRepresentation::dense,
      .selected = {},
      .contraction = std::nullopt};
  const std::array<Index, 1U> rawShape{1U};
  const SampleView shapedWeightedSample{weightedRows.view(), rawShape, {}};
  const auto installedMoments =
      statistics::estimateRawMoments(shapedWeightedSample, empiricalWeights,
                                     rawMomentRequest, Limits{128U, 4096U, 0U});
  static_assert(std::is_same_v<decltype(installedMoments),
                               const Result<statistics::MomentEstimate>>);
  if (!require(installedMoments.hasValue(),
               "installed raw-moment estimator failed")) {
    return 1;
  }
  const auto& installedRaw = installedMoments.value();
  if (!require(
          installedRaw.observation_shape.view().size() == 1U &&
              installedRaw.observation_shape.view()[0U] == 1U &&
              installedRaw.terms.view().size() == 2U &&
              installedRaw.terms.view()[0U].order == 1U &&
              installedRaw.terms.view()[0U].values.size() == 1U &&
              std::abs(installedRaw.terms.view()[0U].values.at(0U) - 2.0) <
                  1.0e-12 &&
              installedRaw.terms.view()[1U].order == 2U &&
              std::abs(installedRaw.terms.view()[1U].values.at(0U) - 6.0) <
                  1.0e-12 &&
              installedRaw.diagnostics.global.positive == 2U,
          "installed raw-moment shape, terms, or support diagnostics failed")) {
    return 1;
  }
  Matrix cumulantRows(2U, 1U);
  cumulantRows.at(0U, 0U) = 3.0;
  cumulantRows.at(1U, 0U) = 5.0;
  const SampleView cumulantSample{cumulantRows.view(), {}, {}};
  const statistics::MomentRequest cumulantRequest{
      .orders = 0x0fU,
      .representation = statistics::MomentRepresentation::dense,
      .selected = {},
      .contraction = std::nullopt};
  const statistics::WeightSpec unweightedSpec{.rule = WeightRule::unweighted,
                                              .rowWeights = std::nullopt,
                                              .componentWeights = std::nullopt,
                                              .frequencyCounts = {}};
  const auto centralMoments = statistics::estimateCentralMoments(
      cumulantSample, unweightedSpec, statistics::CenterSpec{}, cumulantRequest,
      Limits{128U, 4096U, 0U});
  if (!require(centralMoments.hasValue(),
               "installed central-moment API failed")) {
    return 1;
  }
  Matrix shapedCentralRows(2U, 4U);
  for (Index column = 0U; column < 4U; ++column) {
    shapedCentralRows.at(0U, column) = static_cast<Scalar>(column);
    shapedCentralRows.at(1U, column) = static_cast<Scalar>(column + 2U);
  }
  const std::array<Index, 2U> shapedCentralShape{2U, 2U};
  const SampleView shapedCentralSample{
      shapedCentralRows.view(), shapedCentralShape, {}};
  const statistics::MomentRequest shapedCentralRequest{
      .orders = 0x0eU,
      .representation = statistics::MomentRepresentation::dense,
      .selected = {},
      .contraction = std::nullopt};
  const auto shapedCentral = statistics::estimateCentralMoments(
      shapedCentralSample, unweightedSpec, statistics::CenterSpec{},
      shapedCentralRequest, Limits{4096U, 1U << 20U, 0U});
  static_assert(std::is_same_v<decltype(shapedCentral),
                               const Result<statistics::MomentEstimate>>);
  static_assert(!std::is_same_v<decltype(shapedCentral),
                                const statistics::Estimate<Matrix>>);
  if (!require(shapedCentral.hasValue(), "shaped central estimation failed")) {
    return 1;
  }
  const auto& shapedEstimate = shapedCentral.value();
  const auto shapedTerms = shapedEstimate.terms.view();
  const auto outputShape = shapedEstimate.observation_shape.view();
  if (!require(outputShape.size() == 2U && outputShape[0U] == 2U &&
                   outputShape[1U] == 2U && shapedTerms.size() == 3U &&
                   shapedEstimate.diagnostics.weight ==
                       WeightRule::unweighted &&
                   shapedEstimate.diagnostics.center == CenterRule::estimated &&
                   shapedEstimate.diagnostics.global.input == 2U &&
                   shapedEstimate.diagnostics.global.valid == 2U &&
                   shapedEstimate.diagnostics.global.positive == 2U,
               "shaped central metadata failed")) {
    return 1;
  }
  for (Index term = 0U; term < 3U; ++term) {
    const Index order = term + 2U;
    const Index count = Index{1U} << (2U * order);
    const Scalar expected = order == 3U ? 0.0 : 1.0;
    if (!require(shapedTerms[term].order == order &&
                     shapedTerms[term].layout ==
                         statistics::MomentRepresentation::dense &&
                     shapedTerms[term].values.size() == count,
                 "shaped central term layout failed")) {
      return 1;
    }
    for (Index entry = 0U; entry < count; ++entry) {
      if (!require(std::abs(shapedTerms[term].values.at(entry) - expected) <
                       1.0e-12,
                   "shaped central term value failed")) {
        return 1;
      }
    }
  }
  SolvePolicy diagnosticPolicy{};
  diagnosticPolicy.iteration.max_iterations = 128U;
  const auto momentValidity = statistics::validateMoments(
      centralMoments.value(), diagnosticPolicy, Limits{4096U, 1U << 20U, 0U});
  Matrix mardiaRows(3U, 1U);
  mardiaRows.at(0U, 0U) = -1.0;
  mardiaRows.at(1U, 0U) = 0.0;
  mardiaRows.at(2U, 0U) = 2.0;
  const SampleView mardiaSample{mardiaRows.view(), {}, {}};
  const auto installedMardiaSkewness = statistics::mardiaSkewness(
      mardiaSample, diagnosticPolicy, Limits{4096U, 1U << 20U, 0U});
  const auto installedMardiaKurtosis = statistics::mardiaKurtosis(
      mardiaSample, diagnosticPolicy, Limits{4096U, 1U << 20U, 0U});
  if (!require(momentValidity.hasValue() && momentValidity.value().symmetric &&
                   momentValidity.value().second_psd &&
                   momentValidity.value().degree_two_moment_gram_psd &&
                   !momentValidity.value().sufficient_for_model &&
                   installedMardiaSkewness.hasValue() &&
                   std::abs(installedMardiaSkewness.value() - 50.0 / 343.0) <
                       1.0e-12 &&
                   installedMardiaKurtosis.hasValue() &&
                   std::abs(installedMardiaKurtosis.value() - 1.5) < 1.0e-12,
               "installed moment diagnostics API failed")) {
    return 1;
  }
  const auto installedCumulants = statistics::centralMomentsToCumulants(
      centralMoments.value(), cumulantRequest, Limits{128U, 4096U, 0U});
  if (!require(
          installedCumulants.hasValue() &&
              installedCumulants.value().terms.view().size() == 4U &&
              std::abs(
                  installedCumulants.value().terms.view()[0U].values.at(0U) -
                  4.0) < 1.0e-12 &&
              std::abs(
                  installedCumulants.value().terms.view()[3U].values.at(0U) +
                  2.0) < 1.0e-12,
          "installed cumulant conversion failed")) {
    return 1;
  }
  const auto recoveredCentralMoments = statistics::cumulantsToCentralMoments(
      installedCumulants.value(), cumulantRequest, Limits{128U, 4096U, 0U});
  if (!require(
          recoveredCentralMoments.hasValue() &&
              std::abs(
                  recoveredCentralMoments.value().terms.view()[0U].values.at(
                      0U)) < 1.0e-12 &&
              std::abs(
                  recoveredCentralMoments.value().terms.view()[3U].values.at(
                      0U) -
                  1.0) < 1.0e-12,
          "installed inverse cumulant conversion failed")) {
    return 1;
  }
  const auto weightedAverage = statistics::weightedMean(
      weightedSample, empiricalWeights, Limits{16U, 1024U, 0U});
  const auto weightedSpread = statistics::weightedEmpiricalCovariance(
      weightedSample, empiricalWeights, Limits{16U, 1024U, 0U});
  const auto unbiasedSpread = statistics::unbiasedFixedWeightedCovariance(
      weightedSample, fixedWeights, Limits{16U, 1024U, 0U});
  const auto meanSpread = statistics::weightedMeanCovariance(
      weightedSample, fixedWeights, Limits{16U, 1024U, 0U});
  Matrix thirdMomentRows(3U, 1U);
  thirdMomentRows.at(0U, 0U) = 0.0;
  thirdMomentRows.at(1U, 0U) = 0.0;
  thirdMomentRows.at(2U, 0U) = 3.0;
  const Vector thirdMomentWeights{std::array<Scalar, 3U>{1.0, 1.0, 1.0}};
  const statistics::WeightSpec fixedThirdMomentWeights{
      WeightRule::fixed_iid, thirdMomentWeights.view(), std::nullopt, {}};
  const SampleView thirdMomentSample{thirdMomentRows.view(), {}, {}};
  const statistics::MomentRequest thirdMomentRequest{
      .orders = 0x04U,
      .representation = statistics::MomentRepresentation::dense,
      .selected = {},
      .contraction = std::nullopt};
  const auto unbiasedThirdMoment = statistics::unbiasedFixedWeightedThirdMoment(
      thirdMomentSample, fixedThirdMomentWeights, thirdMomentRequest,
      Limits{64U, 4096U, 0U});
  const std::array<std::uint64_t, 2U> frequencyCounts{1U, 2U};
  const auto frequencySpread = statistics::frequencyWeightedCovariance(
      weightedSample, frequencyCounts, statistics::VarianceMode::iid_sample,
      Limits{16U, 1024U, 0U});
  Matrix knownVariances(2U, 1U);
  knownVariances.at(0U, 0U) = 1.0;
  knownVariances.at(1U, 0U) = 3.0;
  const auto precisionAverage = statistics::precisionWeightedMean(
      weightedSample, knownVariances.view(), Limits{16U, 1024U, 0U});
  Matrix heterogeneousRows(2U, 2U);
  heterogeneousRows.at(0U, 0U) = 1.0;
  heterogeneousRows.at(1U, 0U) = 3.0;
  heterogeneousRows.at(0U, 1U) = 2.0;
  heterogeneousRows.at(1U, 1U) = 6.0;
  const std::array<Index, 1U> heterogeneousShape{2U};
  const SampleView heterogeneousSample{
      heterogeneousRows.view(), heterogeneousShape, {}};
  const Scalar tinyVariance = std::numeric_limits<Scalar>::min() / 8.0;
  Matrix heterogeneousVariances(2U, 2U);
  heterogeneousVariances.at(0U, 0U) = tinyVariance;
  heterogeneousVariances.at(1U, 0U) = tinyVariance;
  heterogeneousVariances.at(0U, 1U) = 3.0;
  heterogeneousVariances.at(1U, 1U) = 1.0;
  const auto heterogeneousPrecision = statistics::precisionWeightedMean(
      heterogeneousSample, heterogeneousVariances.view(),
      Limits{16U, 1024U, 0U});
  if (!require(
          installedMoments.hasValue() &&
              installedMoments.value().observation_shape.view().size() == 1U &&
              installedMoments.value().observation_shape.view()[0U] == 1U &&
              installedMoments.value().diagnostics.global.positive == 2U &&
              installedMoments.value().terms.view().size() == 2U &&
              std::abs(installedMoments.value().terms.view()[0].values.at(0U) -
                       2.0) < 1.0e-12 &&
              std::abs(installedMoments.value().terms.view()[1].values.at(0U) -
                       6.0) < 1.0e-12 &&
              weightedAverage.hasValue() && weightedSpread.hasValue() &&
              unbiasedSpread.hasValue() && meanSpread.hasValue() &&
              unbiasedThirdMoment.hasValue() &&
              std::abs(
                  unbiasedThirdMoment.value().terms.view()[0U].values.at(0U) -
                  9.0) < 1.0e-12 &&
              frequencySpread.hasValue() && precisionAverage.hasValue() &&
              weightedAverage.value().value.at(0U) == 2.0 &&
              weightedSpread.value().value.at(0U, 0U) == 2.0 &&
              std::abs(unbiasedSpread.value().value.at(0U, 0U) - 4.5) <
                  1.0e-12 &&
              std::abs(meanSpread.value().value.at(0U, 0U) - 2.5) < 1.0e-12 &&
              std::abs(frequencySpread.value().value.at(0U, 0U) - 3.0) <
                  1.0e-12 &&
              frequencySpread.value().diagnostics.global.frequency_mass == 3U &&
              std::abs(precisionAverage.value().value.at(0U) - 0.75) <
                  1.0e-12 &&
              precisionAverage.value().error_covariance.has_value() &&
              std::abs(precisionAverage.value().error_covariance->at(0U, 0U) -
                       0.75) < 1.0e-12 &&
              heterogeneousPrecision.hasValue() &&
              std::abs(heterogeneousPrecision.value().value.at(0U) - 2.0) <
                  1.0e-12 &&
              std::abs(heterogeneousPrecision.value().value.at(1U) - 5.0) <
                  1.0e-12 &&
              heterogeneousPrecision.value().error_covariance.has_value() &&
              std::abs(
                  heterogeneousPrecision.value().error_covariance->at(0U, 0U) /
                      tinyVariance -
                  0.5) < 1.0e-12 &&
              std::abs(
                  heterogeneousPrecision.value().error_covariance->at(1U, 1U) -
                  0.75) < 1.0e-12,
          "installed weighted-population APIs failed")) {
    return 1;
  }

  Matrix averageMap(1U, 2U);
  averageMap.at(0U, 0U) = 0.5;
  averageMap.at(0U, 1U) = 0.5;
  Matrix meanJointCovariance(2U, 2U);
  meanJointCovariance.at(0U, 0U) = 0.29;
  meanJointCovariance.at(0U, 1U) = 0.25;
  meanJointCovariance.at(1U, 0U) = 0.25;
  meanJointCovariance.at(1U, 1U) = 0.29;
  const auto mappedCovariance = statistics::linearEstimateCovariance(
      averageMap.view(), meanJointCovariance.view(), Limits{64U, 4096U, 0U});
  if (!require(mappedCovariance.hasValue() &&
                   std::abs(mappedCovariance.value().at(0U, 0U) - 0.27) <
                       1.0e-12,
               "installed linear estimate covariance API failed")) {
    return 1;
  }

  Matrix covarianceInput(3U, 3U, 4.0);
  covarianceInput.at(0U, 1U) = 2.0;
  covarianceInput.at(1U, 0U) = 2.0;
  covarianceInput.at(0U, 2U) = 2.0;
  covarianceInput.at(2U, 0U) = 2.0;
  covarianceInput.at(1U, 2U) = 2.0;
  covarianceInput.at(2U, 1U) = 2.0;
  SolvePolicy correlationPolicy{};
  correlationPolicy.iteration.max_iterations = 64U;
  correlationPolicy.rank = RankPolicy::supported_subspace;
  const auto installedCorrelation = statistics::correlationMatrix(
      covarianceInput.view(), correlationPolicy, Limits{4096U, 262144U, 0U});
  const std::array<Index, 2U> selectedCoordinates{0U, 1U};
  const std::array<Index, 1U> conditionedCoordinate{2U};
  const auto installedPartial = statistics::partialCorrelation(
      covarianceInput.view(), selectedCoordinates, conditionedCoordinate,
      correlationPolicy, Limits{4096U, 262144U, 0U});
  if (!require(installedCorrelation.hasValue() && installedPartial.hasValue() &&
                   std::abs(installedCorrelation.value().covariance.at(0U, 1U) -
                            0.5) < 1.0e-12 &&
                   std::abs(installedPartial.value().covariance.at(0U, 1U) -
                            1.0 / 3.0) < 1.0e-12,
               "installed correlation APIs failed")) {
    return 1;
  }

  Matrix scoreRows(3U, 1U);
  scoreRows.at(0U, 0U) = 1.0;
  scoreRows.at(1U, 0U) = 0.0;
  scoreRows.at(2U, 0U) = -1.0;
  const SampleView scoreSample{
      .rows = scoreRows.view(), .observation_shape = {}, .valid = {}};
  const auto longRun = statistics::neweyWest(
      scoreSample, 1U, CenterRule::estimated, Limits{4096U, 262144U, 0U});
  if (!require(longRun.hasValue() &&
                   std::abs(longRun.value().covariance.at(0U, 0U) - 2.0 / 3.0) <
                       1.0e-12,
               "installed C101 Newey-West API failed")) {
    return 1;
  }

  const std::array<signal::Complex, 3U> fourierInput{signal::Complex{1.0, 0.0},
                                                     signal::Complex{2.0, 0.0},
                                                     signal::Complex{3.0, 0.0}};
  const auto fourier = signal::fft(fourierInput, Limits{64U, 4096U, 0U});
  if (!require(fourier.hasValue() &&
                   std::abs(fourier.value().view()[0U] -
                            signal::Complex{6.0, 0.0}) < 1.0e-12,
               "installed C049 Fourier API failed")) {
    return 1;
  }

  const Vector spectralInput{std::array<Scalar, 4U>{1.0, 0.0, -1.0, 0.0}};
  const Vector spectralWindow(4U, 1.0);
  const auto spectrum = signal::periodogram(
      spectralInput.view(), 4.0, spectralWindow.view(),
      signal::SpectrumSide::one, signal::Detrend::none, Limits{64U, 4096U, 0U});
  if (!require(spectrum.hasValue() && spectrum.value().power.size() == 3U &&
                   std::abs(spectrum.value().power.at(1U) - 0.5) < 1.0e-12,
               "installed C050 periodogram API failed")) {
    return 1;
  }

  const signal::WelchSpec installedWelch{.window = spectralWindow.view(),
                                         .segment = 4U,
                                         .overlap = 0U,
                                         .transform = 4U,
                                         .side = signal::SpectrumSide::one,
                                         .detrend = signal::Detrend::none};
  const Vector spectralPulse{std::array<Scalar, 4U>{1.0, 0.0, 0.0, 0.0}};
  const auto cross = signal::crossSpectrum(
      spectralPulse.view(), spectralPulse.view(), 4.0, installedWelch,
      Limits{.elements = 128U, .bytes = 8192U, .evaluations = 0U});
  if (!require(cross.hasValue(), "installed C051 cross-spectrum API failed")) {
    return 1;
  }
  const auto spectralCoherence = signal::coherence(
      cross.value(),
      Limits{.elements = 64U, .bytes = 4096U, .evaluations = 0U});
  if (!require(spectralCoherence.hasValue() &&
                   std::abs(cross.value().cross.view()[1U].real() - 0.125) <
                       1.0e-12 &&
                   std::abs(spectralCoherence.value().at(1U) - 1.0) < 1.0e-12,
               "installed C051 coherence API failed")) {
    return 1;
  }

  constexpr Limits filterDesignLimits{
      .elements = 128U, .bytes = 8192U, .evaluations = 0U};
  const auto installedWindow = signal::windowCoefficients(
      3U, signal::WindowKind::hann, signal::WindowConvention::symmetric,
      filterDesignLimits);
  const Vector filterWindow{std::array<Scalar, 3U>{1.0, 1.0, 1.0}};
  const auto installedFir = signal::designWindowedFIR(
      3U,
      signal::BandSpec{
          .kind = signal::BandKind::low, .low = 0.25, .high = std::nullopt},
      filterWindow.view(), filterDesignLimits);
  if (!require(installedWindow.hasValue() && installedFir.hasValue() &&
                   installedWindow.value().size() == 3U &&
                   installedWindow.value().at(1U) == 1.0 &&
                   std::abs((installedFir.value().at(0U) +
                             installedFir.value().at(1U) +
                             installedFir.value().at(2U)) -
                            1.0) < 1.0e-12,
               "installed C118 window/FIR API failed")) {
    return 1;
  }
  signal::CrossSpectrum installedCross{};
  installedCross.frequencies = Vector{std::array<Scalar, 1U>{0.25}};
  installedCross.xx = Vector{std::array<Scalar, 1U>{2.0}};
  installedCross.yy = Vector{std::array<Scalar, 1U>{3.0}};
  const std::array<signal::Complex, 1U> crossValue{signal::Complex{0.0, -4.0}};
  auto installedCrossValues = Array<Complex>::copy(
      std::span<const Complex>{crossValue}, filterDesignLimits);
  if (!require(installedCrossValues.hasValue(),
               "installed C118 cross-spectrum fixture setup failed")) {
    return 1;
  }
  installedCross.cross = std::move(installedCrossValues).value();
  const auto installedTransfer =
      signal::estimateTransfer(installedCross, filterDesignLimits);
  if (!require(installedTransfer.hasValue() &&
                   std::abs(installedTransfer.value().angular_frequency.at(0U) -
                            (std::numbers::pi_v<Scalar> / 2.0)) < 1.0e-12 &&
                   installedTransfer.value().response.view()[0U].real() ==
                       0.0 &&
                   installedTransfer.value().response.view()[0U].imag() == -2.0,
               "installed C118 transfer API failed")) {
    return 1;
  }

  const Vector frameSamples{std::array<Scalar, 5U>{1.0, 2.0, 3.0, 4.0, 5.0}};
  const Vector frameWindow{std::array<Scalar, 3U>{1.0, 2.0, 1.0}};
  const auto frames = signal::stft(
      frameSamples.view(),
      signal::FrameSpec{frameWindow.view(), 2U, 4U, signal::Extension::zero},
      Limits{.elements = 128U, .bytes = 8192U, .evaluations = 0U});
  if (!require(frames.hasValue() && frames.value().frames.rows == 3U &&
                   frames.value().frames.columns == 4U &&
                   std::abs(frames.value().frames.values.view()[0U].real() -
                            8.0) < 1.0e-12,
               "installed C083 STFT API failed")) {
    return 1;
  }
  const auto frameReconstruction = signal::istft(
      frames.value(),
      Limits{.elements = 128U, .bytes = 8192U, .evaluations = 0U});
  if (!require(frameReconstruction.hasValue() &&
                   frameReconstruction.value().size() == frameSamples.size() &&
                   std::abs(frameReconstruction.value().at(4U) - 5.0) < 1.0e-12,
               "installed C083 inverse STFT API failed")) {
    return 1;
  }

  const Vector waveletSamples{std::array<Scalar, 2U>{1.0, 1.0}};
  const auto waveletBands =
      signal::dwt(waveletSamples.view(),
                  signal::WaveletSpec{.kind = signal::WaveletKind::haar,
                                      .extension = signal::Extension::periodic,
                                      .levels = 1U},
                  Limits{.elements = 16U, .bytes = 4096U, .evaluations = 0U});
  if (!require(waveletBands.hasValue() &&
                   std::abs(waveletBands.value().approximation.at(0U) -
                            std::numbers::sqrt2) < 1.0e-12 &&
                   std::abs(waveletBands.value().details.view()[0U].at(0U)) <
                       1.0e-12,
               "installed C084 discrete wavelet API failed")) {
    return 1;
  }
  const auto waveletReconstruction =
      signal::idwt(waveletBands.value(),
                   Limits{.elements = 16U, .bytes = 4096U, .evaluations = 0U});
  if (!require(
          waveletReconstruction.hasValue() &&
              waveletReconstruction.value().size() == waveletSamples.size() &&
              std::abs(waveletReconstruction.value().at(1U) - 1.0) < 1.0e-12,
          "installed C084 inverse wavelet API failed")) {
    return 1;
  }

  const Vector convolutionInput{std::array<Scalar, 2U>{1.0, 2.0}};
  const Vector convolutionKernel{std::array<Scalar, 2U>{3.0, 4.0}};
  constexpr Limits convolutionLimits{128U, 8192U, 0U};
  const auto convolution =
      signal::convolve(convolutionInput.view(), convolutionKernel.view(),
                       signal::ConvolutionMode::full, convolutionLimits);
  if (!require(convolution.hasValue() && convolution.value().size() == 3U &&
                   convolution.value().at(0U) == 3.0 &&
                   convolution.value().at(1U) == 10.0 &&
                   convolution.value().at(2U) == 8.0,
               "installed C053 convolution API failed")) {
    return 1;
  }
  const auto correlation =
      signal::correlate(convolutionInput.view(), convolutionKernel.view(),
                        signal::ConvolutionMode::full, convolutionLimits);
  if (!require(correlation.hasValue() &&
                   correlation.value().values().size() == 3U &&
                   correlation.value().values().at(0U) == 4.0 &&
                   correlation.value().values().at(1U) == 11.0 &&
                   correlation.value().values().at(2U) == 6.0 &&
                   correlation.value().lags()[0U] == -1 &&
                   correlation.value().lags()[1U] == 0 &&
                   correlation.value().lags()[2U] == 1 &&
                   correlation.value().counts()[0U] == 1U &&
                   correlation.value().counts()[1U] == 2U &&
                   correlation.value().counts()[2U] == 1U,
               "installed C053 correlation API failed")) {
    return 1;
  }

  std::cout << "VirtualSensorMath " << version::string << " consumer passed\n";
  {
    using namespace vss::math::covariance;
    using CertificateFunction = Result<TaylorRemainderCertificate> (*)(
        const TaylorRemainderInput&, Limits);
    static_assert(
        std::is_same_v<decltype(&certifyTaylorRemainder), CertificateFunction>);
    const Vector center{1U, 0.0};
    const Vector derivative{1U, 6.0};
    const Vector sigma{1U, 1.0};
    const TaylorRemainderInput input{
        .input_center = center.view(),
        .support_radius = 1.0,
        .third_derivative_bounds = derivative.view(),
        .polynomial_standard_deviations = sigma.view(),
        .exterior_remainder_l2 = std::nullopt,
        .intervals = {}};
    const auto certificate =
        certifyTaylorRemainder(input, Limits{4096U, 1048576U, 0U});
    if (!require(certificate.hasValue() &&
                     certificate.value().covariance_absolute_error.at(0U, 0U) ==
                         3.0,
                 "installed Taylor certificate failed")) {
      return 1;
    }
  }
  return 0;
}
