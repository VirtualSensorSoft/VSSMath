#include "Test.hpp"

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
#include <stdexcept>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Interpolation.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/covariance/Covariance.hpp>
#include <vss/math/covariance/PropagationResult.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/signal/Filtering.hpp>
#include <vss/math/signal/Fourier.hpp>
#include <vss/math/signal/Resampling.hpp>
#include <vss/math/signal/Series.hpp>
#include <vss/math/signal/Spectral.hpp>
#include <vss/math/signal/Timing.hpp>

using namespace vss::math;
using namespace vss::math::signal;

namespace {

constexpr Limits ample{.elements = 100'000U,
                       .bytes = std::size_t{8U} * 1024U * 1024U,
                       .evaluations = 10'000U};

void close(Scalar actual, Scalar expected, Scalar tolerance = 1.0e-12) {
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << "expected " << expected << ", got " << actual << '\n';
    VSS_CHECK(false);
  }
}

template <class T> void fails(const T& result, ErrorCode expected) {
  VSS_CHECK(!result.hasValue());
  VSS_CHECK(result.status().code() == expected);
}

SolvePolicy solvePolicy() {
  SolvePolicy policy{};
  policy.iteration.abs = 1.0e-12;
  policy.iteration.rel = 1.0e-10;
  policy.iteration.max_iterations = 64U;
  policy.iteration.max_evaluations = 10'000U;
  policy.rank_rel = 1.0e-12;
  policy.rank = RankPolicy::minimum_norm;
  return policy;
}

} // namespace

void interpolationDifferentialMatchesMidpointContract() {
  const Vector times{std::array<Scalar, 2U>{0.0, 2.0}};
  Matrix rows(2U, 1U);
  rows.at(0U, 0U) = 0.0;
  rows.at(1U, 0U) = 4.0;
  const Vector targets{std::array<Scalar, 1U>{1.0}};
  const SeriesView series{times.view(), rows.view()};
  constexpr Limits limits{.elements = 128U, .bytes = 4096U, .evaluations = 0U};

  const auto result = interpolateTimeDifferential(series, targets.view(),
                                                  InterpolateSpec{}, limits);
  VSS_CHECK(result);
  VSS_CHECK(result.value().value.size() == 1U);
  VSS_CHECK(result.value().jacobian.rows() == 1U);
  VSS_CHECK(result.value().jacobian.columns() == 5U);
  VSS_CHECK(!result.value().hessian.has_value());
  VSS_CHECK(std::abs(result.value().value.at(0U) - 2.0) <= 1.0e-12);
  const std::array<Scalar, 5U> expected{0.5, 0.5, -1.0, -1.0, 2.0};
  for (Index column = 0U; column < expected.size(); ++column) {
    VSS_CHECK(std::abs(result.value().jacobian.at(0U, column) -
                       expected.at(column)) <= 1.0e-12);
  }
}

void interpolationDifferentialHandlesBranchesAndChannelLayout() {
  const Vector times{std::array<Scalar, 2U>{0.0, 2.0}};
  Matrix rows(2U, 2U);
  rows.at(0U, 0U) = 0.0;
  rows.at(1U, 0U) = 4.0;
  rows.at(0U, 1U) = 10.0;
  rows.at(1U, 1U) = 6.0;
  const SeriesView series{times.view(), rows.view()};
  const Vector targets{std::array<Scalar, 2U>{1.5, 0.5}};
  const auto multi = interpolateTimeDifferential(series, targets.view(),
                                                 InterpolateSpec{}, ample);
  VSS_CHECK(multi);
  if (!multi) {
    return;
  }
  VSS_CHECK(multi.value().value.size() == 4U);
  VSS_CHECK(multi.value().jacobian.rows() == 4U);
  VSS_CHECK(multi.value().jacobian.columns() == 8U);
  VSS_CHECK(!multi.value().hessian.has_value());
  close(multi.value().value.at(0U), 3.0);
  close(multi.value().value.at(1U), 7.0);
  close(multi.value().value.at(2U), 1.0);
  close(multi.value().value.at(3U), 9.0);
  for (Index row = 0U; row < 4U; ++row) {
    close(multi.value().jacobian.at(row, 4U) +
              multi.value().jacobian.at(row, 5U) +
              multi.value().jacobian.at(row, 6U) +
              multi.value().jacobian.at(row, 7U),
          0.0);
  }
  const Scalar step = 1.0e-5;
  const auto evaluateOne = [&](Scalar t0, Scalar t1, Scalar target) {
    const Vector perturbedTimes{std::array<Scalar, 2U>{t0, t1}};
    const Vector oneTarget(1U, target);
    return interpolateTimeDifferential(
        SeriesView{perturbedTimes.view(), rows.view()}, oneTarget.view(),
        InterpolateSpec{}, ample);
  };
  const auto sourceZeroPlus = evaluateOne(step, 2.0, 1.0);
  const auto sourceZeroMinus = evaluateOne(-step, 2.0, 1.0);
  const auto sourceOnePlus = evaluateOne(0.0, 2.0 + step, 1.0);
  const auto sourceOneMinus = evaluateOne(0.0, 2.0 - step, 1.0);
  const auto targetPlus = evaluateOne(0.0, 2.0, 1.0 + step);
  const auto targetMinus = evaluateOne(0.0, 2.0, 1.0 - step);
  const auto centered = evaluateOne(0.0, 2.0, 1.0);
  VSS_CHECK(sourceZeroPlus && sourceZeroMinus && sourceOnePlus &&
            sourceOneMinus && targetPlus && targetMinus && centered);
  if (sourceZeroPlus && sourceZeroMinus && sourceOnePlus && sourceOneMinus &&
      targetPlus && targetMinus && centered) {
    const auto derivative = [&](const auto& plus, const auto& minus) {
      return (plus.value().value.at(0U) - minus.value().value.at(0U)) /
             (2.0 * step);
    };
    close(derivative(sourceZeroPlus, sourceZeroMinus),
          centered.value().jacobian.at(0U, 4U), 1.0e-7);
    close(derivative(sourceOnePlus, sourceOneMinus),
          centered.value().jacobian.at(0U, 5U), 1.0e-7);
    close(derivative(targetPlus, targetMinus),
          centered.value().jacobian.at(0U, 6U), 1.0e-7);
  }

  const Vector exterior(1U, 3.0);
  const auto held = interpolateTimeDifferential(
      series, exterior.view(),
      InterpolateSpec{Extrapolation::hold, std::nullopt}, ample);
  VSS_CHECK(held);
  if (held) {
    close(held.value().value.at(0U), 4.0);
    close(held.value().jacobian.at(0U, 2U), 1.0);
    close(held.value().jacobian.at(0U, 6U), 0.0);
  }
  Matrix scalarRows(2U, 1U);
  scalarRows.at(0U, 0U) = 0.0;
  scalarRows.at(1U, 0U) = 4.0;
  const auto extended = interpolateTimeDifferential(
      SeriesView{times.view(), scalarRows.view()}, exterior.view(),
      InterpolateSpec{Extrapolation::linear, std::nullopt}, ample);
  VSS_CHECK(extended);
  if (extended) {
    close(extended.value().value.at(0U), 6.0);
    close(extended.value().jacobian.at(0U, 4U), 2.0);
  }

  const std::array<std::uint8_t, 2U> missing{1U, 0U};
  const SeriesView masked{times.view(), rows.view(), missing};
  const Vector midpoint(1U, 1.0);
  fails(interpolateTimeDifferential(masked, midpoint.view(), InterpolateSpec{},
                                    ample),
        ErrorCode::InvalidDomain);
  fails(interpolateTimeDifferential(series, midpoint.view(),
                                    InterpolateSpec{Extrapolation::reject, 2.0},
                                    ample),
        ErrorCode::InvalidDomain);
  fails(interpolateTimeDifferential(series, Vector(1U, 0.0).view(),
                                    InterpolateSpec{}, ample),
        ErrorCode::InvalidDomain);
}

void deconvolutionUsesSquareRootRegularizedLeastSquares() {
  const auto twice = [](ConstVectorView x) {
    return Result<Vector>::success(Vector(1U, 2.0 * x.at(0U)));
  };
  const auto identity = [](ConstVectorView x) {
    return Result<Vector>::success(Vector(1U, x.at(0U)));
  };
  const LinearMap h{1U, 1U, twice, twice};
  const LinearMap l{1U, 1U, identity, identity};
  const Vector observed(1U, 6.0);
  const auto scalar =
      tikhonovDeconvolve(h, observed.view(), l, 2.0, solvePolicy(), ample);
  VSS_CHECK(scalar);
  if (scalar) {
    close(scalar.value().at(0U), 2.0);
  }
  fails(tikhonovDeconvolve(h, observed.view(), l, -1.0, solvePolicy(), ample),
        ErrorCode::InvalidDomain);

  Index actions = 0U;
  const LinearMap rectangular{
      1U, 2U,
      [&](ConstVectorView x) {
        ++actions;
        return Result<Vector>::success(Vector(1U, x.at(0U) + 2.0 * x.at(1U)));
      },
      [](ConstVectorView) -> Result<Vector> {
        throw std::runtime_error("transpose must not be used");
      }};
  const Vector rhs(1U, 6.0);
  auto permissive = solvePolicy();
  permissive.rank = RankPolicy::minimum_norm;
  const LinearMap unusedPenalty{7U, 99U, {}, {}};
  const auto minimum = tikhonovDeconvolve(
      rectangular, rhs.view(), unusedPenalty, 0.0, permissive, ample);
  VSS_CHECK(minimum);
  if (minimum) {
    close(minimum.value().at(0U), 1.2);
    close(minimum.value().at(1U), 2.4);
  }
  VSS_CHECK(actions == 2U);
  actions = 0U;
  const Limits noCallbacks{
      .elements = 1000U, .bytes = 8000U, .evaluations = 1U};
  fails(tikhonovDeconvolve(rectangular, rhs.view(), unusedPenalty, 0.0,
                           permissive, noCallbacks),
        ErrorCode::ResourceLimit);
  VSS_CHECK(actions == 0U);

  const LinearMap rankZero{
      1U,
      2U,
      [](ConstVectorView) { return Result<Vector>::success(Vector(1U, 0.0)); },
      {}};
  auto rejecting = solvePolicy();
  rejecting.rank = RankPolicy::reject;
  fails(tikhonovDeconvolve(rankZero, rhs.view(), unusedPenalty, 0.0, rejecting,
                           ample),
        ErrorCode::RankDeficient);

  const LinearMap throwing{1U,
                           2U,
                           [](ConstVectorView) -> Result<Vector> {
                             throw std::runtime_error("callback");
                           },
                           {}};
  fails(tikhonovDeconvolve(throwing, rhs.view(), unusedPenalty, 0.0, permissive,
                           ample),
        ErrorCode::CallbackFailure);
}

void deconvolutionPreservesDiagonalResponseCoordinates() {
  const LinearMap response{
      2U,
      2U,
      [](ConstVectorView x) {
        return Result<Vector>::success(
            Vector(std::array<Scalar, 2U>{2.0 * x.at(0U), x.at(1U)}));
      },
      {}};
  const LinearMap identity{2U,
                           2U,
                           [](ConstVectorView x) {
                             return Result<Vector>::success(Vector(
                                 std::array<Scalar, 2U>{x.at(0U), x.at(1U)}));
                           },
                           {}};
  const Vector observed(std::array<Scalar, 2U>{2.5, 4.0});
  const auto estimate = tikhonovDeconvolve(response, observed.view(), identity,
                                           1.0, solvePolicy(), ample);
  VSS_CHECK(estimate);
  if (estimate) {
    VSS_CHECK(estimate.value().size() == 2U);
    close(estimate.value().at(0U), 1.0);
    close(estimate.value().at(1U), 2.0);
  }
}

void lombScargleHandlesIrregularWeightedAndTrendCases() {
  const Vector times{std::array<Scalar, 5U>{0.0, 1.0, 2.0, 3.0, 8.0}};
  const Vector frequencies(1U, 0.25);
  const WeightSpec unit{WeightRule::unweighted, std::nullopt, std::nullopt, {}};
  Matrix constant(5U, 1U, 2.0);
  const auto flat =
      lombScargle(SeriesView{times.view(), constant.view()}, frequencies.view(),
                  PeriodogramSpec{unit, Detrend::constant, false}, ample);
  VSS_CHECK(flat);
  if (flat) {
    close(flat.value().power.at(0U), 0.0);
    VSS_CHECK(flat.value().step == 0.0 && flat.value().gain == 1.0);
    VSS_CHECK(!flat.value().bandwidth.has_value());
  }
  fails(lombScargle(SeriesView{times.view(), constant.view()},
                    Vector(1U, 0.0).view(),
                    PeriodogramSpec{unit, Detrend::constant, false}, ample),
        ErrorCode::InvalidDomain);

  Matrix harmonic(5U, 1U);
  const std::array<Scalar, 5U> harmonicValues{8.0, 5.0, 2.0, 5.0, 8.0};
  for (Index i = 0U; i < harmonicValues.size(); ++i) {
    harmonic.at(i, 0U) = harmonicValues.at(i);
  }
  const Vector weights{std::array<Scalar, 5U>{1.0, 2.0, 3.0, 4.0, 5.0}};
  const WeightSpec weighted{
      WeightRule::empirical, weights.view(), std::nullopt, {}};
  const auto peak =
      lombScargle(SeriesView{times.view(), harmonic.view()}, frequencies.view(),
                  PeriodogramSpec{weighted, Detrend::constant, false}, ample);
  VSS_CHECK(peak);
  if (peak) {
    close(peak.value().power.at(0U), 1.0, 1.0e-10);
  }

  Matrix trend(5U, 1U);
  const std::array<Scalar, 5U> trendValues{8.0, 7.0, 6.0, 11.0, 24.0};
  for (Index i = 0U; i < trendValues.size(); ++i) {
    trend.at(i, 0U) = trendValues.at(i);
  }
  const auto withTrend =
      lombScargle(SeriesView{times.view(), trend.view()}, frequencies.view(),
                  PeriodogramSpec{unit, Detrend::linear, false}, ample);
  VSS_CHECK(withTrend);
  if (withTrend) {
    close(withTrend.value().power.at(0U), 1.0, 1.0e-10);
  }

  fails(lombScargle(SeriesView{times.view(), harmonic.view()},
                    frequencies.view(),
                    PeriodogramSpec{unit, Detrend::constant, true}, ample),
        ErrorCode::InvalidDomain);

  const Vector shiftedTimes{
      std::array<Scalar, 5U>{64.0, 65.0, 66.0, 67.0, 72.0}};
  const auto shifted = lombScargle(
      SeriesView{shiftedTimes.view(), harmonic.view()}, frequencies.view(),
      PeriodogramSpec{unit, Detrend::constant, false}, ample);
  VSS_CHECK(shifted);
  if (shifted) {
    close(shifted.value().power.at(0U), 1.0, 1.0e-10);
  }
  const Vector scaledWeights(5U, 10.0);
  const WeightSpec scaled{
      WeightRule::empirical, scaledWeights.view(), std::nullopt, {}};
  const auto rescaled =
      lombScargle(SeriesView{times.view(), harmonic.view()}, frequencies.view(),
                  PeriodogramSpec{scaled, Detrend::constant, false}, ample);
  VSS_CHECK(rescaled);
  if (rescaled) {
    close(rescaled.value().power.at(0U), peak.value().power.at(0U), 1.0e-10);
  }
  const Vector invalidFrequency(1U, std::numeric_limits<Scalar>::infinity());
  fails(lombScargle(SeriesView{times.view(), harmonic.view()},
                    invalidFrequency.view(),
                    PeriodogramSpec{unit, Detrend::constant, false}, ample),
        ErrorCode::NonFiniteInput);
}

void diagonalInverseAndAliasedHarmonic() {
  const LinearMap response{
      2U,
      2U,
      [](ConstVectorView x) {
        return Result<Vector>::success(
            Vector{std::array<Scalar, 2U>{x.at(0U), 2.0 * x.at(1U)}});
      },
      {}};
  const LinearMap identity{2U,
                           2U,
                           [](ConstVectorView x) {
                             return Result<Vector>::success(Vector{
                                 std::array<Scalar, 2U>{x.at(0U), x.at(1U)}});
                           },
                           {}};
  const Vector observed{std::array<Scalar, 2U>{2.0, 5.0}};
  const auto estimate = tikhonovDeconvolve(response, observed.view(), identity,
                                           1.0, solvePolicy(), ample);
  VSS_CHECK(estimate);
  close(estimate.value().at(0U), 1.0);
  close(estimate.value().at(1U), 2.0);

  const Vector times{std::array<Scalar, 4U>{0.0, 1.0, 2.0, 3.0}};
  const Vector frequency(1U, 1.0);
  Matrix samples(4U, 1U);
  for (Index i = 0U; i < 4U; ++i) {
    samples.at(i, 0U) = static_cast<Scalar>(i);
  }
  const WeightSpec unit{WeightRule::unweighted, std::nullopt, std::nullopt, {}};
  fails(lombScargle(SeriesView{times.view(), samples.view()}, frequency.view(),
                    PeriodogramSpec{unit, Detrend::constant, false}, ample),
        ErrorCode::RankDeficient);
}

void delayedGainPropagatesJointUncertainty() {
  const auto responseAt = [](Scalar gain, Scalar delay, Scalar omega) {
    const std::array<SOS, 1U> sections{{SOS{gain, 0.0, 0.0, 0.0, 0.0}}};
    const LinearSystem system{sections,     std::nullopt, std::nullopt,
                              std::nullopt, 0.0,          delay};
    return transferResponse(system, Vector(1U, omega).view(), ample);
  };
  const auto nominal = responseAt(2.0, 0.0, 1.0);
  const auto shifted = responseAt(2.0, 1.0e-6, 1.0);
  VSS_CHECK(nominal && shifted);
  if (!nominal || !shifted) {
    return;
  }
  const std::complex<Scalar> h = nominal.value().response.view()[0U];
  close(std::abs(h - std::complex<Scalar>{2.0, 0.0}), 0.0);
  const std::complex<Scalar> delayDerivative =
      (shifted.value().response.view()[0U] - h) / 1.0e-6;
  close(delayDerivative.real(), 0.0, 2.0e-6);
  close(delayDerivative.imag(), -2.0, 2.0e-6);

  Matrix jacobian(2U, 2U);
  jacobian.at(0U, 0U) = 1.0;
  jacobian.at(1U, 1U) = -2.0;
  Matrix joint(2U, 2U);
  joint.at(0U, 0U) = 4.0;
  joint.at(0U, 1U) = 1.0;
  joint.at(1U, 0U) = 1.0;
  joint.at(1U, 1U) = 1.0;
  const auto covarianceResult =
      covariance::propagateCovariance(jacobian.view(), joint.view());
  VSS_CHECK(covarianceResult);
  if (covarianceResult) {
    close(covarianceResult.value().at(0U, 0U), 4.0);
    close(covarianceResult.value().at(0U, 1U), -2.0);
    close(covarianceResult.value().at(1U, 0U), -2.0);
    close(covarianceResult.value().at(1U, 1U), 4.0);
  }
  const auto dc = responseAt(2.0, 1.0, 0.0);
  const auto zeroGain = responseAt(0.0, 1.0, 1.0);
  VSS_CHECK(dc && zeroGain);
  if (dc && zeroGain) {
    close(std::abs(dc.value().response.view()[0U] -
                   std::complex<Scalar>{2.0, 0.0}),
          0.0);
    close(std::abs(zeroGain.value().response.view()[0U]), 0.0);
  }
}

void transferResponseAppliesDelaysAndRejectsUnstableSystems() {
  const std::array<SOS, 1U> gain{{SOS{2.0, 0.0, 0.0, 0.0, 0.0}}};
  const LinearSystem system{gain,         std::nullopt, std::nullopt,
                            std::nullopt, 0.0,          1.0};
  const Vector frequencies{
      std::array<Scalar, 2U>{0.0, std::numbers::pi_v<Scalar> / 2.0}};
  const auto response = transferResponse(system, frequencies.view(), ample);
  VSS_CHECK(response);
  if (response) {
    close(std::abs(response.value().response.view()[0U] - Complex{2.0, 0.0}),
          0.0);
    close(std::abs(response.value().response.view()[1U] - Complex{0.0, -2.0}),
          0.0);
  }
  const Vector signedDuplicates{std::array<Scalar, 3U>{
      std::numbers::pi_v<Scalar> / 2.0, -std::numbers::pi_v<Scalar> / 2.0,
      std::numbers::pi_v<Scalar> / 2.0}};
  const auto conjugateResponse =
      transferResponse(system, signedDuplicates.view(), ample);
  VSS_CHECK(conjugateResponse);
  if (conjugateResponse) {
    close(std::abs(conjugateResponse.value().response.view()[0U] -
                   Complex{0.0, -2.0}),
          0.0);
    close(std::abs(conjugateResponse.value().response.view()[1U] -
                   Complex{0.0, 2.0}),
          0.0);
    VSS_CHECK(conjugateResponse.value().response.view()[0U] ==
              conjugateResponse.value().response.view()[2U]);
  }
  const Vector signedEndpoints{std::array<Scalar, 2U>{
      std::numbers::pi_v<Scalar>, -std::numbers::pi_v<Scalar>}};
  const auto endpointResponse =
      transferResponse(system, signedEndpoints.view(), ample);
  VSS_CHECK(endpointResponse);
  if (endpointResponse) {
    close(std::abs(endpointResponse.value().response.view()[0U] -
                   Complex{-2.0, 0.0}),
          0.0, 1.0e-12);
    close(std::abs(endpointResponse.value().response.view()[1U] -
                   Complex{-2.0, 0.0}),
          0.0, 1.0e-12);
  }
  const Vector outOfBand(std::array<Scalar, 1U>{std::nextafter(
      std::numbers::pi_v<Scalar>, std::numeric_limits<Scalar>::infinity())});
  fails(transferResponse(system, outOfBand.view(), ample),
        ErrorCode::InvalidDomain);
  const Vector nonFiniteFrequency(1U, std::numeric_limits<Scalar>::infinity());
  fails(transferResponse(system, nonFiniteFrequency.view(), ample),
        ErrorCode::NonFiniteInput);

  Matrix state(1U, 1U, 0.5);
  const Vector input(1U, 2.0);
  const Vector output(1U, 3.0);
  const LinearSystem dynamic{{},  state.view(), input.view(), output.view(),
                             1.0, 0.0};
  const auto stateResponse =
      transferResponse(dynamic, frequencies.view(), ample);
  VSS_CHECK(stateResponse);
  if (stateResponse) {
    close(std::abs(stateResponse.value().response.view()[0U] -
                   Complex{13.0, 0.0}),
          0.0);
    close(std::abs(stateResponse.value().response.view()[1U] -
                   Complex{-1.4, -4.8}),
          0.0, 1.0e-11);
  }
  fails(transferResponse(
            dynamic, frequencies.view(),
            Limits{.elements = 128U, .bytes = 128U, .evaluations = 0U}),
        ErrorCode::ResourceLimit);

  Matrix nonnormal(2U, 2U);
  nonnormal.at(0U, 0U) = 0.5;
  nonnormal.at(0U, 1U) = 4.0;
  nonnormal.at(1U, 0U) = 0.0;
  nonnormal.at(1U, 1U) = 0.25;
  const Vector nonnormalInput(std::array<Scalar, 2U>{1.0, 1.0});
  const Vector nonnormalOutput(std::array<Scalar, 2U>{1.0, 1.0});
  const Vector dc(1U, 0.0);
  const LinearSystem stableNonnormal{
      {}, nonnormal.view(), nonnormalInput.view(), nonnormalOutput.view(), 0.0,
      0.0};
  const auto nonnormalResponse =
      transferResponse(stableNonnormal, dc.view(), ample);
  VSS_CHECK(nonnormalResponse);
  if (nonnormalResponse) {
    close(std::abs(nonnormalResponse.value().response.view()[0U] -
                   Complex{14.0, 0.0}),
          0.0, 1.0e-11);
  }

  Matrix denseStable(3U, 3U);
  const std::array<std::array<Scalar, 3U>, 3U> denseCoefficients{{
      {{3.0 / 8.0, -1.0 / 8.0, 1.0 / 8.0}},
      {{3.0 / 8.0, -1.0 / 8.0, -3.0 / 8.0}},
      {{1.0 / 2.0, -1.0 / 2.0, 0.0}},
  }};
  for (Index row = 0U; row < 3U; ++row) {
    for (Index column = 0U; column < 3U; ++column) {
      denseStable.at(row, column) = denseCoefficients.at(row).at(column);
    }
  }
  const Vector denseInput(std::array<Scalar, 3U>{1.0, 0.0, 0.0});
  const Vector denseOutput(std::array<Scalar, 3U>{1.0, 0.0, 0.0});
  const LinearSystem denseSystem{
      {}, denseStable.view(), denseInput.view(), denseOutput.view(), 0.0, 0.0};
  const auto denseResponse = transferResponse(denseSystem, dc.view(), ample);
  VSS_CHECK(denseResponse);
  if (denseResponse) {
    close(denseResponse.value().response.view()[0U].real(), 5.0 / 3.0, 1.0e-11);
    close(denseResponse.value().response.view()[0U].imag(), 0.0, 1.0e-12);
  }

  Matrix denseNonnormal(3U, 3U);
  const std::array<std::array<Scalar, 3U>, 3U> nonnormalCoefficients{{
      {{1.75, -0.5, -0.75}},
      {{1.5, -0.25, -0.75}},
      {{1.625, -0.5, -0.625}},
  }};
  for (Index row = 0U; row < 3U; ++row) {
    for (Index column = 0U; column < 3U; ++column) {
      denseNonnormal.at(row, column) = nonnormalCoefficients.at(row).at(column);
    }
  }
  const Vector denseOnes(3U, 1.0);
  const LinearSystem denseNonnormalSystem{
      {}, denseNonnormal.view(), denseOnes.view(), denseOnes.view(), 0.0, 0.0};
  const auto certifiedDenseResponse =
      transferResponse(denseNonnormalSystem, dc.view(), ample);
  if (!certifiedDenseResponse) {
    std::cerr << "dense nonnormal certificate: "
              << static_cast<int>(certifiedDenseResponse.status().code()) << ' '
              << certifiedDenseResponse.status().message() << '\n';
  }
  VSS_CHECK(certifiedDenseResponse);
  if (certifiedDenseResponse) {
    close(certifiedDenseResponse.value().response.view()[0U].real(), 6.0,
          1.0e-10);
    close(certifiedDenseResponse.value().response.view()[0U].imag(), 0.0,
          1.0e-12);
  }

  Matrix coupledRotation(3U, 3U);
  coupledRotation.at(0U, 0U) = -0.5;
  coupledRotation.at(0U, 1U) = 0.75;
  coupledRotation.at(0U, 2U) = 2.0;
  coupledRotation.at(1U, 0U) = -0.75;
  coupledRotation.at(1U, 1U) = -0.5;
  coupledRotation.at(1U, 2U) = -20.0;
  coupledRotation.at(2U, 2U) = 0.25;
  const Vector coupledOne(3U, 1.0);
  const LinearSystem coupledSystem{
      {}, coupledRotation.view(), coupledOne.view(), coupledOne.view(), 0.0,
      0.0};
  const auto coupledResponse =
      transferResponse(coupledSystem, dc.view(), ample);
  VSS_CHECK(coupledResponse);
  if (coupledResponse) {
    close(coupledResponse.value().response.view()[0U].real(), -164.0 / 9.0,
          1.0e-10);
    close(coupledResponse.value().response.view()[0U].imag(), 0.0, 1.0e-12);
  }

  Matrix rotation(2U, 2U);
  rotation.at(0U, 0U) = -0.5;
  rotation.at(0U, 1U) = 0.75;
  rotation.at(1U, 0U) = -0.75;
  rotation.at(1U, 1U) = -0.5;
  const Vector pairOne(std::array<Scalar, 2U>{1.0, 1.0});
  const LinearSystem rotationSystem{
      {}, rotation.view(), pairOne.view(), pairOne.view(), 0.0, 0.0};
  const auto rotationResponse =
      transferResponse(rotationSystem, dc.view(), ample);
  VSS_CHECK(rotationResponse);
  if (rotationResponse) {
    close(std::abs(rotationResponse.value().response.view()[0U] -
                   Complex{16.0 / 15.0, 0.0}),
          0.0, 1.0e-11);
  }

  Matrix nearPole(1U, 1U, 1.0 - std::ldexp(1.0, -20));
  const Vector scalarOne(1U, 1.0);
  const LinearSystem nearPoleSystem{
      {}, nearPole.view(), scalarOne.view(), scalarOne.view(), 0.0, 0.0};
  const auto nearPoleResponse =
      transferResponse(nearPoleSystem, dc.view(), ample);
  VSS_CHECK(nearPoleResponse);
  if (nearPoleResponse) {
    close(std::abs(nearPoleResponse.value().response.view()[0U] -
                   Complex{1048576.0, 0.0}),
          0.0, 1.0e-8);
  }
  Matrix barelyStable(1U, 1U, std::nextafter(1.0, 0.0));
  const LinearSystem unresolvedPole{
      {}, barelyStable.view(), scalarOne.view(), scalarOne.view(), 0.0, 0.0};
  const Vector difficultFrequency(1U, 1.0e-8);
  fails(transferResponse(unresolvedPole, difficultFrequency.view(), ample),
        ErrorCode::IllConditioned);
  Matrix cancellationState(1U, 1U, 0.5);
  const LinearSystem cancellationSystem{
      {}, cancellationState.view(), scalarOne.view(), scalarOne.view(), -2.0,
      0.0};
  const auto cancellationResponse =
      transferResponse(cancellationSystem, dc.view(), ample);
  VSS_CHECK(cancellationResponse);
  if (cancellationResponse) {
    const Complex exactZeroResponse{0.0, 0.0};
    VSS_CHECK(cancellationResponse.value().response.view()[0U] ==
              exactZeroResponse);
  }
  const std::size_t exactStateElements = 5U + 14U + 6U;
  const std::size_t exactStateBytes =
      sizeof(Scalar) + 2U * sizeof(Complex) + 12U * sizeof(Scalar) +
      3U * sizeof(std::complex<long double>) + 2U * sizeof(Scalar) +
      3U * sizeof(std::vector<std::complex<long double>>) +
      3U * sizeof(Matrix) + 2U * sizeof(Vector) + sizeof(std::vector<Scalar>);
  const Limits exactStateLimits{.elements = exactStateElements,
                                .bytes = exactStateBytes,
                                .evaluations = 0U};
  VSS_CHECK(transferResponse(nearPoleSystem, dc.view(), exactStateLimits));
  fails(transferResponse(nearPoleSystem, dc.view(),
                         Limits{.elements = exactStateElements - 1U,
                                .bytes = exactStateBytes,
                                .evaluations = 0U}),
        ErrorCode::ResourceLimit);
  fails(transferResponse(nearPoleSystem, dc.view(),
                         Limits{.elements = exactStateElements,
                                .bytes = exactStateBytes - 1U,
                                .evaluations = 0U}),
        ErrorCode::ResourceLimit);

  Matrix marginal(1U, 1U, 1.0);
  const LinearSystem marginalSystem{
      {}, marginal.view(), scalarOne.view(), scalarOne.view(), 0.0, 0.0};
  fails(transferResponse(marginalSystem, dc.view(), ample),
        ErrorCode::InvalidDomain);
  Matrix maskedUnstable(1U, 1U, 2.0);
  const Vector zero(1U, 0.0);
  const LinearSystem maskedSystem{
      {}, maskedUnstable.view(), zero.view(), zero.view(), 0.0, 0.0};
  fails(transferResponse(maskedSystem, dc.view(), ample),
        ErrorCode::InvalidDomain);
  Matrix denseUnstable(2U, 2U);
  denseUnstable.at(0U, 0U) = 1.5;
  denseUnstable.at(0U, 1U) = -0.625;
  denseUnstable.at(1U, 0U) = std::ldexp(1.0, -14);
  denseUnstable.at(1U, 1U) = 0.25;
  const Vector zeroPair(2U, 0.0);
  const LinearSystem denseMaskedSystem{
      {}, denseUnstable.view(), zeroPair.view(), zeroPair.view(), 0.0, 0.0};
  fails(transferResponse(denseMaskedSystem, dc.view(), ample),
        ErrorCode::InvalidDomain);
  const std::array<SOS, 1U> unstable{{SOS{0.0, 0.0, 0.0, -1.0, 0.0}}};
  fails(transferResponse(LinearSystem{unstable, std::nullopt, std::nullopt,
                                      std::nullopt, 0.0, 0.0},
                         frequencies.view(), ample),
        ErrorCode::InvalidDomain);
  fails(
      transferResponse(system, frequencies.view(),
                       Limits{.elements = 1U, .bytes = 8U, .evaluations = 0U}),
      ErrorCode::ResourceLimit);
  fails(
      transferResponse(
          LinearSystem{{}, state.view(), input.view(), std::nullopt, 1.0, 0.0},
          frequencies.view(), ample),
      ErrorCode::DimensionMismatch);

  const LinearSystem fractional{{},           std::nullopt, std::nullopt,
                                std::nullopt, 0.0,          0.5};
  const Vector nyquist(1U, std::numbers::pi_v<Scalar>);
  const auto delayed = transferResponse(fractional, nyquist.view(), ample);
  VSS_CHECK(delayed);
  if (delayed) {
    close(std::abs(delayed.value().response.view()[0U] - Complex{0.0, -1.0}),
          0.0);
  }

  Matrix scalarStable(1U, 1U, 0.5);
  const LinearSystem hugeDelayedState{
      {},  scalarStable.view(),  scalarOne.view(), scalarOne.view(),
      0.0, std::ldexp(1.0, 1023)};
  const Vector tinyAngular(
      std::array<Scalar, 1U>{std::numeric_limits<Scalar>::denorm_min()});
  const auto hugeDelayedResponse =
      transferResponse(hugeDelayedState, tinyAngular.view(), ample);
  VSS_CHECK(hugeDelayedResponse);
  if (hugeDelayedResponse) {
    const Scalar reducedPhase = std::ldexp(1.0, -51);
    close(std::abs(hugeDelayedResponse.value().response.view()[0U] -
                   Complex{2.0, -2.0 * reducedPhase}),
          0.0, 1.0e-12);
  }
  const LinearSystem directOnlyState{
      {}, scalarStable.view(), scalarOne.view(), zero.view(), 3.0, 0.5};
  const auto exactDirectResponse =
      transferResponse(directOnlyState, nyquist.view(), ample);
  VSS_CHECK(exactDirectResponse);
  if (exactDirectResponse) {
    close(std::abs(exactDirectResponse.value().response.view()[0U] -
                   Complex{0.0, -3.0}),
          0.0, 1.0e-12);
  }
}

void interpolationRejectsUnstableBracketsAndPreservesSharedClock() {
  const Vector times{std::array<Scalar, 3U>{0.0, 2.0, 4.0}};
  Matrix rows(3U, 2U);
  rows.at(0U, 0U) = 0.0;
  rows.at(1U, 0U) = 4.0;
  rows.at(2U, 0U) = 5.0;
  rows.at(0U, 1U) = 0.0;
  rows.at(1U, 1U) = 8.0;
  rows.at(2U, 1U) = 10.0;
  const SeriesView series{times.view(), rows.view()};
  const Vector knot(1U, 2.0);
  fails(interpolateTimeDifferential(series, knot.view(), {}, ample),
        ErrorCode::InvalidDomain);
  const Vector target(1U, 1.0);
  const auto differential =
      interpolateTimeDifferential(series, target.view(), {}, ample);
  VSS_CHECK(differential);
  if (!differential) {
    return;
  }
  const auto& jacobian = differential.value().jacobian;
  VSS_CHECK(jacobian.rows() == 2U && jacobian.columns() == 10U);
  Matrix clockJacobian(2U, 1U);
  clockJacobian.at(0U, 0U) = jacobian.at(0U, 9U);
  clockJacobian.at(1U, 0U) = jacobian.at(1U, 9U);
  close(clockJacobian.at(0U, 0U), 2.0);
  close(clockJacobian.at(1U, 0U), 4.0);
  Matrix clockCovariance(1U, 1U);
  clockCovariance.at(0U, 0U) = 0.25;
  const auto covariance = covariance::propagateCovariance(
      clockJacobian.view(), clockCovariance.view());
  VSS_CHECK(covariance);
  if (covariance) {
    close(covariance.value().at(0U, 0U), 1.0);
    close(covariance.value().at(0U, 1U), 2.0);
    close(covariance.value().at(1U, 0U), 2.0);
    close(covariance.value().at(1U, 1U), 4.0);
  }
  const auto valueAtKnot = interpolateIrregular(series, knot.view(), {}, ample);
  VSS_CHECK(valueAtKnot);
  if (valueAtKnot) {
    close(valueAtKnot.value().rows.at(0U, 0U), 4.0);
  }
}

void sharedTargetClockPreservesCrossChannelCovariance() {
  const Vector times{std::array<Scalar, 2U>{0.0, 2.0}};
  Matrix values(2U, 2U);
  values.at(1U, 0U) = 2.0;
  values.at(1U, 1U) = 4.0;
  const SeriesView series{times.view(), values.view()};
  const Vector target(1U, 1.0);
  const auto differential =
      interpolateTimeDifferential(series, target.view(), {}, ample);
  VSS_CHECK(differential);
  if (!differential) {
    return;
  }
  const auto& jacobian = differential.value().jacobian;
  VSS_CHECK(jacobian.rows() == 2U && jacobian.columns() == 7U);
  Matrix clockJacobian(2U, 1U);
  clockJacobian.at(0U, 0U) = jacobian.at(0U, 6U);
  clockJacobian.at(1U, 0U) = jacobian.at(1U, 6U);
  close(clockJacobian.at(0U, 0U), 1.0);
  close(clockJacobian.at(1U, 0U), 2.0);
  const Matrix clockCovariance(1U, 1U, 0.25);
  const auto propagated = covariance::propagateCovariance(
      clockJacobian.view(), clockCovariance.view());
  VSS_CHECK(propagated);
  if (propagated) {
    close(propagated.value().at(0U, 0U), 0.25);
    close(propagated.value().at(0U, 1U), 0.5);
    close(propagated.value().at(1U, 0U), 0.5);
    close(propagated.value().at(1U, 1U), 1.0);
  }
}

// NOLINTNEXTLINE(bugprone-exception-escape)
int main() {
  sharedTargetClockPreservesCrossChannelCovariance();
  interpolationRejectsUnstableBracketsAndPreservesSharedClock();
  interpolationDifferentialMatchesMidpointContract();
  interpolationDifferentialHandlesBranchesAndChannelLayout();
  deconvolutionUsesSquareRootRegularizedLeastSquares();
  deconvolutionPreservesDiagonalResponseCoordinates();
  lombScargleHandlesIrregularWeightedAndTrendCases();
  diagonalInverseAndAliasedHarmonic();
  delayedGainPropagatesJointUncertainty();
  transferResponseAppliesDelaysAndRejectsUnstableSystems();
}
