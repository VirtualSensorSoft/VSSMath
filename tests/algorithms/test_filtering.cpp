#include "Test.hpp"
#include "vss/math/Core.hpp"
#include "vss/math/linear/SolvePolicy.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vss/math/Array.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/linear/Structured.hpp>
#include <vss/math/signal/Filtering.hpp>
#include <vss/math/signal/Series.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::signal;

constexpr Limits ample{.elements = 100'000U,
                       .bytes = std::size_t{8U} * 1024U * 1024U,
                       .evaluations = 0U};
constexpr Limits callbackAmple{.elements = 100'000U,
                               .bytes = std::size_t{8U} * 1024U * 1024U,
                               .evaluations = 8U};

void close(Scalar actual, Scalar expected, Scalar tolerance = 1.0e-13) {
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << "expected " << expected << ", got " << actual << '\n';
    VSS_CHECK(false);
  }
}

Vector vector(std::span<const Scalar> values) { return Vector(values); }

SolvePolicy certificationPolicy(Scalar absolute = 1.0e-12,
                                Scalar relative = 1.0e-10) {
  SolvePolicy policy{};
  policy.iteration.abs = absolute;
  policy.iteration.rel = relative;
  policy.iteration.max_iterations = 16U;
  policy.iteration.max_evaluations = 0U;
  return policy;
}

void filterCovariancePreservesSharedStencilCorrelation() {
  Matrix filter(2U, 3U);
  filter.at(0U, 0U) = 0.5;
  filter.at(0U, 1U) = 0.5;
  filter.at(1U, 1U) = 0.5;
  filter.at(1U, 2U) = 0.5;
  Matrix jointCovariance(3U, 3U);
  for (Index i = 0U; i < 3U; ++i) {
    jointCovariance.at(i, i) = 1.0;
  }

  const auto result =
      filterCovariance(filter.view(), jointCovariance.view(), ample);
  VSS_CHECK(result);
  VSS_CHECK(result.value().rows() == 2U);
  VSS_CHECK(result.value().columns() == 2U);
  close(result.value().at(0U, 0U), 0.5);
  close(result.value().at(0U, 1U), 0.25);
  close(result.value().at(1U, 0U), 0.25);
  close(result.value().at(1U, 1U), 0.5);
}

void linearTransformSeriesPreservesTargetTimesAndChannelOrder() {
  const Vector times{std::array<Scalar, 3U>{0.0, 1.0, 2.0}};
  Matrix rows(3U, 2U);
  rows.at(0U, 0U) = 1.0;
  rows.at(1U, 0U) = 2.0;
  rows.at(2U, 0U) = 3.0;
  rows.at(0U, 1U) = 6.0;
  rows.at(1U, 1U) = 8.0;
  rows.at(2U, 1U) = 10.0;
  const Vector outputTimes{std::array<Scalar, 3U>{0.25, 0.5, 1.75}};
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
            return Result<Vector>::success(Vector{std::array<Scalar, 3U>{
                channel.at(0U), (channel.at(0U) + channel.at(1U)) * 0.5,
                (channel.at(1U) + channel.at(2U)) * 0.5}});
          },
      .transpose = {}};
  const SeriesView source{times.view(), rows.view(), {}, std::nullopt};
  const auto result = linearTransformSeries(
      source, LinearSeriesSpec{map, outputTimes.view()}, callbackAmple);

  VSS_CHECK(result && result.value().rows.rows() == 3U);
  VSS_CHECK(result.value().rows.columns() == 2U);
  VSS_CHECK(result.value().times.at(0U) == outputTimes.at(0U));
  VSS_CHECK(result.value().times.at(1U) == outputTimes.at(1U));
  VSS_CHECK(result.value().times.at(2U) == outputTimes.at(2U));
  VSS_CHECK(result.value().valid.view().size() == 3U);
  VSS_CHECK(result.value().valid.view()[0U] == 1U);
  VSS_CHECK(result.value().valid.view()[1U] == 1U);
  VSS_CHECK(result.value().valid.view()[2U] == 1U);
  VSS_CHECK(!result.value().uniform_step.has_value());
  close(result.value().rows.at(0U, 0U), 1.0);
  close(result.value().rows.at(0U, 1U), 6.0);
  close(result.value().rows.at(1U, 0U), 1.5);
  close(result.value().rows.at(1U, 1U), 7.0);
  close(result.value().rows.at(2U, 0U), 2.5);
  close(result.value().rows.at(2U, 1U), 9.0);
  VSS_CHECK(calls == 2U);
  VSS_CHECK(firstValues.at(0U) == 1.0);
  VSS_CHECK(firstValues.at(1U) == 6.0);
}

void overlappingSeriesTransformRetainsSharedInputCovariance() {
  const Vector times{std::array<Scalar, 3U>{0.0, 1.0, 2.0}};
  const Vector targets{std::array<Scalar, 2U>{0.5, 1.5}};
  Matrix rows(3U, 1U);
  for (Index i = 0U; i < 3U; ++i) {
    rows.at(i, 0U) = static_cast<Scalar>(i + 1U);
  }
  Matrix transform(2U, 3U, 0.0);
  transform.at(0U, 0U) = 0.5;
  transform.at(0U, 1U) = 0.5;
  transform.at(1U, 1U) = 0.5;
  transform.at(1U, 2U) = 0.5;
  const linear::LinearMap map{
      .rows = 2U,
      .columns = 3U,
      .apply =
          [&](ConstVectorView channel) {
            return Result<Vector>::success(Vector(std::array<Scalar, 2U>{
                0.5 * (channel.at(0U) + channel.at(1U)),
                0.5 * (channel.at(1U) + channel.at(2U))}));
          },
      .transpose = {}};
  const auto series = linearTransformSeries(
      SeriesView{times.view(), rows.view(), {}, std::nullopt},
      LinearSeriesSpec{map, targets.view()}, callbackAmple);
  VSS_CHECK(series.hasValue());
  for (Index i = 0U; i < 2U; ++i) {
    close(series.value().times.at(i), targets.at(i));
  }
  close(series.value().rows.at(0U, 0U), 1.5);
  close(series.value().rows.at(1U, 0U), 2.5);

  Matrix identity(3U, 3U, 0.0);
  for (Index i = 0U; i < 3U; ++i) {
    identity.at(i, i) = 1.0;
  }
  const auto covariance =
      filterCovariance(transform.view(), identity.view(), ample);
  VSS_CHECK(covariance.hasValue());
  close(covariance.value().at(0U, 0U), 0.5);
  close(covariance.value().at(0U, 1U), 0.25);
  close(covariance.value().at(1U, 0U), 0.25);
  close(covariance.value().at(1U, 1U), 0.5);
}

void filterCovarianceRetainsCorrelatedAndJointCrossChannelTerms() {
  Matrix scaledFilter(2U, 2U);
  scaledFilter.at(0U, 0U) = 1.0;
  scaledFilter.at(1U, 1U) = 6.0 / 5.0;
  Matrix correlated(2U, 2U);
  correlated.at(0U, 0U) = 1.0;
  correlated.at(0U, 1U) = 1.0 / 3.0;
  correlated.at(1U, 0U) = 1.0 / 3.0;
  correlated.at(1U, 1U) = 1.0;
  const auto deconvolved =
      filterCovariance(scaledFilter.view(), correlated.view(), ample);
  VSS_CHECK(deconvolved);
  close(deconvolved.value().at(0U, 0U), 1.0);
  close(deconvolved.value().at(0U, 1U), 2.0 / 5.0);
  close(deconvolved.value().at(1U, 0U), 2.0 / 5.0);
  close(deconvolved.value().at(1U, 1U), 36.0 / 25.0);

  Matrix stackedFilter(2U, 4U);
  stackedFilter.at(0U, 0U) = 0.5;
  stackedFilter.at(0U, 1U) = 0.5;
  stackedFilter.at(1U, 2U) = 0.5;
  stackedFilter.at(1U, 3U) = 0.5;
  Matrix joint(4U, 4U);
  const std::array<std::array<Scalar, 4U>, 4U> entries{{
      {{4.0, 0.0, 2.0, 1.0}},
      {{0.0, 4.0, 1.0, 2.0}},
      {{2.0, 1.0, 4.0, 0.0}},
      {{1.0, 2.0, 0.0, 4.0}},
  }};
  for (Index row = 0U; row < 4U; ++row) {
    for (Index column = 0U; column < 4U; ++column) {
      joint.at(row, column) = entries.at(row).at(column);
    }
  }
  const auto jointOutput =
      filterCovariance(stackedFilter.view(), joint.view(), ample);
  VSS_CHECK(jointOutput);
  close(jointOutput.value().at(0U, 0U), 2.0);
  close(jointOutput.value().at(0U, 1U), 1.5);
  close(jointOutput.value().at(1U, 0U), 1.5);
  close(jointOutput.value().at(1U, 1U), 2.0);
}

void temporalMeansPreserveTimeMajorJointCovariance() {
  const Vector times{std::array<Scalar, 2U>{0.0, 1.0}};
  const Vector target{std::array<Scalar, 1U>{0.5}};
  Matrix values(2U, 2U);
  values.at(0U, 0U) = 1.0;
  values.at(0U, 1U) = 4.0;
  values.at(1U, 0U) = 3.0;
  values.at(1U, 1U) = 8.0;
  Index calls = 0U;
  const linear::LinearMap map{
      .rows = 1U,
      .columns = 2U,
      .apply =
          [&](ConstVectorView channel) {
            ++calls;
            return Result<Vector>::success(Vector(std::array<Scalar, 1U>{
                0.5 * (channel.at(0U) + channel.at(1U))}));
          },
      .transpose = {}};
  const auto series = linearTransformSeries(
      SeriesView{times.view(), values.view(), {}, std::nullopt},
      LinearSeriesSpec{map, target.view()}, callbackAmple);
  VSS_CHECK(series);
  VSS_CHECK(calls == 2U);
  if (series) {
    close(series.value().times.at(0U), 0.5);
    close(series.value().rows.at(0U, 0U), 2.0);
    close(series.value().rows.at(0U, 1U), 6.0);
  }
  Matrix joint(4U, 4U);
  const std::array<std::array<Scalar, 4U>, 4U> entries{
      {{{4.0, 0.0, 2.0, 1.0}},
       {{0.0, 4.0, 1.0, 2.0}},
       {{2.0, 1.0, 4.0, 0.0}},
       {{1.0, 2.0, 0.0, 4.0}}}};
  for (Index i = 0U; i < 4U; ++i) {
    for (Index j = 0U; j < 4U; ++j) {
      joint.at(i, j) = entries.at(i).at(j);
    }
  }
  Matrix stacked(2U, 4U, 0.0);
  stacked.at(0U, 0U) = 0.5;
  stacked.at(0U, 2U) = 0.5;
  stacked.at(1U, 1U) = 0.5;
  stacked.at(1U, 3U) = 0.5;
  const auto covariance = filterCovariance(stacked.view(), joint.view(), ample);
  VSS_CHECK(covariance);
  if (covariance) {
    close(covariance.value().at(0U, 0U), 3.0);
    close(covariance.value().at(0U, 1U), 0.5);
    close(covariance.value().at(1U, 0U), 0.5);
    close(covariance.value().at(1U, 1U), 3.0);
  }
}

void linearTransformSeriesRejectsMissingEvenAtZeroCoefficient() {
  const Vector times{std::array<Scalar, 3U>{0.0, 1.0, 2.0}};
  const Vector target{std::array<Scalar, 1U>{1.0}};
  Matrix values(3U, 2U, 1.0);
  const std::array<std::uint8_t, 3U> valid{1U, 0U, 1U};
  Index calls = 0U;
  const linear::LinearMap map{
      .rows = 1U,
      .columns = 3U,
      .apply =
          [&](ConstVectorView x) {
            ++calls;
            return Result<Vector>::success(
                Vector(std::array<Scalar, 1U>{0.5 * (x.at(0U) + x.at(2U))}));
          },
      .transpose = {}};
  const auto result = linearTransformSeries(
      SeriesView{times.view(), values.view(), valid, std::nullopt},
      LinearSeriesSpec{map, target.view()}, callbackAmple);
  VSS_CHECK(!result && result.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(calls == 0U);
}

void filterCovarianceAcceptsSingularSupportAndRejectsInvalidInputs() {
  Matrix filter(1U, 2U);
  filter.at(0U, 0U) = 1.0;
  filter.at(0U, 1U) = 1.0;
  Matrix singular(2U, 2U);
  singular.at(0U, 0U) = 1.0;
  singular.at(0U, 1U) = 1.0;
  singular.at(1U, 0U) = 1.0;
  singular.at(1U, 1U) = 1.0;
  const auto supported =
      filterCovariance(filter.view(), singular.view(), ample);
  VSS_CHECK(supported && supported.value().rows() == 1U);
  close(supported.value().at(0U, 0U), 4.0);

  Matrix identity(2U, 2U);
  identity.at(0U, 0U) = 1.0;
  identity.at(1U, 1U) = 1.0;
  Matrix asymmetric(2U, 2U);
  asymmetric.at(0U, 0U) = 1.0;
  asymmetric.at(1U, 1U) = 1.0;
  asymmetric.at(0U, 1U) = 0.25;
  asymmetric.at(1U, 0U) = 0.2501;
  const auto badSymmetry =
      filterCovariance(identity.view(), asymmetric.view(), ample);
  VSS_CHECK(!badSymmetry &&
            badSymmetry.status().code() == ErrorCode::NotSymmetric);

  Matrix indefinite(2U, 2U);
  indefinite.at(0U, 0U) = 1.0;
  indefinite.at(1U, 1U) = 1.0;
  indefinite.at(0U, 1U) = 1.25;
  indefinite.at(1U, 0U) = 1.25;
  const auto badPsd =
      filterCovariance(identity.view(), indefinite.view(), ample);
  VSS_CHECK(!badPsd &&
            badPsd.status().code() == ErrorCode::NotPositiveSemidefinite);

  Matrix wrongShape(1U, 1U, 1.0);
  const auto mismatch =
      filterCovariance(filter.view(), wrongShape.view(), ample);
  VSS_CHECK(!mismatch &&
            mismatch.status().code() == ErrorCode::DimensionMismatch);

  Matrix nonfiniteFilter(1U, 1U);
  nonfiniteFilter.at(0U, 0U) = std::numeric_limits<Scalar>::infinity();
  Matrix one(1U, 1U, 1.0);
  const auto badFilter =
      filterCovariance(nonfiniteFilter.view(), one.view(), ample);
  VSS_CHECK(!badFilter &&
            badFilter.status().code() == ErrorCode::NonFiniteInput);
  Matrix nonfiniteCovariance(1U, 1U);
  nonfiniteCovariance.at(0U, 0U) = std::numeric_limits<Scalar>::quiet_NaN();
  const auto badCovariance =
      filterCovariance(one.view(), nonfiniteCovariance.view(), ample);
  VSS_CHECK(!badCovariance &&
            badCovariance.status().code() == ErrorCode::NonFiniteInput);
}

void filterCovarianceHandlesScaledCancellationAndUnrepresentableOutput() {
  Matrix filter(1U, 2U);
  filter.at(0U, 0U) = 1.0e308;
  filter.at(0U, 1U) = -1.0e308;
  Matrix rankOne(2U, 2U, 1.0e308);
  const auto cancelled = filterCovariance(filter.view(), rankOne.view(), ample);
  VSS_CHECK(cancelled);
  VSS_CHECK(cancelled.value().at(0U, 0U) == 0.0);

  Matrix largeFilter(1U, 1U, std::numeric_limits<Scalar>::max());
  Matrix unitCovariance(1U, 1U, 1.0);
  const auto overflow =
      filterCovariance(largeFilter.view(), unitCovariance.view(), ample);
  VSS_CHECK(!overflow &&
            overflow.status().code() == ErrorCode::NonFiniteResult);
}

void filterCovariancePreservesSmallRepresentableVariance() {
  Matrix filter(1U, 2U);
  filter.at(0U, 1U) = 1.0;
  Matrix covariance(2U, 2U);
  covariance.at(0U, 0U) = std::numeric_limits<Scalar>::max();
  covariance.at(1U, 1U) = std::numeric_limits<Scalar>::denorm_min();

  const auto result = filterCovariance(filter.view(), covariance.view(), ample);
  VSS_CHECK(result);
  VSS_CHECK(result.value().at(0U, 0U) ==
            std::numeric_limits<Scalar>::denorm_min());
}

void filterCovarianceChecksElementAndByteBudgetsBeforeWork() {
  Matrix filter(2U, 3U, 0.0);
  filter.at(0U, 0U) = 0.5;
  filter.at(0U, 1U) = 0.5;
  filter.at(1U, 1U) = 0.5;
  filter.at(1U, 2U) = 0.5;
  Matrix covariance(3U, 3U, 0.0);
  for (Index i = 0U; i < 3U; ++i) {
    covariance.at(i, i) = 1.0;
  }
  // The preflight charges four n-by-n scalar arrays, three n-entry
  // metadata arrays, an m-by-n scaled intermediate and m-by-m output.
  struct ScaledWorkspaceEntry {
    long double fraction;
    int exponent;
  };
  constexpr std::size_t n = 3U;
  constexpr std::size_t m = 2U;
  constexpr std::size_t eigenElements = (4U * n * n) + (3U * n);
  constexpr std::size_t elements = eigenElements + (m * n) + (m * m);
  constexpr std::size_t bytes = ((eigenElements + (m * m)) * sizeof(Scalar)) +
                                ((m * n) * sizeof(ScaledWorkspaceEntry)) +
                                (n * sizeof(Index));
  const auto admitted = filterCovariance(
      filter.view(), covariance.view(),
      Limits{.elements = elements, .bytes = bytes, .evaluations = 0U});
  VSS_CHECK(admitted);
  if (admitted) {
    close(admitted.value().at(0U, 0U), 0.5);
    close(admitted.value().at(0U, 1U), 0.25);
    close(admitted.value().at(1U, 0U), 0.25);
    close(admitted.value().at(1U, 1U), 0.5);
  }
  const auto elementLimited = filterCovariance(
      filter.view(), covariance.view(),
      Limits{.elements = elements - 1U, .bytes = bytes, .evaluations = 0U});
  const auto byteLimited = filterCovariance(
      filter.view(), covariance.view(),
      Limits{.elements = elements, .bytes = bytes - 1U, .evaluations = 0U});
  VSS_CHECK(!elementLimited &&
            elementLimited.status().code() == ErrorCode::ResourceLimit);
  VSS_CHECK(!byteLimited &&
            byteLimited.status().code() == ErrorCode::ResourceLimit);
  filter.at(0U, 0U) = std::numeric_limits<Scalar>::quiet_NaN();
  const auto preflight = filterCovariance(
      filter.view(), covariance.view(),
      Limits{.elements = elements - 1U, .bytes = bytes, .evaluations = 0U});
  VSS_CHECK(!preflight &&
            preflight.status().code() == ErrorCode::ResourceLimit);
}

void linearTransformSeriesRejectsInvalidSupportBeforeCallback() {
  const Vector times{std::array<Scalar, 2U>{0.0, 1.0}};
  const Matrix rows(2U, 1U, 7.0);
  const Vector target{std::array<Scalar, 1U>{0.5}};
  Index calls = 0U;
  const linear::LinearMap map{.rows = 1U,
                              .columns = 2U,
                              .apply =
                                  [&](ConstVectorView) {
                                    ++calls;
                                    return Result<Vector>::success(
                                        Vector{std::array<Scalar, 1U>{7.0}});
                                  },
                              .transpose = {}};
  const std::array<std::uint8_t, 2U> missing{1U, 0U};
  const auto invalidRow = linearTransformSeries(
      SeriesView{times.view(), rows.view(), missing, std::nullopt},
      LinearSeriesSpec{map, target.view()}, callbackAmple);
  VSS_CHECK(!invalidRow &&
            invalidRow.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(calls == 0U);

  const std::array<std::uint8_t, 2U> malformed{1U, 2U};
  const auto invalidByte = linearTransformSeries(
      SeriesView{times.view(), rows.view(), malformed, std::nullopt},
      LinearSeriesSpec{map, target.view()}, callbackAmple);
  VSS_CHECK(!invalidByte &&
            invalidByte.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(calls == 0U);
}

void linearTransformSeriesChecksExactChannelsAndNonfiniteInfinity() {
  const Vector times{std::array<Scalar, 3U>{0.0, 1.0, 2.0}};
  const Vector targets{std::array<Scalar, 2U>{0.25, 1.75}};
  Matrix rows(3U, 2U);
  for (Index i = 0U; i < 3U; ++i) {
    rows.at(i, 0U) = static_cast<Scalar>(i + 1U);
    rows.at(i, 1U) = 6.0 + (2.0 * static_cast<Scalar>(i));
  }
  const linear::LinearMap map{
      .rows = 2U,
      .columns = 3U,
      .apply =
          [](ConstVectorView channel) {
            return Result<Vector>::success(Vector{std::array<Scalar, 2U>{
                0.5 * (channel.at(0U) + channel.at(1U)),
                0.5 * (channel.at(1U) + channel.at(2U))}});
          },
      .transpose = {}};
  const auto transformed = linearTransformSeries(
      SeriesView{times.view(), rows.view(), {}, std::nullopt},
      LinearSeriesSpec{map, targets.view()}, callbackAmple);
  VSS_CHECK(transformed);
  VSS_CHECK(transformed.value().rows.rows() == 2U);
  VSS_CHECK(transformed.value().rows.columns() == 2U);
  for (Index i = 0U; i < 2U; ++i) {
    close(transformed.value().times.at(i), targets.at(i));
  }
  close(transformed.value().rows.at(0U, 0U), 1.5);
  close(transformed.value().rows.at(0U, 1U), 7.0);
  close(transformed.value().rows.at(1U, 0U), 2.5);
  close(transformed.value().rows.at(1U, 1U), 9.0);
  const linear::LinearMap infinite{
      .rows = 2U,
      .columns = 3U,
      .apply =
          [](ConstVectorView) {
            return Result<Vector>::success(Vector{std::array<Scalar, 2U>{
                0.0, std::numeric_limits<Scalar>::infinity()}});
          },
      .transpose = {}};
  const auto invalid = linearTransformSeries(
      SeriesView{times.view(), rows.view(), {}, std::nullopt},
      LinearSeriesSpec{infinite, targets.view()}, callbackAmple);
  VSS_CHECK(!invalid && invalid.status().code() == ErrorCode::NonFiniteInput);
}

void zeroCoefficientDoesNotBypassMissingSourceRow() {
  const Vector times{std::array<Scalar, 3U>{0.0, 1.0, 2.0}};
  const Vector target{std::array<Scalar, 1U>{1.0}};
  Matrix rows(3U, 2U, 0.0);
  rows.at(0U, 0U) = 1.0;
  rows.at(1U, 0U) = 2.0;
  rows.at(2U, 0U) = 3.0;
  rows.at(0U, 1U) = 4.0;
  rows.at(1U, 1U) = 5.0;
  rows.at(2U, 1U) = 6.0;
  const std::array<std::uint8_t, 3U> valid{1U, 0U, 1U};
  const std::array<Scalar, 3U> coefficients{0.5, 0.0, 0.5};
  Index calls = 0U;
  const linear::LinearMap map{
      .rows = 1U,
      .columns = 3U,
      .apply =
          [&](ConstVectorView channel) {
            ++calls;
            Scalar result = 0.0;
            for (Index i = 0U; i < coefficients.size(); ++i) {
              result += coefficients.at(i) * channel.at(i);
            }
            return Result<Vector>::success(Vector(std::array{result}));
          },
      .transpose = {}};
  const auto result = linearTransformSeries(
      SeriesView{times.view(), rows.view(), valid, std::nullopt},
      LinearSeriesSpec{map, target.view()}, callbackAmple);
  VSS_CHECK(!result && result.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(calls == 0U);
}

void linearTransformSeriesReportsCallbackFailuresWithoutPartialResults() {
  const Vector times{std::array<Scalar, 2U>{0.0, 1.0}};
  const Matrix rows(2U, 2U, 1.0);
  const Vector target{std::array<Scalar, 1U>{0.5}};
  Index calls = 0U;
  const linear::LinearMap errorMap{
      .rows = 1U,
      .columns = 2U,
      .apply =
          [&](ConstVectorView) {
            ++calls;
            if (calls == 2U) {
              return Result<Vector>::failure(ErrorCode::InvalidDomain,
                                             "sentinel callback failure");
            }
            return Result<Vector>::success(Vector{std::array<Scalar, 1U>{1.0}});
          },
      .transpose = {}};
  const auto callbackError = linearTransformSeries(
      SeriesView{times.view(), rows.view(), {}, std::nullopt},
      LinearSeriesSpec{errorMap, target.view()}, callbackAmple);
  VSS_CHECK(!callbackError &&
            callbackError.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(callbackError.status().message() == "sentinel callback failure");
  VSS_CHECK(calls == 2U);

  const linear::LinearMap throwingMap{
      .rows = 1U,
      .columns = 2U,
      .apply = [](ConstVectorView) -> Result<Vector> {
        throw std::runtime_error("map failure");
      },
      .transpose = {}};
  const auto thrown = linearTransformSeries(
      SeriesView{times.view(), rows.view(), {}, std::nullopt},
      LinearSeriesSpec{throwingMap, target.view()}, callbackAmple);
  VSS_CHECK(!thrown && thrown.status().code() == ErrorCode::CallbackFailure);

  const linear::LinearMap wrongShapeMap{
      .rows = 1U,
      .columns = 2U,
      .apply =
          [](ConstVectorView) {
            return Result<Vector>::success(
                Vector{std::array<Scalar, 2U>{1.0, 2.0}});
          },
      .transpose = {}};
  const auto wrongShape = linearTransformSeries(
      SeriesView{times.view(), rows.view(), {}, std::nullopt},
      LinearSeriesSpec{wrongShapeMap, target.view()}, callbackAmple);
  VSS_CHECK(!wrongShape &&
            wrongShape.status().code() == ErrorCode::DimensionMismatch);

  const linear::LinearMap nonfiniteMap{
      .rows = 1U,
      .columns = 2U,
      .apply =
          [](ConstVectorView) {
            return Result<Vector>::success(Vector{std::array<Scalar, 1U>{
                std::numeric_limits<Scalar>::quiet_NaN()}});
          },
      .transpose = {}};
  const auto nonfinite = linearTransformSeries(
      SeriesView{times.view(), rows.view(), {}, std::nullopt},
      LinearSeriesSpec{nonfiniteMap, target.view()}, callbackAmple);
  VSS_CHECK(!nonfinite &&
            nonfinite.status().code() == ErrorCode::NonFiniteInput);
}

void linearTransformSeriesPreflightsOutputAndCallbackLimits() {
  const Vector times{std::array<Scalar, 2U>{0.0, 1.0}};
  const Matrix rows(2U, 1U, 1.0);
  const Vector target{std::array<Scalar, 1U>{0.5}};
  Index calls = 0U;
  const linear::LinearMap map{
      .rows = 1U,
      .columns = 2U,
      .apply =
          [&](ConstVectorView values) {
            ++calls;
            return Result<Vector>::success(
                Vector{std::array<Scalar, 1U>{values.at(0U) + values.at(1U)}});
          },
      .transpose = {}};
  const SeriesView source{times.view(), rows.view(), {}, std::nullopt};
  const auto byteLimited = linearTransformSeries(
      source, LinearSeriesSpec{map, target.view()},
      Limits{.elements = 100U, .bytes = 1U, .evaluations = 8U});
  VSS_CHECK(!byteLimited &&
            byteLimited.status().code() == ErrorCode::ResourceLimit);
  VSS_CHECK(calls == 0U);

  const auto callLimited = linearTransformSeries(
      source, LinearSeriesSpec{map, target.view()},
      Limits{.elements = 100U, .bytes = 1024U, .evaluations = 0U});
  VSS_CHECK(!callLimited &&
            callLimited.status().code() == ErrorCode::ResourceLimit);
  VSS_CHECK(calls == 0U);
}

void firImpulseAndSplitBlocksPreserveNewestFirstHistory() {
  const std::array<Scalar, 4U> input{1.0, 0.0, 0.0, 0.0};
  const std::array<Scalar, 2U> taps{0.5, 0.5};
  const std::array<Scalar, 1U> history{0.0};
  const auto whole = firFilter(vector(input).view(), vector(taps).view(),
                               vector(history).view(), ample);
  VSS_CHECK(whole && whole.value().rows.size() == input.size());
  close(whole.value().rows.at(0U), 0.5);
  close(whole.value().rows.at(1U), 0.5);
  close(whole.value().rows.at(2U), 0.0);
  close(whole.value().rows.at(3U), 0.0);
  VSS_CHECK(whole.value().fir_history.size() == 1U);
  VSS_CHECK(whole.value().fir_history.at(0U) == 0.0);
  VSS_CHECK(whole.value().iir_state.view().empty());

  const std::array<Scalar, 2U> firstInput{1.0, 0.0};
  const auto first = firFilter(vector(firstInput).view(), vector(taps).view(),
                               vector(history).view(), ample);
  VSS_CHECK(first);
  const std::array<Scalar, 2U> secondInput{0.0, 0.0};
  const auto second = firFilter(vector(secondInput).view(), vector(taps).view(),
                                first.value().fir_history.view(), ample);
  VSS_CHECK(second);
  close(first.value().rows.at(0U), whole.value().rows.at(0U));
  close(first.value().rows.at(1U), whole.value().rows.at(1U));
  close(second.value().rows.at(0U), whole.value().rows.at(2U));
  close(second.value().rows.at(1U), whole.value().rows.at(3U));
}

void firUsesCallerHistoryAndEmptyBlockPreservesIt() {
  const std::array<Scalar, 2U> taps{1.0, -1.0};
  const std::array<Scalar, 1U> history{2.0};
  const std::array<Scalar, 3U> input{3.0, 3.0, 4.0};
  const auto result = firFilter(vector(input).view(), vector(taps).view(),
                                vector(history).view(), ample);
  VSS_CHECK(result);
  close(result.value().rows.at(0U), 1.0);
  close(result.value().rows.at(1U), 0.0);
  close(result.value().rows.at(2U), 1.0);
  VSS_CHECK(result.value().fir_history.at(0U) == 4.0);

  const Vector empty;
  const auto unchanged = firFilter(empty.view(), vector(taps).view(),
                                   vector(history).view(), ample);
  VSS_CHECK(unchanged && unchanged.value().rows.empty());
  VSS_CHECK(unchanged.value().fir_history.at(0U) == history.front());
}

void firValidatesShapeFiniteInputsAndLimits() {
  const std::array<Scalar, 2U> taps{1.0, 1.0};
  const std::array<Scalar, 1U> history{0.0};
  const std::array<Scalar, 1U> input{1.0};
  const auto emptyTaps =
      firFilter(vector(input).view(), Vector{}.view(), Vector{}.view(), ample);
  const auto wrongHistory = firFilter(vector(input).view(), vector(taps).view(),
                                      Vector{}.view(), ample);
  VSS_CHECK(!emptyTaps &&
            emptyTaps.status().code() == ErrorCode::InsufficientSamples);
  VSS_CHECK(!wrongHistory &&
            wrongHistory.status().code() == ErrorCode::DimensionMismatch);
  const Vector badInput{
      std::array<Scalar, 1U>{std::numeric_limits<Scalar>::infinity()}};
  const auto nonfinite = firFilter(badInput.view(), vector(taps).view(),
                                   vector(history).view(), ample);
  VSS_CHECK(!nonfinite &&
            nonfinite.status().code() == ErrorCode::NonFiniteInput);
  const Vector badTap{
      std::array<Scalar, 2U>{std::numeric_limits<Scalar>::quiet_NaN(), 1.0}};
  const auto nonfiniteTap = firFilter(vector(input).view(), badTap.view(),
                                      vector(history).view(), ample);
  VSS_CHECK(!nonfiniteTap &&
            nonfiniteTap.status().code() == ErrorCode::NonFiniteInput);
  const Vector hugeTap{std::array<Scalar, 1U>{2.0}};
  const Vector hugeInput{
      std::array<Scalar, 1U>{std::numeric_limits<Scalar>::max()}};
  const auto overflow =
      firFilter(hugeInput.view(), hugeTap.view(), Vector{}.view(), ample);
  VSS_CHECK(!overflow &&
            overflow.status().code() == ErrorCode::NonFiniteResult);
  const auto limited = firFilter(
      vector(input).view(), vector(taps).view(), vector(history).view(),
      Limits{.elements = 1U, .bytes = 1U, .evaluations = 0U});
  VSS_CHECK(!limited && limited.status().code() == ErrorCode::ResourceLimit);
  const std::array<SOS, 1U> section{
      {{.b0 = 1.0, .b1 = 0.0, .b2 = 0.0, .a1 = 0.0, .a2 = 0.0}}};
  const std::array<SOSState, 1U> sectionState{{{.z1 = 0.0, .z2 = 0.0}}};
  const auto stateLimited = iirFilterSOS(
      Vector{}.view(), section, sectionState, certificationPolicy(),
      Limits{.elements = 1U, .bytes = 1024U, .evaluations = 0U});
  VSS_CHECK(!stateLimited &&
            stateLimited.status().code() == ErrorCode::ResourceLimit);
}

void iirImpulseAndSplitBlocksPreserveSectionState() {
  const std::array<SOS, 1U> sections{
      {{.b0 = 1.0, .b1 = 0.0, .b2 = 0.0, .a1 = -0.5, .a2 = 0.0}}};
  const std::array<SOSState, 1U> initial{{{.z1 = 0.0, .z2 = 0.0}}};
  const std::array<Scalar, 4U> input{1.0, 0.0, 0.0, 0.0};
  const auto whole = iirFilterSOS(vector(input).view(), sections, initial,
                                  certificationPolicy(), ample);
  VSS_CHECK(whole && whole.value().rows.size() == input.size());
  for (Index i = 0U; i < input.size(); ++i) {
    close(whole.value().rows.at(i), std::ldexp(1.0, -static_cast<int>(i)));
  }
  VSS_CHECK(whole.value().fir_history.empty());
  VSS_CHECK(whole.value().iir_state.view().size() == 1U);
  close(whole.value().iir_state.view().front().z1, 0.0625);
  close(whole.value().iir_state.view().front().z2, 0.0);

  const std::array<Scalar, 2U> firstInput{1.0, 0.0};
  const auto first = iirFilterSOS(vector(firstInput).view(), sections, initial,
                                  certificationPolicy(), ample);
  VSS_CHECK(first);
  const std::array<Scalar, 2U> secondInput{0.0, 0.0};
  const auto second = iirFilterSOS(vector(secondInput).view(), sections,
                                   first.value().iir_state.view(),
                                   certificationPolicy(), ample);
  VSS_CHECK(second);
  for (Index i = 0U; i < 2U; ++i) {
    close(first.value().rows.at(i), whole.value().rows.at(i));
    close(second.value().rows.at(i), whole.value().rows.at(i + 2U));
  }
}

void iirNearUnitPoleCertifiesEveryOutputAndFinalState() {
  constexpr Index extent = 4096U;
  const Scalar pole = 1.0 - std::ldexp(1.0, -20);
  const std::array<SOS, 1U> sections{
      {{.b0 = 1.0, .b1 = 0.0, .b2 = 0.0, .a1 = -pole, .a2 = 0.0}}};
  const std::array<SOSState, 1U> initial{{{.z1 = 0.0, .z2 = 0.0}}};
  std::array<Scalar, extent> input{};
  input.front() = 1.0;
  const auto result = iirFilterSOS(vector(input).view(), sections, initial,
                                   certificationPolicy(), ample);
  VSS_CHECK(result && result.value().rows.size() == extent);
  for (Index i = 0U; i < extent; ++i) {
    const Scalar reference = std::pow(pole, static_cast<Scalar>(i));
    const Scalar allowed = 1.0e-12 + (1.0e-10 * std::abs(reference));
    VSS_CHECK(std::abs(result.value().rows.at(i) - reference) <= allowed);
  }
  const Scalar finalState = std::pow(pole, static_cast<Scalar>(extent));
  const Scalar allowed = 1.0e-12 + (1.0e-10 * std::abs(finalState));
  VSS_CHECK(std::abs(result.value().iir_state.view().front().z1 - finalState) <=
            allowed);
}

void iirCascadeAppliesSectionsInCallerOrder() {
  const std::array<SOS, 2U> sections{
      {{.b0 = 1.0, .b1 = 0.0, .b2 = 0.0, .a1 = -0.5, .a2 = 0.0},
       {.b0 = 1.0, .b1 = 0.0, .b2 = 0.0, .a1 = -0.5, .a2 = 0.0}}};
  const std::array<SOSState, 2U> initial{
      {{.z1 = 0.0, .z2 = 0.0}, {.z1 = 0.0, .z2 = 0.0}}};
  const std::array<Scalar, 5U> input{1.0, 0.0, 0.0, 0.0, 0.0};
  const auto result = iirFilterSOS(vector(input).view(), sections, initial,
                                   certificationPolicy(), ample);
  const std::array<Scalar, 5U> expected{1.0, 1.0, 0.75, 0.5, 0.3125};
  VSS_CHECK(result &&
            result.value().iir_state.view().size() == sections.size());
  for (Index i = 0U; i < expected.size(); ++i) {
    close(result.value().rows.at(i), expected.at(i));
  }
}

void iirRejectsUnstableMarginalAndMalformedSystems() {
  const std::array<Scalar, 1U> input{1.0};
  const std::array<SOSState, 1U> state{{{.z1 = 0.0, .z2 = 0.0}}};
  const std::array<SOS, 1U> unstable{
      {{.b0 = 1.0, .b1 = 0.0, .b2 = 0.0, .a1 = -2.0, .a2 = 0.0}}};
  const std::array<SOS, 1U> marginal{
      {{.b0 = 1.0, .b1 = 0.0, .b2 = 0.0, .a1 = -1.0, .a2 = 0.0}}};
  const auto invalidPole = iirFilterSOS(vector(input).view(), unstable, state,
                                        certificationPolicy(), ample);
  const auto boundaryPole = iirFilterSOS(vector(input).view(), marginal, state,
                                         certificationPolicy(), ample);
  const auto wrongState =
      iirFilterSOS(vector(input).view(), unstable, std::span<const SOSState>{},
                   certificationPolicy(), ample);
  VSS_CHECK(!invalidPole &&
            invalidPole.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(!boundaryPole &&
            boundaryPole.status().code() == ErrorCode::InvalidDomain);
  VSS_CHECK(!wrongState &&
            wrongState.status().code() == ErrorCode::DimensionMismatch);
  const auto invalidTolerance = iirFilterSOS(
      vector(input).view(), std::span<const SOS>{}, std::span<const SOSState>{},
      certificationPolicy(0.0, 0.0), ample);
  VSS_CHECK(!invalidTolerance &&
            invalidTolerance.status().code() == ErrorCode::InvalidTolerance);
  const std::array<SOS, 1U> badCoefficient{
      {{.b0 = std::numeric_limits<Scalar>::quiet_NaN(),
        .b1 = 0.0,
        .b2 = 0.0,
        .a1 = 0.0,
        .a2 = 0.0}}};
  const auto nonfiniteCoefficient =
      iirFilterSOS(vector(input).view(), badCoefficient, state,
                   certificationPolicy(), ample);
  VSS_CHECK(!nonfiniteCoefficient &&
            nonfiniteCoefficient.status().code() == ErrorCode::NonFiniteInput);
}

void iirSchurTestUsesExactSignsNearTheUnitCircle() {
  const std::array<Scalar, 1U> input{0.0};
  const std::array<SOSState, 1U> state{{{.z1 = 0.0, .z2 = 0.0}}};
  // In exact arithmetic 1 + (-1) + 2^-55 is positive; evaluating the
  // alternative grouping 1 + (-1 + 2^-55) in binary64 rounds to zero.
  const Scalar margin = std::ldexp(1.0, -55);
  const std::array<SOS, 1U> closeStable{
      {{.b0 = 0.0, .b1 = 0.0, .b2 = 0.0, .a1 = -1.0, .a2 = margin}}};
  const std::array<SOS, 1U> closeUnstable{
      {{.b0 = 0.0, .b1 = 0.0, .b2 = 0.0, .a1 = -1.0, .a2 = -margin}}};
  const auto stable = iirFilterSOS(vector(input).view(), closeStable, state,
                                   certificationPolicy(), ample);
  const auto unstable = iirFilterSOS(vector(input).view(), closeUnstable, state,
                                     certificationPolicy(), ample);
  VSS_CHECK(stable);
  VSS_CHECK(!unstable && unstable.status().code() == ErrorCode::InvalidDomain);
}

void iirEmptyCascadeIsIdentityAndFailuresAreAtomic() {
  const std::array<Scalar, 3U> input{1.0, -2.0, 3.0};
  const auto identity =
      iirFilterSOS(vector(input).view(), std::span<const SOS>{},
                   std::span<const SOSState>{}, certificationPolicy(), ample);
  VSS_CHECK(identity && identity.value().rows.size() == input.size());
  for (Index i = 0U; i < input.size(); ++i) {
    VSS_CHECK(identity.value().rows.at(i) == input.at(i));
  }
  const auto limited =
      iirFilterSOS(vector(input).view(), std::span<const SOS>{},
                   std::span<const SOSState>{}, certificationPolicy(),
                   Limits{.elements = 1U, .bytes = 1U, .evaluations = 0U});
  VSS_CHECK(!limited && limited.status().code() == ErrorCode::ResourceLimit);
  const std::array<SOS, 1U> gain{{{.b0 = std::numeric_limits<Scalar>::max(),
                                   .b1 = 0.0,
                                   .b2 = 0.0,
                                   .a1 = 0.0,
                                   .a2 = 0.0}}};
  const std::array<SOSState, 1U> state{{{.z1 = 0.0, .z2 = 0.0}}};
  const std::array<Scalar, 1U> huge{{std::numeric_limits<Scalar>::max()}};
  const auto overflow = iirFilterSOS(vector(huge).view(), gain, state,
                                     certificationPolicy(), ample);
  VSS_CHECK(!overflow &&
            overflow.status().code() == ErrorCode::NonFiniteResult);
  const std::array<Scalar, 1U> nonfinite{
      {std::numeric_limits<Scalar>::quiet_NaN()}};
  const auto badInput =
      iirFilterSOS(vector(nonfinite).view(), std::span<const SOS>{},
                   std::span<const SOSState>{}, certificationPolicy(), ample);
  VSS_CHECK(!badInput && badInput.status().code() == ErrorCode::NonFiniteInput);
}

} // namespace

int main() {
  temporalMeansPreserveTimeMajorJointCovariance();
  linearTransformSeriesRejectsMissingEvenAtZeroCoefficient();
  filterCovariancePreservesSharedStencilCorrelation();
  overlappingSeriesTransformRetainsSharedInputCovariance();
  filterCovarianceRetainsCorrelatedAndJointCrossChannelTerms();
  filterCovarianceAcceptsSingularSupportAndRejectsInvalidInputs();
  filterCovarianceHandlesScaledCancellationAndUnrepresentableOutput();
  filterCovariancePreservesSmallRepresentableVariance();
  filterCovarianceChecksElementAndByteBudgetsBeforeWork();
  linearTransformSeriesPreservesTargetTimesAndChannelOrder();
  linearTransformSeriesRejectsInvalidSupportBeforeCallback();
  linearTransformSeriesChecksExactChannelsAndNonfiniteInfinity();
  zeroCoefficientDoesNotBypassMissingSourceRow();
  linearTransformSeriesReportsCallbackFailuresWithoutPartialResults();
  linearTransformSeriesPreflightsOutputAndCallbackLimits();
  firImpulseAndSplitBlocksPreserveNewestFirstHistory();
  firUsesCallerHistoryAndEmptyBlockPreservesIt();
  firValidatesShapeFiniteInputsAndLimits();
  iirImpulseAndSplitBlocksPreserveSectionState();
  iirCascadeAppliesSectionsInCallerOrder();
  iirNearUnitPoleCertifiesEveryOutputAndFinalState();
  iirRejectsUnstableMarginalAndMalformedSystems();
  iirSchurTestUsesExactSignsNearTheUnitCircle();
  iirEmptyCascadeIsIdentityAndFailuresAreAtomic();
}
