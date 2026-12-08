#include "Test.hpp"

#include <cmath>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Functions.hpp>
#include <vss/math/Vector.hpp>

namespace {
using namespace vss::math;

Vector vector(std::initializer_list<Scalar> values) {
  return Vector(std::vector<Scalar>(values));
}

void recurrenceAndBoundaries() {
  const auto result = exponentialSmooth(
      vector({2.0, 4.0, 8.0}).view(), 0.5, 0.0,
      {.elements = 3U, .bytes = 3U * sizeof(Scalar), .evaluations = 0U});
  VSS_CHECK(result && result.value().size() == 3U);
  VSS_CHECK(result.value().at(0U) == 1.0);
  VSS_CHECK(result.value().at(1U) == 2.5);
  VSS_CHECK(result.value().at(2U) == 5.25);

  const auto alphaZero =
      exponentialSmooth(vector({3.0, -2.0}).view(), 0.0, 7.0,
                        {.elements = 2U, .bytes = 16U, .evaluations = 0U});
  VSS_CHECK(alphaZero && alphaZero.value().at(0U) == 7.0 &&
            alphaZero.value().at(1U) == 7.0);
  const auto alphaOne =
      exponentialSmooth(vector({3.0, -2.0}).view(), 1.0, 7.0,
                        {.elements = 2U, .bytes = 16U, .evaluations = 0U});
  VSS_CHECK(alphaOne && alphaOne.value().at(0U) == 3.0 &&
            alphaOne.value().at(1U) == -2.0);
  const Vector empty;
  const auto none = exponentialSmooth(
      empty.view(), 0.5, 1.0, {.elements = 0U, .bytes = 0U, .evaluations = 0U});
  VSS_CHECK(none && none.value().empty());
}

void splitReplayAndValidation() {
  const Vector input = vector({1.0, 3.0, -2.0, 6.0});
  const auto whole =
      exponentialSmooth(input.view(), 0.3, 2.0,
                        {.elements = 4U, .bytes = 32U, .evaluations = 0U});
  VSS_CHECK(whole);
  const auto firstView = input.view().subview(0U, 2U);
  VSS_CHECK(firstView);
  const auto first =
      exponentialSmooth(firstView.value(), 0.3, 2.0,
                        {.elements = 2U, .bytes = 16U, .evaluations = 0U});
  VSS_CHECK(first);
  const auto secondView = input.view().subview(2U, 2U);
  VSS_CHECK(secondView);
  const auto second =
      exponentialSmooth(secondView.value(), 0.3, first.value().at(1U),
                        {.elements = 2U, .bytes = 16U, .evaluations = 0U});
  VSS_CHECK(second);
  VSS_CHECK(std::abs(second.value().at(1U) - whole.value().at(3U)) < 1e-14);

  const auto badAlpha =
      exponentialSmooth(input.view(), 1.01, 0.0,
                        {.elements = 4U, .bytes = 32U, .evaluations = 0U});
  VSS_CHECK(!badAlpha && badAlpha.status().code() == ErrorCode::InvalidDomain);
  Vector nonFinite = vector({1.0, 2.0});
  nonFinite.at(1U) = std::numeric_limits<Scalar>::quiet_NaN();
  const auto badInput =
      exponentialSmooth(nonFinite.view(), 0.5, 0.0,
                        {.elements = 2U, .bytes = 16U, .evaluations = 0U});
  VSS_CHECK(!badInput && badInput.status().code() == ErrorCode::NonFiniteInput);
  const auto cap = exponentialSmooth(
      input.view(), 0.5, 0.0, {.elements = 4U, .bytes = 1U, .evaluations = 0U});
  VSS_CHECK(!cap && cap.status().code() == ErrorCode::ResourceLimit);
}

// VSS-MATH-TRACEABILITY: C115 CASE-C115.smoothing.initial
void initialStateMatchesAcceptedRationalFixture() {
  const Vector input = vector({4.0, 0.0, 8.0});
  const auto smoothed =
      exponentialSmooth(input.view(), 0.25, 2.0,
                        {.elements = 3U, .bytes = 24U, .evaluations = 0U});
  VSS_CHECK(smoothed && smoothed.value().size() == 3U);
  VSS_CHECK(smoothed.value().at(0U) == 2.5);
  VSS_CHECK(smoothed.value().at(1U) == 1.875);
  VSS_CHECK(smoothed.value().at(2U) == 3.40625);

  const Vector continuation = vector({8.0});
  const auto resumed =
      exponentialSmooth(continuation.view(), 0.25, smoothed.value().at(1U),
                        {.elements = 1U, .bytes = 8U, .evaluations = 0U});
  VSS_CHECK(resumed && resumed.value().size() == 1U);
  VSS_CHECK(resumed.value().at(0U) == smoothed.value().at(2U));
}

// VSS-MATH-TRACEABILITY: C115 CASE-C115.difference
void laggedDifferences() {
  const Vector input = vector({1.0, 2.0, 4.0});
  const auto lagOne = differenceSeries(
      input.view(), 1U, {.elements = 3U, .bytes = 24U, .evaluations = 0U});
  VSS_CHECK(lagOne && lagOne.value().size() == 2U);
  VSS_CHECK(lagOne.value().at(0U) == 1.0 && lagOne.value().at(1U) == 2.0);
  const auto lagTwo = differenceSeries(
      input.view(), 2U, {.elements = 3U, .bytes = 24U, .evaluations = 0U});
  VSS_CHECK(lagTwo && lagTwo.value().size() == 1U &&
            lagTwo.value().at(0U) == 3.0);
  const auto zeroLag = differenceSeries(
      input.view(), 0U, {.elements = 3U, .bytes = 24U, .evaluations = 0U});
  VSS_CHECK(!zeroLag && zeroLag.status().code() == ErrorCode::InvalidDomain);
  const auto tooLarge = differenceSeries(
      input.view(), 3U, {.elements = 3U, .bytes = 24U, .evaluations = 0U});
  VSS_CHECK(!tooLarge &&
            tooLarge.status().code() == ErrorCode::InsufficientSamples);
  const Scalar huge = std::numeric_limits<Scalar>::max();
  const Vector extremes = vector({-huge, huge});
  const auto overflow = differenceSeries(
      extremes.view(), 1U, {.elements = 2U, .bytes = 16U, .evaluations = 0U});
  VSS_CHECK(!overflow &&
            overflow.status().code() == ErrorCode::NonFiniteResult);
  const auto limited = differenceSeries(
      input.view(), 1U, {.elements = 1U, .bytes = 24U, .evaluations = 0U});
  VSS_CHECK(!limited && limited.status().code() == ErrorCode::ResourceLimit);
  Vector nonFinite = vector({1.0, std::numeric_limits<Scalar>::infinity()});
  const auto invalidInput = differenceSeries(
      nonFinite.view(), 1U, {.elements = 2U, .bytes = 16U, .evaluations = 0U});
  VSS_CHECK(!invalidInput &&
            invalidInput.status().code() == ErrorCode::NonFiniteInput);
}

void extremeConvexCombination() {
  const Vector input = vector({std::numeric_limits<Scalar>::max(),
                               -std::numeric_limits<Scalar>::max()});
  const auto result =
      exponentialSmooth(input.view(), 0.5, -std::numeric_limits<Scalar>::max(),
                        {.elements = 2U, .bytes = 16U, .evaluations = 0U});
  VSS_CHECK(result && std::isfinite(result.value().at(0U)) &&
            std::isfinite(result.value().at(1U)));
  VSS_CHECK(result.value().at(0U) == 0.0);
  VSS_CHECK(result.value().at(1U) < 0.0);
}
} // namespace

int main() try {
  recurrenceAndBoundaries();
  splitReplayAndValidation();
  initialStateMatchesAcceptedRationalFixture();
  extremeConvexCombination();
  laggedDifferences();
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
