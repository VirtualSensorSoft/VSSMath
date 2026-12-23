#include "Test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Interpolation.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Vector.hpp>

namespace {

using namespace vss::math;

template <typename Enum> Enum unknownEnumValue() {
  using Underlying = std::underlying_type_t<Enum>;
  return std::bit_cast<Enum>(std::numeric_limits<Underlying>::max());
}

Vector vector(std::initializer_list<Scalar> values) {
  return Vector(std::vector<Scalar>(values));
}

void near(Scalar actual, Scalar expected, Scalar tolerance = 1.0e-10) {
  VSS_CHECK(std::abs(actual - expected) <=
            tolerance +
                1.0e-10 * std::max(std::abs(actual), std::abs(expected)));
}

void fail(const auto& result, ErrorCode expected) {
  VSS_CHECK(!result);
  VSS_CHECK(result.status().code() == expected);
}

constexpr Index generousBytes = Index{8U} * 1024U * 1024U;
constexpr Limits generous{100'000U, generousBytes, 0U};

void linearInterpolationAndGap() {
  const Vector nodes = vector({0.0, 1.0, 2.0});
  const Vector values = vector({0.0, 2.0, 4.0});
  near(interpolate(nodes.view(), values.view(), 0.5, {}).value(), 1.0);
  near(interpolate(nodes.view(), values.view(), 1.0, {}).value(), 2.0);
  const InterpolateSpec maxGap{Extrapolation::reject, 1.0};
  near(interpolate(nodes.view(), values.view(), 0.5, maxGap).value(), 1.0);

  const Vector wideNodes = vector({0.0, 2.0});
  const Vector wideValues = vector({0.0, 4.0});
  fail(interpolate(wideNodes.view(), wideValues.view(), 1.0, maxGap),
       ErrorCode::InvalidDomain);
  const InterpolateSpec noGap{Extrapolation::reject, 2.0};
  near(interpolate(wideNodes.view(), wideValues.view(), 1.0, noGap).value(),
       2.0);
  const Scalar maximum = std::numeric_limits<Scalar>::max();
  const Vector extremeValues = vector({-maximum, maximum});
  near(interpolate(wideNodes.view(), extremeValues.view(), 1.0, {}).value(),
       0.0);
}

void extrapolationAndValidation() {
  const Vector nodes = vector({0.0, 1.0});
  const Vector values = vector({2.0, 4.0});
  fail(interpolate(nodes.view(), values.view(), -1.0, {}),
       ErrorCode::InvalidDomain);
  near(interpolate(nodes.view(), values.view(), -1.0,
                   {Extrapolation::hold, std::nullopt})
           .value(),
       2.0);
  near(interpolate(nodes.view(), values.view(), -1.0,
                   {Extrapolation::linear, std::nullopt})
           .value(),
       0.0);
  near(interpolate(nodes.view(), values.view(), 2.0,
                   {Extrapolation::linear, std::nullopt})
           .value(),
       6.0);

  const Vector one = vector({1.0});
  fail(interpolate(one.view(), one.view(), 1.0, {}),
       ErrorCode::InsufficientSamples);
  const Vector other = vector({1.0, 2.0, 3.0});
  fail(interpolate(nodes.view(), other.view(), 0.5, {}),
       ErrorCode::DimensionMismatch);
  const Vector unordered = vector({0.0, 0.0});
  const Vector pair = vector({1.0, 2.0});
  fail(interpolate(unordered.view(), pair.view(), 0.5, {}),
       ErrorCode::InvalidDomain);
  fail(interpolate(nodes.view(), values.view(), 0.5,
                   {Extrapolation::reject, 0.0}),
       ErrorCode::InvalidTolerance);
  fail(interpolate(nodes.view(), values.view(), 0.5,
                   {unknownEnumValue<Extrapolation>(), std::nullopt}),
       ErrorCode::InvalidDomain);
  fail(interpolate(nodes.view(), values.view(),
                   std::numeric_limits<Scalar>::quiet_NaN(), {}),
       ErrorCode::NonFiniteInput);
}

void naturalAndClampedSplines() {
  const Vector nodes = vector({0.0, 1.0, 2.0});
  const Vector line = vector({0.0, 2.0, 4.0});
  const auto natural = makeSpline(nodes.view(), line.view(), {}, generous);
  VSS_CHECK(natural);
  VSS_CHECK(natural.value().coefficients.rows() == 2U);
  VSS_CHECK(natural.value().coefficients.columns() == 4U);
  near(evaluate(natural.value(), 0.5, Extrapolation::reject).value(), 1.0);
  near(evaluate(natural.value(), 1.0, Extrapolation::reject).value(), 2.0);
  near(evaluate(natural.value(), 2.0, Extrapolation::reject).value(), 4.0);
  near(evaluate(natural.value(), -1.0, Extrapolation::linear).value(), -2.0);
  near(evaluate(natural.value(), -1.0, Extrapolation::hold).value(), 0.0);

  const Vector squareValues = vector({0.0, 1.0, 4.0});
  const SplineSpec clamped{SplineBoundary::clamped, 0.0, 4.0};
  const auto cubic =
      makeSpline(nodes.view(), squareValues.view(), clamped, generous);
  VSS_CHECK(cubic);
  near(evaluate(cubic.value(), 0.5, Extrapolation::reject).value(), 0.25);
  near(evaluate(cubic.value(), 1.5, Extrapolation::reject).value(), 2.25);
  near(evaluate(cubic.value(), 3.0, Extrapolation::linear).value(), 8.0);

  const Vector twoNodes = vector({0.0, 1.0});
  const Vector cube = vector({0.0, 1.0});
  const SplineSpec cubeClamped{SplineBoundary::clamped, 0.0, 3.0};
  const auto hermite =
      makeSpline(twoNodes.view(), cube.view(), cubeClamped, generous);
  VSS_CHECK(hermite);
  near(evaluate(hermite.value(), 0.5, Extrapolation::reject).value(), 0.125);
}

void nonAffineSplineReferences() {
  const Vector nodes = vector({0.0, 1.0, 2.0});
  const Vector peak = vector({0.0, 1.0, 0.0});
  const auto natural = makeSpline(nodes.view(), peak.view(), {}, generous);
  VSS_CHECK(natural);
  const auto& coefficients = natural.value().coefficients;
  VSS_CHECK(coefficients.rows() == 2U && coefficients.columns() == 4U);
  constexpr std::array<std::array<Scalar, 4U>, 2U> expected{
      {{0.0, 1.5, 0.0, -0.5}, {1.0, 0.0, -1.5, 0.5}}};
  for (Index row = 0U; row < 2U; ++row) {
    for (Index column = 0U; column < 4U; ++column) {
      near(coefficients.at(row, column), expected.at(row).at(column));
    }
  }
  near(2.0 * coefficients.at(0U, 2U), 0.0);
  near((2.0 * coefficients.at(1U, 2U)) + (6.0 * coefficients.at(1U, 3U)), 0.0);
  near(evaluate(natural.value(), 0.5, Extrapolation::reject).value(),
       11.0 / 16.0);
  near(evaluate(natural.value(), 3.0, Extrapolation::linear).value(), -1.5);
  const Spline malformed{.nodes = nodes, .coefficients = Matrix(2U, 3U)};
  fail(evaluate(malformed, 0.5, Extrapolation::reject),
       ErrorCode::DimensionMismatch);

  const Vector uneven = vector({0.0, 0.5, 2.0});
  const Vector cubes = vector({0.0, 0.125, 8.0});
  const auto clamped = makeSpline(uneven.view(), cubes.view(),
                                  {.boundary = SplineBoundary::clamped,
                                   .left_derivative = 0.0,
                                   .right_derivative = 12.0},
                                  generous);
  VSS_CHECK(clamped);
  near(evaluate(clamped.value(), 1.5, Extrapolation::reject).value(),
       27.0 / 8.0);
  near(evaluate(clamped.value(), 3.0, Extrapolation::linear).value(), 20.0);

  const InterpolateSpec narrowGap{.extrapolation = Extrapolation::reject,
                                  .maximum_gap = 0.5};
  near(interpolate(nodes.view(), peak.view(), 1.0, narrowGap).value(), 1.0);
  fail(interpolate(nodes.view(), peak.view(), 0.5, narrowGap),
       ErrorCode::InvalidDomain);
}

void splineErrorsAndCallerValidation() {
  const Vector nodes = vector({0.0, 1.0});
  const Vector values = vector({0.0, 1.0});
  fail(makeSpline(nodes.view(), values.view(),
                  {SplineBoundary::clamped, std::nullopt, 1.0}, generous),
       ErrorCode::InvalidDomain);
  fail(makeSpline(
           nodes.view(), values.view(),
           {unknownEnumValue<SplineBoundary>(), std::nullopt, std::nullopt},
           generous),
       ErrorCode::InvalidDomain);
  fail(makeSpline(nodes.view(), values.view(),
                  {SplineBoundary::clamped,
                   std::numeric_limits<Scalar>::infinity(), 1.0},
                  generous),
       ErrorCode::NonFiniteInput);
  fail(makeSpline(nodes.view(), values.view(), {},
                  {.elements = 2U, .bytes = 4096U, .evaluations = 0U}),
       ErrorCode::ResourceLimit);
  const auto spline = makeSpline(nodes.view(), values.view(), {}, generous);
  VSS_CHECK(spline);
  fail(evaluate(spline.value(), -1.0, Extrapolation::reject),
       ErrorCode::InvalidDomain);
  fail(evaluate(spline.value(), 0.5, unknownEnumValue<Extrapolation>()),
       ErrorCode::InvalidDomain);
  const Spline malformed{nodes, Matrix(2U, 4U)};
  fail(evaluate(malformed, 0.5, Extrapolation::reject),
       ErrorCode::DimensionMismatch);
}

} // namespace

int main() try {
  linearInterpolationAndGap();
  extrapolationAndValidation();
  naturalAndClampedSplines();
  nonAffineSplineReferences();
  splineErrorsAndCallerValidation();
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
