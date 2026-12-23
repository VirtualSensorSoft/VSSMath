#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Geometry.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Tolerance.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>

namespace {
using namespace vss::math;
constexpr Limits limits{.elements = 4096U, .bytes = 65536U, .evaluations = 0U};
constexpr Tolerance tolerance{.absolute = 1e-13, .relative = 1e-13};

Matrix quarterTurn() {
  Matrix rotation(3U, 3U, 0.0);
  rotation.at(0U, 1U) = -1.0;
  rotation.at(1U, 0U) = 1.0;
  rotation.at(2U, 2U) = 1.0;
  return rotation;
}

// Rz(pi/2) exp(angle [e_axis]x), formed independently by row permutation.
Matrix perturbed(Index axis, Scalar angle) {
  Matrix exponential(3U, 3U, 0.0);
  for (Index i = 0U; i < 3U; ++i) {
    exponential.at(i, i) = 1.0;
  }
  const Index a = (axis + 1U) % 3U;
  const Index b = (axis + 2U) % 3U;
  exponential.at(a, a) = std::cos(angle);
  exponential.at(b, b) = std::cos(angle);
  exponential.at(a, b) = -std::sin(angle);
  exponential.at(b, a) = std::sin(angle);
  Matrix rotation(3U, 3U, 0.0);
  for (Index j = 0U; j < 3U; ++j) {
    rotation.at(0U, j) = -exponential.at(1U, j);
    rotation.at(1U, j) = exponential.at(0U, j);
    rotation.at(2U, j) = exponential.at(2U, j);
  }
  return rotation;
}

void rigidContract() {
  Matrix points(1U, 3U, 0.0);
  points.at(0U, 0U) = 1.0;
  const Vector position(std::array<Scalar, 3>{1.0, 0.0, 0.0});
  const Vector translation(std::array<Scalar, 3>{2.0, 0.0, 0.0});
  const Matrix rotation = quarterTurn();
  const auto moved = rigidTransform(points.view(), rotation.view(),
                                    translation.view(), tolerance, limits);
  VSS_CHECK(moved);
  VSS_CHECK(moved.value().at(0U, 0U) == 2.0);
  VSS_CHECK(moved.value().at(0U, 1U) == 1.0);
  VSS_CHECK(moved.value().at(0U, 2U) == 0.0);
  const auto jac =
      rigidResidualJacobian(position.view(), rotation.view(), limits);
  VSS_CHECK(jac);
  constexpr std::array<std::array<Scalar, 3>, 3> expected{
      {{0.0, 0.0, -1.0}, {0.0, 0.0, 0.0}, {0.0, -1.0, 0.0}}};
  for (Index row = 0U; row < 3U; ++row) {
    for (Index col = 0U; col < 3U; ++col) {
      VSS_CHECK(jac.value().at(row, col) == expected.at(row).at(col));
      VSS_CHECK(jac.value().at(row, col + 3U) == (row == col ? 1.0 : 0.0));
    }
  }
  constexpr Scalar h = 0x1p-15;
  for (Index axis = 0U; axis < 3U; ++axis) {
    const Matrix plus = perturbed(axis, h);
    const Matrix minus = perturbed(axis, -h);
    const auto p = rigidTransform(points.view(), plus.view(),
                                  translation.view(), tolerance, limits);
    const auto m = rigidTransform(points.view(), minus.view(),
                                  translation.view(), tolerance, limits);
    VSS_CHECK(p && m);
    for (Index row = 0U; row < 3U; ++row) {
      const Scalar derivative =
          (p.value().at(0U, row) - m.value().at(0U, row)) / (2.0 * h);
      VSS_CHECK(std::abs(derivative - expected.at(row).at(axis)) <=
                ((h * h) / 6.0) +
                    ((32.0 * std::numeric_limits<Scalar>::epsilon()) / h));
    }
  }
  Matrix reflection(3U, 3U, 0.0);
  reflection.at(0U, 0U) = -1.0;
  reflection.at(1U, 1U) = 1.0;
  reflection.at(2U, 2U) = 1.0;
  const auto rejected = rigidTransform(points.view(), reflection.view(),
                                       translation.view(), tolerance, limits);
  VSS_CHECK(!rejected && rejected.status().code() == ErrorCode::InvalidDomain);
}

void unrepresentableNormalizationDerivative() {
  const Vector tiny(std::array<Scalar, 2>{0x1p-600, 0.0});
  const auto result = normalizeVectorDerivatives(tiny.view(), limits);
  VSS_CHECK(!result && result.status().code() == ErrorCode::NonFiniteResult);
}
} // namespace

int main() try {
  rigidContract();
  unrepresentableNormalizationDerivative();
  return 0;
} catch (...) {
  return 1;
}
