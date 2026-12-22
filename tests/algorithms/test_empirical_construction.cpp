#include "Test.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <span>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

ProbabilityPolicy policy() {
  return {{1.0e-13, 1.0e-13, 1000U, 10000U, std::nullopt}, 10000U, 2.0e-9};
}

void empiricalConstructionBoundaries() {
  constexpr Limits limits{16U, 1024U, 100U};
  constexpr std::array<Scalar, 3> atoms{2.0, -1.0, 2.0};
  constexpr std::array<Scalar, 3> weights{1.0, 0.0, 3.0};
  const auto values = ConstVectorView::create(atoms, atoms.size());
  const auto masses = ConstVectorView::create(weights, weights.size());
  const auto shortMasses = ConstVectorView::create(weights, 2U);
  const auto empty = ConstVectorView::create(std::span<const Scalar>{}, 0U);
  VSS_CHECK(values && masses && shortMasses && empty);
  if (!values || !masses || !shortMasses || !empty) {
    return;
  }
  const auto mismatch = empirical(values.value(), shortMasses.value(), limits);
  VSS_CHECK(!mismatch &&
            mismatch.status().code() == ErrorCode::DimensionMismatch);
  const auto noAtoms = empirical(empty.value(), empty.value(), limits);
  VSS_CHECK(!noAtoms && noAtoms.status().code() == ErrorCode::InvalidExtent);
  const auto law = empirical(values.value(), masses.value(), limits);
  VSS_CHECK(law);
  if (law) {
    const auto at = evaluate(law.value(), 2.0, policy());
    const auto excluded = evaluate(law.value(), -1.0, policy());
    VSS_CHECK(at && excluded);
    if (at && excluded) {
      VSS_CHECK(at.value().density_or_mass == 1.0);
      VSS_CHECK(excluded.value().density_or_mass == 0.0);
    }
  }
  for (const Scalar invalid : {-1.0, std::numeric_limits<Scalar>::infinity(),
                               std::numeric_limits<Scalar>::quiet_NaN()}) {
    const std::array<Scalar, 3> invalidWeights{1.0, 0.0, invalid};
    const auto view =
        ConstVectorView::create(invalidWeights, invalidWeights.size());
    VSS_CHECK(view);
    if (view) {
      const auto rejected = empirical(values.value(), view.value(), limits);
      VSS_CHECK(!rejected &&
                rejected.status().code() == (std::isfinite(invalid)
                                                 ? ErrorCode::InvalidDomain
                                                 : ErrorCode::NonFiniteInput));
    }
  }
  for (const Scalar invalid : {std::numeric_limits<Scalar>::infinity(),
                               std::numeric_limits<Scalar>::quiet_NaN()}) {
    const std::array<Scalar, 3> invalidAtoms{2.0, invalid, 2.0};
    const auto view =
        ConstVectorView::create(invalidAtoms, invalidAtoms.size());
    VSS_CHECK(view);
    if (view) {
      // A zero weight does not make a nonfinite observation valid.
      const auto rejected = empirical(view.value(), masses.value(), limits);
      VSS_CHECK(!rejected &&
                rejected.status().code() == ErrorCode::NonFiniteInput);
    }
  }
  constexpr std::array<Scalar, 3> zeroWeights{0.0, 0.0, 0.0};
  const auto zeros = ConstVectorView::create(zeroWeights, zeroWeights.size());
  VSS_CHECK(zeros);
  if (zeros) {
    const auto rejected = empirical(values.value(), zeros.value(), limits);
    VSS_CHECK(!rejected &&
              rejected.status().code() == ErrorCode::InvalidDomain);
  }
  const auto limited =
      empirical(values.value(), masses.value(), {11U, 1024U, 100U});
  VSS_CHECK(!limited && limited.status().code() == ErrorCode::ResourceLimit);
}
} // namespace

int main() {
  try {
    empiricalConstructionBoundaries();
  } catch (...) {
    return 1;
  }
}

// VSS-MATH-TRACEABILITY: C059 CASE-C059.grid.empirical.construct
