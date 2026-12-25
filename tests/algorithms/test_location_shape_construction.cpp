#include "Test.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

void checkLaw(const Result<Distribution>& result, Family family,
              std::span<const Scalar> parameters) {
  VSS_CHECK(result);
  if (!result) {
    return;
  }
  const auto& law = result.value();
  VSS_CHECK(law.family() == family);
  VSS_CHECK(law.measure() == Measure::real_density);
  VSS_CHECK(std::ranges::equal(law.parameters(), parameters));
}

void checkFailure(const Result<Distribution>& result, ErrorCode expected) {
  VSS_CHECK(!result);
  if (!result) {
    VSS_CHECK(result.status().code() == expected);
  }
}

void locationShapeConstruction() {
  for (const Scalar location : {-2.0, 0.0, 2.0}) {
    for (const Scalar scale : {0.25, 1.0, 2.0}) {
      checkLaw(lognormal(location, scale), Family::lognormal,
               std::array{location, scale});
    }
  }
  for (const Scalar scale : {0.5, 1.0, 2.0}) {
    for (const Scalar shape : {-8.0, -1.0, 0.0, 1.0, 8.0}) {
      checkLaw(skewNormal(0.0, scale, shape), Family::skew_normal,
               std::array{0.0, scale, shape});
    }
  }
  for (const Scalar invalidScale : {0.0, -1.0}) {
    checkFailure(lognormal(0.0, invalidScale), ErrorCode::InvalidDomain);
    checkFailure(skewNormal(0.0, invalidScale, 1.0), ErrorCode::InvalidDomain);
  }
  const Scalar infinity = std::numeric_limits<Scalar>::infinity();
  const Scalar nan = std::numeric_limits<Scalar>::quiet_NaN();
  for (const Scalar invalid : {infinity, -infinity, nan}) {
    checkFailure(lognormal(invalid, 1.0), ErrorCode::NonFiniteInput);
    checkFailure(lognormal(0.0, invalid), ErrorCode::NonFiniteInput);
    checkFailure(skewNormal(invalid, 1.0, 0.0), ErrorCode::NonFiniteInput);
    checkFailure(skewNormal(0.0, invalid, 0.0), ErrorCode::NonFiniteInput);
    checkFailure(skewNormal(0.0, 1.0, invalid), ErrorCode::NonFiniteInput);
  }
}
} // namespace

int main() {
  try {
    locationShapeConstruction();
  } catch (...) {
    return 1;
  }
}
