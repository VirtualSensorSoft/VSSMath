#include "Test.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/signal/FilterDesign.hpp>

namespace {
using vss::math::Limits;
using vss::math::signal::WindowConvention;
using vss::math::signal::WindowKind;

constexpr Limits ample{.elements = 100000U,
                       .bytes = static_cast<std::size_t>(16U) * 1024U * 1024U,
                       .evaluations =
                           std::numeric_limits<std::uint64_t>::max()};

void checkWindowConventions() {
  const auto symmetric = vss::math::signal::windowCoefficients(
      3U, WindowKind::hann, WindowConvention::symmetric, ample);
  VSS_CHECK(symmetric.hasValue());
  if (symmetric.hasValue()) {
    VSS_CHECK(symmetric.value().size() == 3U);
    VSS_CHECK(std::abs(symmetric.value().at(0U)) <= 1.0e-14);
    VSS_CHECK(std::abs(symmetric.value().at(1U) - 1.0) <= 1.0e-14);
    VSS_CHECK(std::abs(symmetric.value().at(2U)) <= 1.0e-14);
  }

  const auto periodic = vss::math::signal::windowCoefficients(
      3U, WindowKind::hann, WindowConvention::periodic, ample);
  VSS_CHECK(periodic.hasValue());
  if (periodic.hasValue()) {
    VSS_CHECK(periodic.value().size() == 3U);
    VSS_CHECK(std::abs(periodic.value().at(0U)) <= 1.0e-14);
    VSS_CHECK(std::abs(periodic.value().at(1U) - 0.75) <= 1.0e-14);
    VSS_CHECK(std::abs(periodic.value().at(2U) - 0.75) <= 1.0e-14);
  }
}
} // namespace

int main() { // NOLINT(bugprone-exception-escape): test failures use exit
  checkWindowConventions();
}
