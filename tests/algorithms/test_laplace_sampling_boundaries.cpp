#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vss/math/Core.hpp>

namespace {
using namespace vss::math;

enum class Family : std::uint8_t { laplace, logistic };
struct StreamReference {
  Family family;
  Scalar a;
  Scalar b;
  std::uint64_t seed;
  std::array<Scalar, 4> prefix;
  std::array<Scalar, 15> bounds;
  std::uint64_t next;
};

#include "LocationScaleStreamReferences.inc"

void checkLaplaceBoundaries() {
  for (const auto& reference : streams) {
    if (reference.family != Family::laplace) {
      continue;
    }
    for (std::size_t i = 0; i < reference.bounds.size(); ++i) {
      const Scalar z = (reference.bounds.at(i) - reference.a) / reference.b;
      const Scalar expected = static_cast<Scalar>(i + 1U) / 16;
      const Scalar cdf = z <= 0 ? 0.5 * std::exp(z) : 1 - 0.5 * std::exp(-z);
      VSS_CHECK(std::abs(cdf - expected) <= 2e-14);
    }
  }
}
} // namespace

int main() { checkLaplaceBoundaries(); }
