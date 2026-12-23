#ifndef VSS_MATH_UNIFORM_INTERNAL_HPP
#define VSS_MATH_UNIFORM_INTERNAL_HPP

#include <vss/math/probability/Distribution.hpp>

namespace vss::math::probability::detail {
inline Scalar openUnitWord(std::uint64_t word) noexcept {
  const std::uint64_t j = word >> 12U;
  return (static_cast<Scalar>(j) + 0.5) * 0x1.0p-52;
}
inline Scalar openUnit(Rng& rng) noexcept { return openUnitWord(rng.next()); }
} // namespace vss::math::probability::detail

#endif
