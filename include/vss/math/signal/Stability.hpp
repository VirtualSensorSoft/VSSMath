#ifndef VSS_MATH_SIGNAL_STABILITY_HPP
#define VSS_MATH_SIGNAL_STABILITY_HPP

#include <cstdint>
#include <optional>
#include <span>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/signal/Series.hpp>

namespace vss::math::signal {

/// @brief Spacing of the adjacent groups used for Allan deviation.
enum class AllanKind : std::uint8_t { overlapping, nonoverlapping };

/// @brief Estimates in the caller's factor order, including repeated factors.
struct AllanResult final {
  Vector interval;                 ///< Factor times the sampling interval.
  Vector deviation;                ///< Square root of the Allan variance.
  Array<Index> eligible_pairs;     ///< Number of adjacent group pairs.
  std::optional<Matrix> intervals; ///< Disengaged without a confidence model.
};

/// @brief Computes Allan deviation for a complete, uniform single-channel
/// series.
/// @details Compares adjacent means of equally sized groups. Overlapping mode
///          advances by one sample; nonoverlapping mode advances by one group.
///          An empty factor list returns empty estimates after validation.
/// @param series Borrowed finite samples and timestamps with declared cadence.
/// @param factors Positive group sizes, each no greater than half the row
/// count.
/// @param kind Group spacing convention.
/// @param limits Output and workspace ceilings.
/// @return Estimates, or an error for invalid inputs, insufficient samples,
///         nonrepresentable estimates, or insufficient storage.
[[nodiscard]] Result<AllanResult> allanDeviation(const SeriesView& series,
                                                 std::span<const Index> factors,
                                                 AllanKind kind, Limits limits);

} // namespace vss::math::signal

#endif // VSS_MATH_SIGNAL_STABILITY_HPP
