#ifndef VSS_MATH_SIGNAL_FILTER_DESIGN_HPP
#define VSS_MATH_SIGNAL_FILTER_DESIGN_HPP

#include <cstdint>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/signal/Spectral.hpp>
#include <vss/math/signal/Timing.hpp>

namespace vss::math::signal {
/// @brief Three-term window families supported for FIR design.
enum class WindowKind : std::uint8_t { hann, hamming, blackman };
/// @brief Endpoint convention used when constructing a finite window.
enum class WindowConvention : std::uint8_t { symmetric, periodic };
/// @brief Selects a low-pass, high-pass, or band-pass FIR response.
enum class BandKind : std::uint8_t { low, high, pass };

/// @brief Cutoff frequencies for a windowed-sinc FIR design.
/// @details Frequencies are in cycles per sample. `high` is absent for low-
///          and high-pass designs and required for band-pass designs.
struct BandSpec final {
  /// @brief Low-pass, high-pass, or band-pass response kind.
  BandKind kind{BandKind::low};
  /// @brief Cutoff or lower cutoff in cycles per sample.
  Scalar low{0.0};
  /// @brief Optional upper band-pass cutoff in cycles per sample.
  std::optional<Scalar> high;
};
/// @brief Builds Hann, Hamming, or Blackman window coefficients.
/// @details The result owns its storage. Symmetric windows repeat both end
///          values; periodic windows use the record length as the denominator.
///          Work and storage are O(length). The element and byte limits are
///          checked before allocation.
[[nodiscard]] Result<Vector> windowCoefficients(Index length, WindowKind kind,
                                                WindowConvention convention,
                                                Limits limits);
/// @brief Designs a unit-reference-gain, linear-phase windowed-sinc FIR.
/// @details Requires an odd positive tap count and a finite symmetric borrowed
///          window of exactly that length. Paired window entries within the
///          documented tolerance are averaged so output taps are exactly
///          symmetric. The returned vector owns all taps; no input is retained.
///          Work is O(length) and output storage is preflighted against limits.
[[nodiscard]] Result<Vector> designWindowedFIR(Index length,
                                               const BandSpec& band,
                                               ConstVectorView window,
                                               Limits limits);
/// @brief Estimates output/input transfer values from a cross spectrum.
/// @details Uses the C051 conjugate-input cross-spectrum convention and divides
///          by the input auto-power. Frequencies are strictly increasing cycles
///          per time unit; output angular frequencies are radians per time
///          unit. A zero input-power bin fails the whole result because the
///          response has no validity mask. Inputs are borrowed and outputs are
///          owned. Work and storage are O(N), with simultaneous outputs and
///          scratch checked against limits before allocation.
[[nodiscard]] Result<FilterResponse>
estimateTransfer(const CrossSpectrum& inputOutput, Limits limits);
} // namespace vss::math::signal

#endif
