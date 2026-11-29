#ifndef VSS_MATH_SIGNAL_SPECTRAL_HPP
#define VSS_MATH_SIGNAL_SPECTRAL_HPP

#include <cstdint>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>

namespace vss::math::signal {

/// @brief Selects the frequency bins returned by a spectral estimator.
enum class SpectrumSide : std::uint8_t {
  /// @brief Return bins from zero through the nonnegative Nyquist bin.
  one,
  /// @brief Return bins in standard DFT order, including negative frequencies.
  two
};

/// @brief Selects deterministic removal of a trend before windowing.
enum class Detrend : std::uint8_t {
  /// @brief Use the samples unchanged.
  none,
  /// @brief Subtract the arithmetic mean of the segment.
  constant,
  /// @brief Subtract the ordinary least-squares line versus sample index.
  linear
};

/// @brief Configuration shared by Welch power and cross-spectral estimates.
/// @details `window` has exactly `segment` finite coefficients. The window and
///          segment are borrowed only for the duration of the call. The
///          transform extent is at least the segment length; longer extents
///          zero-pad each windowed segment. Complete segments begin at
///          `k * (segment - overlap)` and any final incomplete segment is
///          ignored.
struct WelchSpec final {
  /// @brief Window coefficients, one per input sample in a segment.
  ConstVectorView window;
  /// @brief Number of input samples in each complete segment.
  Index segment;
  /// @brief Number of input samples shared by adjacent segments.
  Index overlap;
  /// @brief FFT extent, which must be at least `segment`.
  Index transform;
  /// @brief One-sided or two-sided output bins.
  SpectrumSide side;
  /// @brief Trend removed independently from each segment before windowing.
  Detrend detrend;
};

/// @brief Owns frequency and power-density results and window metadata.
/// @details `frequencies` and `power` have equal extent and use the same bin
///          order. `step` is the positive frequency spacing. `gain` is the
///          arithmetic mean of the window coefficients. `bandwidth` is the
///          equivalent noise bandwidth and is disengaged when the window has
///          zero coherent gain. The vectors own their storage; callers may
///          modify their own result, but no input view is retained.
struct Spectrum final {
  /// @brief Frequency of each power-density bin in hertz.
  Vector frequencies;
  /// @brief Power spectral density for each frequency bin.
  Vector power;
  /// @brief Positive spacing between adjacent frequency bins.
  Scalar step;
  /// @brief Arithmetic mean of the applied window coefficients.
  Scalar gain;
  /// @brief Equivalent noise bandwidth in hertz, absent for zero gain.
  std::optional<Scalar> bandwidth;
  /// @brief Bin convention used for this result.
  SpectrumSide side;
};

/// @brief Computes a windowed power spectral density for one complete record.
/// @details Detrending precedes windowing. The unscaled real DFT is normalized
///          by `fs * sum(window[j]^2)`. One-sided output doubles only bins
///          whose negative-frequency partner is omitted. Two-sided output is
///          ordered with zero and positive frequencies first, followed by
///          negative frequencies. The result also reports coherent window
///          gain and equivalent noise bandwidth. Work is O(N log N), with
///          bounded scratch and owned result storage.
/// @param samples A nonempty finite sample record, borrowed for this call.
/// @param samplingFrequency Positive finite sample rate in hertz.
/// @param window Finite window coefficients; extent must equal the record.
/// @param side Requested one-sided or two-sided frequency bins.
/// @param detrend Trend policy applied before windowing.
/// @param limits Simultaneous output, FFT-workspace, and scratch ceilings.
/// @return Frequency bins, power density, and window metadata, or a diagnostic
///         failure with no partial result.
[[nodiscard]] Result<Spectrum> periodogram(ConstVectorView samples,
                                           Scalar samplingFrequency,
                                           ConstVectorView window,
                                           SpectrumSide side, Detrend detrend,
                                           Limits limits);

/// @brief Computes an averaged Welch power spectral density estimate.
/// @details Applies the same periodogram normalization independently to each
///          complete windowed segment, then averages segment powers in start
///          order. Incomplete trailing samples do not form a segment. The
///          result metadata describes the shared window and FFT grid. Work is
///          O(K L log L) for K segments and transform extent L, with O(L)
///          scratch and O(L) result storage.
/// @param samples A finite sequence containing at least one complete segment.
/// @param samplingFrequency Positive finite sample rate in hertz.
/// @param policy Window, segment, overlap, FFT length and output policies.
/// @param limits Simultaneous output, FFT-workspace, and scratch ceilings.
/// @return Averaged frequency bins and power density, or a diagnostic failure
///         with no partial result.
[[nodiscard]] Result<Spectrum> welchPSD(ConstVectorView samples,
                                        Scalar samplingFrequency,
                                        const WelchSpec& policy, Limits limits);

} // namespace vss::math::signal

#endif // VSS_MATH_SIGNAL_SPECTRAL_HPP
