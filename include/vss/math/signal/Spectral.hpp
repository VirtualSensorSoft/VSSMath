#ifndef VSS_MATH_SIGNAL_SPECTRAL_HPP
#define VSS_MATH_SIGNAL_SPECTRAL_HPP

#include <cstdint>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/signal/Fourier.hpp>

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

/// @brief Owns Welch cross-spectral and matching auto-spectral densities.
/// @details `frequencies`, `cross`, `xx`, and `yy` have equal extent and share
///          the same bin order. The complex cross-density follows
///          Pxy = E[conj(X) Y] / (fs * sum(window^2)); `xx` and `yy` use the
///          matching power-density normalization. `step`, `gain`, `bandwidth`
///          and `side` describe the shared Welch frequency grid and window.
///          All arrays own their storage; no input view is retained.
struct CrossSpectrum final {
  /// @brief Frequency of each density bin in hertz.
  Vector frequencies;
  /// @brief Complex cross-spectral density with the first input conjugated.
  ComplexVector cross;
  /// @brief Power spectral density of the first input under the same policy.
  Vector xx;
  /// @brief Power spectral density of the second input under the same policy.
  Vector yy;
  /// @brief Positive spacing between adjacent frequency bins.
  Scalar step;
  /// @brief Arithmetic mean of the applied window coefficients.
  Scalar gain;
  /// @brief Equivalent noise bandwidth, absent for zero coherent gain.
  std::optional<Scalar> bandwidth;
  /// @brief Bin convention used for all four arrays.
  SpectrumSide side;
};

/// @brief Returns the arithmetic mean of finite window coefficients.
/// @details The input is borrowed for this call. An empty view reports
///          InsufficientSamples. Signed and all-zero windows are permitted.
///          The exact dyadic sum is accumulated with fixed-size scratch so
///          cancellation is not mistaken for a zero sum. Work is O(N),
///          storage is O(1).
/// @param window Finite window coefficients.
/// @return The representable arithmetic mean or a diagnostic failure.
[[nodiscard]] Result<Scalar> windowGain(ConstVectorView window);

/// @brief Returns the equivalent noise bandwidth of finite window samples.
/// @details Computes fs * sum(w_i^2) / sum(w_i)^2 without an arbitrary
///          near-zero-gain cutoff. The exact window sum distinguishes true
///          zero coherent gain from cancellation; the energy and final ratio
///          are evaluated with scaling. Positive underflow rounds normally.
///          Work is O(N), storage is O(1) except for a fixed-size exact
///          accumulator bounded by the Scalar representation and Index range.
/// @param window Finite window coefficients, borrowed only for this call.
/// @param samplingFrequency Positive finite sample rate in hertz.
/// @return Nonnegative bandwidth in hertz, or InvalidDomain for exact zero
///         gain and nonpositive rates, NonFiniteInput for non-finite inputs,
///         InsufficientSamples for an empty window, or NonFiniteResult when
///         the positive result exceeds Scalar range.
[[nodiscard]] Result<Scalar> equivalentNoiseBandwidth(ConstVectorView window,
                                                      Scalar samplingFrequency);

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

/// @brief Computes Welch cross-spectral and matching auto-spectral densities.
/// @details Both records use the same complete segments, detrending, window,
///          FFT extent, one- or two-sided bin convention and sample rate.
///          For each segment Pxy uses `conj(X) * Y`; real-input one-sided
///          interior bins are doubled, while DC and even Nyquist are not.
///          Segment estimates are averaged in start order. This operation
///          does not infer clock alignment between records. Work is
///          O(K L log L) for K segments and transform extent L, with O(L)
///          scratch plus owned output. The limits cover output, accumulators
///          and transform scratch.
/// @param x First finite real record, borrowed only for this call.
/// @param y Second finite real record of equal extent, borrowed only for this
///          call.
/// @param samplingFrequency Positive finite sample rate in hertz.
/// @param policy Shared Welch window, segment, overlap, transform and output
///          policies.
/// @param limits Simultaneous output, accumulator, FFT-workspace and scratch
///          ceilings.
/// @return Cross density, both auto densities and frequency metadata, or a
///         diagnostic failure with no partial result.
[[nodiscard]] Result<CrossSpectrum>
crossSpectrum(ConstVectorView x, ConstVectorView y, Scalar samplingFrequency,
              const WelchSpec& policy, Limits limits);

/// @brief Computes magnitude-squared coherence for every cross-spectrum bin.
/// @details Uses `abs(Pxy)^2 / (Pxx * Pyy)`. Every bin must have strictly
///          positive auto-spectral powers. Roundoff within 64 binary64
///          epsilons above one is clamped to one; a material violation of the
///          Cauchy-Schwarz bound is rejected as InvalidDomain.
/// @param xy Cross-spectrum with matching, finite arrays and positive powers.
/// @param limits Output vector element and byte ceilings.
/// @return Coherence values in the same bin order, or a diagnostic failure.
[[nodiscard]] Result<Vector> coherence(const CrossSpectrum& xy, Limits limits);

} // namespace vss::math::signal

#endif // VSS_MATH_SIGNAL_SPECTRAL_HPP
