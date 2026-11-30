#ifndef VSS_MATH_SIGNAL_RESAMPLING_HPP
#define VSS_MATH_SIGNAL_RESAMPLING_HPP

#include <cstdint>
#include <optional>
#include <vss/math/Array.hpp>
#include <vss/math/Interpolation.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/signal/Series.hpp>
#include <vss/math/signal/TimeFrequency.hpp>

namespace vss::math::signal {

/// @brief Owned output of an interpolation or rational resampling operation.
/// @details `times` contains one strictly increasing finite timestamp per row
///          of `rows`. `valid` has one binary byte per row; invalid rows own
///          positive-zero placeholders and are never interpreted as data.
///          `uniform_step` is populated only when the operation constructs a
///          uniform output grid. All fields own their storage and are
///          independent of the source view after return.
struct Series final {
  Vector times;              ///< Acquisition-time axis, aligned with `rows`.
  Matrix rows;               ///< Row-major observations; columns are channels.
  Array<std::uint8_t> valid; ///< Empty only for the empty output.
  std::optional<Scalar> uniform_step; ///< Output cadence, if uniform.
};

/// @brief Rational polyphase resampling and certified response limits.
/// @details `up` and `down` specify the requested rate ratio before gcd
///          reduction. `taps` is borrowed for the duration of the call and
///          must be a finite, odd-length, exactly symmetric FIR prototype.
///          Passband and stopband edges use cycles per prototype tap rate.
///          The implementation certifies the complete response bands; a
///          frequency grid alone is not a certificate. The boundary policy
///          defines how samples beyond the source series are treated.
struct ResampleSpec final {
  Index up;             ///< Positive interpolation factor.
  Index down;           ///< Positive decimation factor.
  ConstVectorView taps; ///< Borrowed symmetric odd-length FIR prototype.
  Extension boundary;   ///< Zero, periodic, symmetric, or reject extension.
  Scalar passband_end;  ///< Inclusive passband frequency in [0, 1/2).
  Scalar
      stopband_start; ///< Inclusive stopband frequency in (passband_end,1/2].
  Scalar max_ripple;  ///< Maximum absolute passband magnitude error from one.
  Scalar max_stopband_gain; ///< Maximum absolute stopband response magnitude.
};

/// @brief Resamples a uniformly sampled multichannel series by a rational rate.
/// @details Reduces `up/down` to coprime U/D, evaluates the centered
///          polyphase FIR without materializing inserted zeros, and produces
///          timestamps spaced by source cadence times D/U. Missing source
///          support and boundary extension follow the C054 contract. Input
///          views remain borrowed; the returned series owns times, samples,
///          and validity. Response-band certification and output/workspace
///          limits are completed before publishing any output.
/// @param source Finite timestamped rows with a declared uniform cadence.
/// @param spec Rational rate, FIR, response bands, and boundary policy.
/// @param limits Simultaneous output, certificate, and workspace ceilings.
/// @return Owned resampled output, or a diagnostic without partial output.
[[nodiscard]] Result<Series> resample(const SeriesView& source,
                                      const ResampleSpec& spec, Limits limits);
/// @brief Applies a centered anti-alias FIR before integer-rate decimation.
/// @details This is the restricted `U=1` C054 operation. It uses reject
///          boundaries, verifies the fixed DC and anti-alias response
///          contract, and emits timestamps at `factor` times the source
///          cadence. A factor of one requires no stopband attenuation.
/// @param source Finite uniformly sampled multichannel input.
/// @param factor Positive integer decimation factor.
/// @param antiAliasTaps Borrowed odd symmetric finite FIR prototype.
/// @param limits Simultaneous output, certificate, and workspace ceilings.
/// @return Owned decimated output, or a diagnostic without partial output.
[[nodiscard]] Result<Series> decimate(const SeriesView& source, Index factor,
                                      ConstVectorView antiAliasTaps,
                                      Limits limits);
/// @brief Interpolates a timestamped series onto an irregular target grid.
/// @details Exact source knots copy their row independently of adjacent
///          validity. Interior values use the immediately adjacent pair;
///          invalid support or a gap wider than `maximum_gap` produces an
///          invalid row containing positive-zero placeholders. Outside the
///          source domain, reject, hold, and linear policies are available.
///          Linear extrapolation uses the nearest segment and the same mask
///          and gap rules. The output preserves target timestamps exactly and
///          has no declared uniform cadence.
/// @param source Borrowed source series; its declared cadence is not used.
/// @param targets Finite strictly increasing requested times.
/// @param policy Extrapolation and optional positive maximum interval width.
/// @param limits Output and simultaneous mask-storage ceilings.
/// @return Owned target-grid output, or a failure with no partial series.
[[nodiscard]] Result<Series> interpolateIrregular(const SeriesView& source,
                                                  ConstVectorView targets,
                                                  const InterpolateSpec& policy,
                                                  Limits limits);

} // namespace vss::math::signal

#endif // VSS_MATH_SIGNAL_RESAMPLING_HPP
