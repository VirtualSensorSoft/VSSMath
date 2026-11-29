#ifndef VSS_MATH_SIGNAL_TIME_FREQUENCY_HPP
#define VSS_MATH_SIGNAL_TIME_FREQUENCY_HPP

#include <cstdint>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/linear/Complex.hpp>

namespace vss::math::signal {

/// @brief Boundary policy available to discrete signal transforms.
/// @details C083 implements `zero` extension and full-frame `reject` mode.
///          Other enumerators are reserved for signal operations with their
///          own accepted contracts and are rejected by C083.
enum class Extension : std::uint8_t {
  /// @brief Starts frames while their first sample is inside the input and
  ///        zero-fills the remainder of a final partial frame.
  zero,
  /// @brief Reserved for operations whose contract defines periodic extension.
  periodic,
  /// @brief Reserved for operations whose contract defines symmetric extension.
  symmetric,
  /// @brief Uses complete frames only; inverse reconstruction requires
  /// coverage.
  reject
};

/// @brief Input policy for a short-time Fourier transform.
/// @details `window` is borrowed for the duration of `stft`; the returned
///          FrameSpectrum owns a copy. Frames start at `k * hop`. `fft_length`
///          may exceed the window length and the extra FFT input is zero.
struct FrameSpec final {
  /// @brief Finite real analysis window; it must contain a nonzero coefficient.
  ConstVectorView window;
  /// @brief Positive distance between adjacent frame starts.
  Index hop;
  /// @brief DFT extent, which must be at least the window extent.
  Index fft_length;
  /// @brief Full-frame or zero-padded final-frame policy.
  Extension extension;
};

/// @brief Owned short-time Fourier transform and reconstruction metadata.
/// @details `frames` has one row per frame and `fft_length` columns in normal
///          DFT order. `window` and all complex coefficients are owned. The
///          input's original length and frame policy are retained so `istft`
///          can validate the grid and reconstruct exactly that extent.
struct FrameSpectrum final {
  /// @brief Row-major complex DFT coefficients, one complete FFT row per frame.
  linear::ComplexMatrix frames;
  /// @brief Owned copy of the finite real analysis window.
  Vector window;
  /// @brief Distance between adjacent frame starts.
  Index hop;
  /// @brief DFT length and frame-column extent.
  Index fft_length;
  /// @brief Original real input extent.
  Index original_length;
  /// @brief Extension mode used to construct the frame grid.
  Extension extension;
};

/// @brief Computes the short-time Fourier transform of a real sequence.
/// @details Frames begin in increasing `k * hop` order. `Extension::reject`
///          includes only complete windows; `Extension::zero` includes every
///          start strictly before the input end and zero-fills positions past
///          that end. Each windowed frame is zero-padded to `fft_length` and
///          transformed with C049's negative-exponent DFT convention. Empty
///          input yields zero rows while preserving the zero original length.
///          Work is O(K F log(F+1)); owned frame storage is O(KF), with
///          O(F) transform scratch. All input views are borrowed only for this
///          call and the returned window and coefficient arrays own storage.
/// @param samples Finite real input samples.
/// @param spec Finite nonzero window, positive hop, FFT extent, and extension.
/// @param limits Simultaneous frame output, copied-window, and FFT workspace
///        ceilings.
/// @return An owned frame spectrum, or a diagnostic without partial output.
[[nodiscard]] Result<FrameSpectrum> stft(ConstVectorView samples,
                                         const FrameSpec& spec, Limits limits);

/// @brief Reconstructs a real sequence by inverse-transform overlap-add.
/// @details Validates metadata, frame extents, finite coefficients, and
///          conjugate symmetry before reconstructing. The first window-length
///          samples of each inverse row are multiplied by the analysis window
///          and overlap-added. Each original sample is divided by the sum of
///          contributing squared window coefficients. No positive absolute
///          coverage threshold is used. If any requested sample has no
///          nonzero contributing coefficient, the operation fails without a
///          partial result. Work is O(K F log(F+1) + KW), with O(N) output and
///          overlap state plus C049's bounded FFT workspace.
/// @param spectrum Owned frames and original grid metadata.
/// @param limits Output, overlap state, and FFT workspace ceilings.
/// @return An owned real sequence with the recorded original length, or a
///         diagnostic without partial output.
[[nodiscard]] Result<Vector> istft(const FrameSpectrum& spectrum,
                                   Limits limits);

} // namespace vss::math::signal

#endif // VSS_MATH_SIGNAL_TIME_FREQUENCY_HPP
