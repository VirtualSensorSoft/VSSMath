#ifndef VSS_MATH_SIGNAL_WAVELET_HPP
#define VSS_MATH_SIGNAL_WAVELET_HPP

#include <cstdint>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/signal/TimeFrequency.hpp>

namespace vss::math::signal {

/// @brief Orthonormal filter bank supported by the discrete wavelet transform.
enum class WaveletKind : std::uint8_t {
  /// @brief Two-tap Haar (one vanishing moment) filter bank.
  haar,
  /// @brief Four-tap Daubechies filter bank with two vanishing moments.
  daubechies_four
};

/// @brief Selects a wavelet family, boundary extension, and decomposition
/// depth.
/// @details Levels are stored from finest to coarsest. At every requested
///          level the unpadded input extent must be at least the filter length.
///          Only periodic and symmetric extension are supported by C084.
struct WaveletSpec final {
  /// @brief Selected orthonormal analysis/synthesis filter bank.
  WaveletKind kind;
  /// @brief Odd-length completion rule; even-length stages are unchanged.
  Extension extension;
  /// @brief Number of successive approximation/detail decompositions.
  Index levels;
};

/// @brief Owns a multilevel discrete wavelet decomposition and its inverse
/// grid.
/// @details `details[i]` and `input_lengths[i]` describe level `i`, in
///          fine-to-coarse order. `approximation` is the final low-pass band.
///          The saved specification and original per-level lengths allow the
///          inverse to validate the band tree and trim odd-length extension
///          samples. All arrays own their values; no input view is retained.
struct WaveletBands final {
  /// @brief Coarsest approximation coefficients.
  Vector approximation;
  /// @brief Detail bands ordered from finest to coarsest.
  Array<Vector> details;
  /// @brief Unpadded input extent at each corresponding decomposition level.
  Array<Extent> input_lengths;
  /// @brief Transform settings required to reconstruct this decomposition.
  WaveletSpec spec;
};

/// @brief Computes a bounded multilevel discrete wavelet transform.
/// @details Haar uses h=(1,1)/sqrt(2). Daubechies-four uses
///          h=(1+sqrt(3),3+sqrt(3),3-sqrt(3),1-sqrt(3))/(4sqrt(2)). For
///          either filter, g[k]=(-1)^k h[L-1-k]. Each stage computes
///          a[j]=sum_k h[k]x[(2j+k) mod m] and
///          d[j]=sum_k g[k]x[(2j+k) mod m], then feeds `a` to the next
///          stage. `m` is the even stage extent. If the input extent is odd,
///          periodic mode appends the first sample and symmetric mode appends
///          the last sample. Zero-level transforms copy the finite input into
///          `approximation` and have no detail bands. Inputs are borrowed only
///          for the call; all returned coefficients and extent metadata own
///          their storage. Work is O(NL) across the pyramid and storage is
///          O(N), where L is the selected filter length. Output and peak
///          temporary storage are preflighted against `Limits`; no callback
///          is used, so `Limits::evaluations` is not consumed.
/// @param samples Finite real samples to decompose.
/// @param spec Supported wavelet family, boundary extension, and level count.
/// @param limits Per-call element and byte ceilings.
/// @return Owned approximation, detail bands, and inverse metadata, or a
///         diagnostic without a partial result.
[[nodiscard]] Result<WaveletBands> dwt(ConstVectorView samples,
                                       const WaveletSpec& spec, Limits limits);

/// @brief Reconstructs the original finite sequence from its wavelet bands.
/// @details Validates the complete level tree, family, extension, extents, and
///          coefficient finiteness before allocation. It applies the transpose
///          of each cyclic orthogonal analysis bank in reverse level order and
///          discards the appended odd-length sample. Synthesis sums use
///          scaled arithmetic to avoid overflowing intermediate partial sums.
///          Output and peak working storage are preflighted against `Limits`.
///          Work is O(NL) and auxiliary storage is O(N). No partial sequence
///          is returned on failure.
/// @param bands Owned decomposition coefficients and reconstruction metadata.
/// @param limits Per-call element and byte ceilings.
/// @return Reconstructed samples, or a diagnostic without partial output.
[[nodiscard]] Result<Vector> idwt(const WaveletBands& bands, Limits limits);

} // namespace vss::math::signal

#endif // VSS_MATH_SIGNAL_WAVELET_HPP
