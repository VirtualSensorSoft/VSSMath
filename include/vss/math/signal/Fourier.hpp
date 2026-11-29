#ifndef VSS_MATH_SIGNAL_FOURIER_HPP
#define VSS_MATH_SIGNAL_FOURIER_HPP

#include <complex>
#include <span>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>

namespace vss::math::signal {

/// @brief Binary64 complex values accepted and returned by Fourier transforms.
using Complex = std::complex<Scalar>;

/// @brief Immutable, non-owning sequence of complex samples.
/// @details The input storage must remain alive and unchanged until the
///          transform returns. No pointer or view into the input is retained.
using ComplexVectorView = std::span<const Complex>;

/// @brief Owning complex transform result with immutable element access.
using ComplexVector = Array<Complex>;

/// @brief Computes the unscaled forward discrete Fourier transform.
/// @details Uses the negative-exponent convention. Radix-2 lengths use an
///          iterative Cooley-Tukey transform; all other positive lengths use
///          Bluestein convolution. The result owns its storage. Inputs are
///          borrowed only for the duration of the call. Storage limits cover
///          output and peak complex workspace, including Bluestein padding.
/// @param samples Finite complex input samples; empty input is rejected.
/// @param limits Per-call output and workspace ceilings.
/// @return The transform, or a diagnostic for invalid input, overflow or an
///         insufficient resource budget.
[[nodiscard]] Result<ComplexVector> fft(ComplexVectorView samples,
                                        Limits limits);

/// @brief Computes the positive-exponent inverse DFT scaled by `1/N`.
/// @param coefficients Finite complex frequency coefficients.
/// @param limits Per-call output and workspace ceilings.
/// @return The inverse transform or a diagnostic failure.
[[nodiscard]] Result<ComplexVector> ifft(ComplexVectorView coefficients,
                                         Limits limits);

/// @brief Computes the unscaled forward DFT of real samples.
/// @details Returns bins from zero through `floor(N/2)`, inclusive. For an
///          odd length the final retained bin may be complex; for an even
///          length the final bin is the real-valued Nyquist coefficient.
/// @param samples Finite real input samples; empty input is rejected.
/// @param limits Per-call output and workspace ceilings.
/// @return The packed nonnegative-frequency spectrum or a diagnostic failure.
[[nodiscard]] Result<ComplexVector> rfft(std::span<const Scalar> samples,
                                         Limits limits);

/// @brief Reconstructs real samples from a one-sided Hermitian spectrum.
/// @details `length` is mandatory because the same packed extent can describe
///          odd and even original lengths. DC and, for even lengths, the
///          Nyquist coefficient must be real within 64 binary64 epsilons of
///          the largest real or imaginary input component.
/// @param bins Packed bins from zero through `floor(length/2)`.
/// @param length Original positive sample count.
/// @param limits Per-call output and workspace ceilings.
/// @return The real inverse transform or a diagnostic failure.
[[nodiscard]] Result<Vector> irfft(ComplexVectorView bins, Index length,
                                   Limits limits);

} // namespace vss::math::signal

#endif // VSS_MATH_SIGNAL_FOURIER_HPP
