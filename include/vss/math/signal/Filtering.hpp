#ifndef VSS_MATH_SIGNAL_FILTERING_HPP
#define VSS_MATH_SIGNAL_FILTERING_HPP

#include <cstdint>
#include <span>
#include <utility>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/linear/Structured.hpp>
#include <vss/math/signal/Dependence.hpp>
#include <vss/math/signal/Resampling.hpp>

namespace vss::math::signal {

/// @brief Applies one fixed linear map independently to each series channel.
/// @details The map dimensions must equal the source row count and requested
///          target-time count. Every source row must be valid and finite. The
///          map is called once per channel in increasing channel order; its
///          returned vector must match the target-time count. The output owns
///          the exact target axis, transformed rows, and an all-valid row
///          mask. No cadence is inferred and no covariance is attached.
class LinearSeriesSpec final {
public:
  /// @brief Creates a transform from a linear map and its target time axis.
  LinearSeriesSpec(linear::LinearMap mapping, ConstVectorView targetTimes)
      : transform_(std::move(mapping)), outputTimes_(targetTimes) {}

  /// @brief Returns the fixed linear map.
  [[nodiscard]] const linear::LinearMap& transform() const noexcept {
    return transform_;
  }

  /// @brief Returns the finite, strictly increasing target-time axis.
  [[nodiscard]] ConstVectorView outputTimes() const noexcept {
    return outputTimes_;
  }

private:
  linear::LinearMap transform_;
  ConstVectorView outputTimes_;
};

/// @brief Propagates an input covariance through a fixed linear filter.
/// @details Returns the owned matrix `F Σ Fᵀ`. `F` columns and both axes of
///          `Σ` use the same caller-declared coordinate order. Symmetry and
///          positive-semidefinite validation use the fixed scale-relative
///          policy shared with C122; singular positive-semidefinite support is
///          accepted without projection or jitter. Shape and complete
///          workspace budgets are checked before scanning values. Products
///          use exponent-scaled compensated accumulation; no partial matrix
///          is published. Complexity is O(n³ + mn² + m²n), with bounded
///          O(n² + mn + m²) storage.
/// @param filter Finite `m` by `n` linear operator.
/// @param jointCovariance Finite `n` by `n` covariance in filter-input order.
/// @param limits Simultaneous element and byte ceilings.
/// @return The owned `m` by `m` propagated covariance, or a shape, validation,
///         resource, convergence, or representability failure.
[[nodiscard]] Result<Matrix> filterCovariance(ConstMatrixView filter,
                                              ConstMatrixView jointCovariance,
                                              Limits limits);

/// @brief Applies a fixed linear transform to every channel of a series.
/// @details See `LinearSeriesSpec`. Target times and channel order are
///          preserved exactly; callback errors propagate unchanged, thrown
///          exceptions become `CallbackFailure`, and invalid input support or
///          malformed masks fail without publishing a partial series.
[[nodiscard]] Result<Series>
linearTransformSeries(const SeriesView& series,
                      const LinearSeriesSpec& transform, Limits limits);

/// @brief Selects the retained part of a finite linear convolution.
enum class ConvolutionMode : std::uint8_t {
  /// @brief Return all `n + m - 1` linearly convolved values.
  full,
  /// @brief Return `n` values starting at full index `floor((m - 1) / 2)`.
  same,
  /// @brief Return `n - m + 1` values starting at full index `m - 1`;
  ///        the first input must be at least as long as the second.
  valid
};

/// @brief Computes finite linear convolution using a budget-aware direct or
///        zero-padded FFT path.
/// @details `full` returns indices `[0,n+m-1)`. `same` returns `n` values
///          starting at `floor((m-1)/2)` in the full result. `valid` returns
///          `n-m+1` values starting at `m-1` and requires `n>=m`. Inputs are
///          finite, nonempty, borrowed and never modified. The direct path
///          accumulates overlapping products in increasing first-input index
///          with power-of-two scaling and compensation. The FFT path uses the
///          least power-of-two extent covering the full result and the C049
///          transform APIs; it is selected only when its simultaneous
///          workspace is admitted by `limits` and `n*m > 16*P*(1+log2(P))`.
///          When the FFT workspace is denied but direct output storage fits,
///          the direct path is used. Output is owned. Work is O(n*m) direct
///          or O(P log P) on the certified FFT path; a finite-range fallback
///          may recompute affected outputs directly.
/// @param x First finite sequence of length `n`.
/// @param h Second finite sequence of length `m`.
/// @param mode Full, same, or valid crop.
/// @param limits Output element and simultaneous byte ceilings.
/// @return The selected convolution or a failure without partial output.
///         Empty inputs return `InsufficientSamples`; non-finite operands
///         return `NonFiniteInput`; an unknown mode or invalid valid crop
///         returns `InvalidDomain`; denied storage returns `ResourceLimit`;
///         an unrepresentable finite result returns `NonFiniteResult`.
[[nodiscard]] Result<Vector> convolve(ConstVectorView x, ConstVectorView h,
                                      ConvolutionMode mode, Limits limits);

/// @brief Computes cross-correlation as convolution with the second input
///        reversed.
/// @details Cropping follows `convolve`. Returned lags are unit-spaced and
///          begin at the full crop offset minus `m-1`; values, lags, and
///          overlap counts have identical extents. The full-result overlap
///          count at index `k` is
///          `min(n-1,k)-max(0,k-(m-1))+1`. Same and valid crops retain the
///          corresponding lag origin. No mean subtraction or normalization is
///          applied. Work and accuracy follow `convolve`, and all output
///          arrays are preflighted together against `limits`.
/// @param x First finite sequence of length `n`.
/// @param y Second finite sequence of length `m`.
/// @param mode Full, same, or valid crop.
/// @param limits Value, lag, count, and simultaneous workspace ceilings.
/// @return Owned aligned lag, value, and overlap-count data, or a diagnostic
///         failure without partial output.
[[nodiscard]] Result<LagSeries> correlate(ConstVectorView x, ConstVectorView y,
                                          ConvolutionMode mode, Limits limits);

/// @brief One normalized second-order section for a causal IIR filter.
/// @details The denominator is `1 + a1 z^-1 + a2 z^-2`; `a0` is normalized
///          and is therefore not stored. Sections are applied in caller order.
struct SOS final {
  Scalar b0{}; ///< Feed-forward coefficient for the current input.
  Scalar b1{}; ///< Feed-forward coefficient for the previous input.
  Scalar b2{}; ///< Feed-forward coefficient for the input two samples back.
  Scalar a1{}; ///< Feedback coefficient for the previous output.
  Scalar a2{}; ///< Feedback coefficient for the output two samples back.
};

/// @brief The two delay values for one transposed direct-form-II section.
/// @details `z1` and `z2` are the exact state variables used by the recurrence
///          documented by `iirFilterSOS`.
struct SOSState final {
  Scalar z1{}; ///< First transposed direct-form-II delay.
  Scalar z2{}; ///< Second transposed direct-form-II delay.
};

/// @brief Owns a filter block's rows and the state required by its filter.
/// @details `fir_history` is newest-first and has `taps - 1` entries for a FIR
///          result. `iir_state` has one entry per SOS for an IIR result. The
///          state field for the other filter kind is empty.
struct FilterRun final {
  Vector rows;               ///< Filtered output samples for this block.
  Vector fir_history;        ///< Newest-first FIR state for the next block.
  Array<SOSState> iir_state; ///< Per-section IIR state for the next block.
};

/// @brief Applies a causal FIR filter to one sample block.
/// @param samples Current input block; it is borrowed and never modified.
/// @param taps Finite FIR coefficients in newest-lag-first order.
/// @param history Prior input samples, newest first, exactly `taps.size()-1`.
/// @param limits Output and bounded workspace ceilings.
/// @return Filtered rows and updated history, or a failure with no partial
///         output. Empty blocks preserve valid history. Empty taps return
///         `InsufficientSamples`; malformed state returns
///         `DimensionMismatch`; non-finite inputs and results return
///         `NonFiniteInput` and `NonFiniteResult`; resource refusal returns
///         `ResourceLimit`.
/// @details Each output is the compensated causal dot product of the taps
///          with current samples and the supplied history. The implementation
///          certifies the specified `16u` magnitude-scaled error bound, with
///          one minimum-subnormal allowance per rounded operation. Work is
///          O(NK) and auxiliary storage is O(K), where N is the block length
///          and K is the tap count. Output and state storage are preflighted
///          together against `limits` before allocation.
[[nodiscard]] Result<FilterRun> firFilter(ConstVectorView samples,
                                          ConstVectorView taps,
                                          ConstVectorView history,
                                          Limits limits);

/// @brief Applies a causal cascade of stable second-order IIR sections.
/// @param samples Current input block; it is borrowed and never modified.
/// @param sections Normalized sections in cascade order.
/// @param state One initial `z1`/`z2` pair per section.
/// @param policy Positive finite per-component absolute and relative
///        certification tolerances in `policy.iteration`.
/// @param limits Output and bounded workspace ceilings.
/// @return Filtered rows and updated state, or a failure with no partial
///         output. Stability and finite-block accuracy are both certified.
/// @details Each section satisfies the strict degree-two Schur conditions
///          `1+a1+a2>0`, `1-a1+a2>0`, and `1-a2>0`, evaluated with exact
///          signs on the represented coefficients. Per sample, the recurrence
///          is `y=b0*x+z1`, `z1'=b1*x-a1*y+z2`, and `z2'=b2*x-a2*y`.
///          Directed enclosures certify every output and returned state
///          against the exact recurrence from the supplied state using
///          `abs + rel*abs(reference)`. A block that cannot be certified
///          returns `NoConvergence`; non-finite input or output returns
///          `NonFiniteInput` or `NonFiniteResult`. Empty sections are the
///          identity and require empty state. Work is O(N S), state and
///          enclosure storage is O(S), and output storage is O(N), where N is
///          the block length and S is the section count.
[[nodiscard]] Result<FilterRun> iirFilterSOS(ConstVectorView samples,
                                             std::span<const SOS> sections,
                                             std::span<const SOSState> state,
                                             SolvePolicy policy, Limits limits);

} // namespace vss::math::signal

#endif // VSS_MATH_SIGNAL_FILTERING_HPP
