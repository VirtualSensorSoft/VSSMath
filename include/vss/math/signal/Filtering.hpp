#ifndef VSS_MATH_SIGNAL_FILTERING_HPP
#define VSS_MATH_SIGNAL_FILTERING_HPP

#include <span>
#include <vss/math/Array.hpp>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/linear/SolvePolicy.hpp>

namespace vss::math::signal {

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
///          documented by @ref iirFilterSOS.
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
