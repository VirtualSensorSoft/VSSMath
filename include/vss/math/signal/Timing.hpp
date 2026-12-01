#ifndef VSS_MATH_SIGNAL_TIMING_HPP
#define VSS_MATH_SIGNAL_TIMING_HPP

#include <optional>
#include <span>
#include <vss/math/Interpolation.hpp>
#include <vss/math/linear/Structured.hpp>
#include <vss/math/signal/Filtering.hpp>
#include <vss/math/signal/Series.hpp>
#include <vss/math/signal/Spectral.hpp>
#include <vss/math/statistics/RatioEstimate.hpp>

namespace vss::math::signal {

using linear::LinearMap;
using statistics::VectorDifferential;

/// @brief Weighting and trend policy for an irregular Lomb–Scargle estimate.
/// @details Weight views borrow their storage for this call. `density` is
///          retained for API symmetry with spectral estimates, but irregular
///          Lomb–Scargle has no bandwidth estimate and rejects density mode.
struct PeriodogramSpec final {
  statistics::WeightSpec weights;
  Detrend detrend;
  bool density;
};

/// @brief Borrowed rational or state-space discrete-time system description.
/// @details Exactly one representation is active. The optional state-space
///          views and the section span are borrowed for the duration of the
///          response evaluation.
struct LinearSystem final {
  std::span<const SOS> sections;
  std::optional<ConstMatrixView> state;
  std::optional<ConstVectorView> input;
  std::optional<ConstVectorView> output;
  Scalar direct;
  Scalar delay_samples;
};

/// @brief Owned complex response on the requested angular-frequency grid.
struct FilterResponse final {
  Vector angular_frequency;
  ComplexVector response;
};

/// @brief Computes values and first derivatives for irregular-time linear
///        interpolation while the selected brackets remain fixed.
[[nodiscard]] Result<VectorDifferential>
interpolateTimeDifferential(const SeriesView& series,
                            ConstVectorView targetTimes,
                            const InterpolateSpec& policy, Limits limits);

/// @brief Computes a weighted generalized Lomb–Scargle relative-power grid.
[[nodiscard]] Result<Spectrum> lombScargle(const SeriesView& series,
                                           ConstVectorView frequencies,
                                           const PeriodogramSpec& policy,
                                           Limits limits);

/// @brief Evaluates a stable SOS cascade or state-space frequency response.
[[nodiscard]] Result<FilterResponse>
transferResponse(const LinearSystem& system, ConstVectorView frequencyRadians,
                 Limits limits);

/// @brief Solves a bounded Tikhonov inverse problem using square-root
///        augmented least squares.
[[nodiscard]] Result<Vector>
tikhonovDeconvolve(const LinearMap& response, ConstVectorView observed,
                   const LinearMap& penalty, Scalar lambda, SolvePolicy policy,
                   Limits limits);

} // namespace vss::math::signal

#endif // VSS_MATH_SIGNAL_TIMING_HPP
