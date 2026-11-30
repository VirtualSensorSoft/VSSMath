#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <vss/math/Array.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/signal/Resampling.hpp>

namespace vss::math::signal {

Result<Series> interpolateIrregular(const SeriesView& source,
                                    ConstVectorView targets,
                                    const InterpolateSpec& policy,
                                    Limits limits) {
  const Index n = source.times().size();
  const Index m = targets.size();
  const Index d = source.rows().columns();
  if (source.rows().rows() != n || d == 0U ||
      (!source.valid().empty() && source.valid().size() != n))
    return Result<Series>::failure(ErrorCode::DimensionMismatch,
                                   "invalid source shape");
  if (static_cast<unsigned>(policy.extrapolation) >
      static_cast<unsigned>(Extrapolation::linear))
    return Result<Series>::failure(ErrorCode::InvalidDomain,
                                   "unknown extrapolation policy");
  if (policy.maximum_gap &&
      (!std::isfinite(*policy.maximum_gap) || *policy.maximum_gap <= 0.0))
    return Result<Series>::failure(ErrorCode::InvalidDomain,
                                   "maximum gap must be finite and positive");
  if (m != 0U && n == 0U)
    return Result<Series>::failure(ErrorCode::InsufficientSamples,
                                   "nonempty targets need source samples");
  const auto max = std::numeric_limits<Index>::max();
  if (d + 1U < d || m > max / (d + 1U))
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "interpolation output extent overflow");
  const Index outputScalars = m * (d + 1U);
  if (outputScalars > limits.elements || m > limits.elements - outputScalars)
    return Result<Series>::failure(
        ErrorCode::ResourceLimit, "interpolation output exceeds element limit");
  constexpr Index scalarBytes = sizeof(Scalar);
  if (outputScalars > limits.bytes / scalarBytes ||
      m > (limits.bytes - outputScalars * scalarBytes) / 2U)
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "interpolation output exceeds limits");
  for (Index i = 0; i < n; ++i) {
    if (!std::isfinite(source.times().at(i)))
      return Result<Series>::failure(ErrorCode::NonFiniteInput,
                                     "source times must be finite");
    if (i && !(source.times().at(i) > source.times().at(i - 1)))
      return Result<Series>::failure(ErrorCode::InvalidDomain,
                                     "source times must increase");
    if (!source.valid().empty() && source.valid()[i] > 1U)
      return Result<Series>::failure(ErrorCode::InvalidDomain,
                                     "validity mask must be binary");
    if (source.valid().empty() || source.valid()[i])
      for (Index j = 0; j < d; ++j)
        if (!std::isfinite(source.rows().at(i, j)))
          return Result<Series>::failure(ErrorCode::NonFiniteInput,
                                         "valid source values must be finite");
  }
  for (Index i = 0; i < m; ++i) {
    if (!std::isfinite(targets.at(i)))
      return Result<Series>::failure(ErrorCode::NonFiniteInput,
                                     "target times must be finite");
    if (i && !(targets.at(i) > targets.at(i - 1)))
      return Result<Series>::failure(ErrorCode::InvalidDomain,
                                     "target times must increase");
  }
  try {
    Series out{Vector(targets.size()), Matrix(m, d), Array<std::uint8_t>{},
               std::nullopt};
    std::vector<std::uint8_t> mask(m, 0U);
    for (Index r = 0; r < m; ++r) {
      const double t = targets.at(r);
      out.times.at(r) = t;
      auto it = source.times().data();
      if (n != 0U)
        it = std::lower_bound(source.times().data(), source.times().data() + n,
                              t);
      Index hi = static_cast<Index>(it - source.times().data());
      Index lo = hi;
      if (hi < n && source.times().at(hi) == t) {
        lo = hi;
      } else if (hi > 0U && hi < n) {
        lo = hi - 1U;
      } else {
        if (policy.extrapolation == Extrapolation::reject)
          return Result<Series>::failure(ErrorCode::InvalidDomain,
                                         "target outside interpolation domain");
        if (policy.extrapolation == Extrapolation::hold) {
          lo = hi == 0U ? 0U : n - 1U;
          hi = lo;
        } else if (policy.extrapolation == Extrapolation::linear && n >= 2U) {
          if (hi == 0U) {
            lo = 0U;
            hi = 1U;
          } else {
            hi = n - 1U;
            lo = n - 2U;
          }
        } else {
          return Result<Series>::failure(
              ErrorCode::InsufficientSamples,
              "linear extrapolation needs two samples");
        }
      }
      const long double gap =
          hi == lo ? 0.0L
                   : static_cast<long double>(source.times().at(hi)) -
                         static_cast<long double>(source.times().at(lo));
      if (hi != lo && policy.maximum_gap &&
          gap > static_cast<long double>(*policy.maximum_gap))
        continue;
      if ((!source.valid().empty() &&
           (!source.valid()[lo] || !source.valid()[hi])))
        continue;
      long double f = 0.0L;
      if (hi != lo)
        f = (static_cast<long double>(t) - source.times().at(lo)) / gap;
      bool good = true;
      for (Index c = 0; c < d; ++c) {
        long double v =
            (1.0L - f) * static_cast<long double>(source.rows().at(lo, c)) +
            f * static_cast<long double>(source.rows().at(hi, c));
        if (!std::isfinite(v) ||
            std::abs(v) > std::numeric_limits<double>::max()) {
          good = false;
          break;
        }
        out.rows.at(r, c) = static_cast<double>(v);
      }
      if (!good)
        return Result<Series>::failure(ErrorCode::NonFiniteResult,
                                       "interpolated value is not finite");
      mask[r] = 1U;
    }
    auto owned = Array<std::uint8_t>::copy(mask, limits);
    if (!owned)
      return Result<Series>::failure(owned.status().code(),
                                     std::string(owned.status().message()));
    out.valid = std::move(owned).value();
    return Result<Series>::success(std::move(out));
  } catch (const std::bad_alloc&) {
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "interpolation allocation failed");
  } catch (const std::length_error&) {
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "interpolation extent unavailable");
  }
}

Result<Series> resample(const SeriesView&, const ResampleSpec&, Limits) {
  return Result<Series>::failure(ErrorCode::InvalidDomain, "not implemented");
}
Result<Series> decimate(const SeriesView&, Index, ConstVectorView, Limits) {
  return Result<Series>::failure(ErrorCode::InvalidDomain, "not implemented");
}
} // namespace vss::math::signal
