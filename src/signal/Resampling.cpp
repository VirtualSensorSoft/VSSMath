#include "detail/ExactInteger.hpp"
#include "detail/ResponseCertificate.hpp"
#include "vss/math/Core.hpp"
#include "vss/math/Interpolation.hpp"
#include "vss/math/Limits.hpp"
#include "vss/math/Result.hpp"
#include "vss/math/Vector.hpp"
#include "vss/math/VectorView.hpp"
#include "vss/math/signal/Series.hpp"
#include "vss/math/signal/TimeFrequency.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <vss/math/Array.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/signal/Resampling.hpp>

namespace vss::math::signal {
namespace {
using ByteWorkspace =
    std::vector<std::uint8_t, detail::CountedAllocator<std::uint8_t>>;
using LongDoubleWorkspace =
    std::vector<long double, detail::CountedAllocator<long double>>;

detail::CertificateBudget makeWorkspaceBudget(Limits limits,
                                              Index reservedElements,
                                              Index reservedBytes) {
  return detail::CertificateBudget(limits.bytes - reservedBytes,
                                   limits.elements - reservedElements);
}
} // namespace

Result<Series> interpolateIrregular(const SeriesView& source,
                                    ConstVectorView targets,
                                    const InterpolateSpec& policy,
                                    Limits limits) {
  const Index n = source.times().size();
  const Index m = targets.size();
  const Index d = source.rows().columns();
  if (source.rows().rows() != n || d == 0U ||
      (!source.valid().empty() && source.valid().size() != n)) {
    return Result<Series>::failure(ErrorCode::DimensionMismatch,
                                   "invalid source shape");
  }
  if (static_cast<unsigned>(policy.extrapolation) >
      static_cast<unsigned>(Extrapolation::linear)) {
    return Result<Series>::failure(ErrorCode::InvalidDomain,
                                   "unknown extrapolation policy");
  }
  if (policy.maximum_gap &&
      (!std::isfinite(*policy.maximum_gap) || *policy.maximum_gap <= 0.0)) {
    return Result<Series>::failure(ErrorCode::InvalidDomain,
                                   "maximum gap must be finite and positive");
  }
  if (m != 0U && n == 0U) {
    return Result<Series>::failure(ErrorCode::InsufficientSamples,
                                   "nonempty targets need source samples");
  }
  const auto max = std::numeric_limits<Index>::max();
  if (d + 1U < d || m > max / (d + 1U)) {
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "interpolation output extent overflow");
  }
  const Index outputScalars = m * (d + 1U);
  if (m > (max - outputScalars) / 2U ||
      outputScalars + (2U * m) > limits.elements) {
    return Result<Series>::failure(
        ErrorCode::ResourceLimit, "interpolation output exceeds element limit");
  }
  constexpr Index scalarBytes = sizeof(Scalar);
  if (outputScalars > limits.bytes / scalarBytes ||
      m > (limits.bytes - outputScalars * scalarBytes) / 2U) {
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "interpolation output exceeds limits");
  }
  for (Index i = 0; i < n; ++i) {
    if (!std::isfinite(source.times().at(i))) {
      return Result<Series>::failure(ErrorCode::NonFiniteInput,
                                     "source times must be finite");
    }
    if ((i != 0U) && !(source.times().at(i) > source.times().at(i - 1))) {
      return Result<Series>::failure(ErrorCode::InvalidDomain,
                                     "source times must increase");
    }
    if (!source.valid().empty() && source.valid()[i] > 1U) {
      return Result<Series>::failure(ErrorCode::InvalidDomain,
                                     "validity mask must be binary");
    }
    if (source.valid().empty() || (source.valid()[i] != 0U)) {
      for (Index j = 0; j < d; ++j) {
        if (!std::isfinite(source.rows().at(i, j))) {
          return Result<Series>::failure(ErrorCode::NonFiniteInput,
                                         "valid source values must be finite");
        }
      }
    }
  }
  for (Index i = 0; i < m; ++i) {
    if (!std::isfinite(targets.at(i))) {
      return Result<Series>::failure(ErrorCode::NonFiniteInput,
                                     "target times must be finite");
    }
    if ((i != 0U) && !(targets.at(i) > targets.at(i - 1))) {
      return Result<Series>::failure(ErrorCode::InvalidDomain,
                                     "target times must increase");
    }
  }
  try {
    auto workspaceBudget = makeWorkspaceBudget(
        limits, outputScalars + m, (outputScalars * scalarBytes) + m);
    Series out{.times = Vector(targets.size()),
               .rows = Matrix(m, d),
               .valid = Array<std::uint8_t>{},
               .uniform_step = std::nullopt};
    ByteWorkspace mask(m, 0U,
                       detail::CountedAllocator<std::uint8_t>(workspaceBudget));
    for (Index r = 0; r < m; ++r) {
      const double t = targets.at(r);
      out.times.at(r) = t;
      Index first = 0U;
      Index last = n;
      while (first < last) {
        const Index middle = first + ((last - first) / 2U);
        if (source.times().at(middle) < t) {
          first = middle + 1U;
        } else {
          last = middle;
        }
      }
      Index hi = first;
      const bool exactKnot = hi < n && source.times().at(hi) == t;
      Index lo = exactKnot || hi == n ? hi : hi - 1U;
      if (!exactKnot && (hi == 0U || hi == n)) {
        if (policy.extrapolation == Extrapolation::reject) {
          return Result<Series>::failure(ErrorCode::InvalidDomain,
                                         "target outside interpolation domain");
        }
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
          gap > static_cast<long double>(*policy.maximum_gap)) {
        continue;
      }
      if ((!source.valid().empty() &&
           ((source.valid()[lo] == 0U) || (source.valid()[hi] == 0U)))) {
        continue;
      }
      long double f = 0.0L;
      if (hi != lo) {
        f = (static_cast<long double>(t) - source.times().at(lo)) / gap;
      }
      bool good = true;
      for (Index c = 0; c < d; ++c) {
        long double const v =
            ((1.0L - f) * static_cast<long double>(source.rows().at(lo, c))) +
            (f * static_cast<long double>(source.rows().at(hi, c)));
        if (!std::isfinite(v) ||
            std::abs(v) > std::numeric_limits<double>::max()) {
          good = false;
          break;
        }
        out.rows.at(r, c) = static_cast<double>(v);
      }
      if (!good) {
        return Result<Series>::failure(ErrorCode::NonFiniteResult,
                                       "interpolated value is not finite");
      }
      mask[r] = 1U;
    }
    auto owned = Array<std::uint8_t>::copy(
        std::span<const std::uint8_t>{mask.data(), mask.size()}, limits);
    if (!owned) {
      return Result<Series>::failure(owned.status().code(),
                                     std::string(owned.status().message()));
    }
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

namespace {
Result<Series> filterSeries(const SeriesView& source, Index up, Index down,
                            ConstVectorView taps, Extension boundary,
                            Limits limits, Scalar passbandEnd,
                            Scalar stopbandStart, Scalar maxRipple,
                            Scalar maxStopbandGain, bool checkStop) {
  const Index n = source.times().size();
  const Index d = source.rows().columns();
  const Index l = taps.size();
  const auto uniformStep = source.uniformStep();
  if (!uniformStep.has_value()) {
    return Result<Series>::failure(ErrorCode::InvalidDomain,
                                   "uniform series cadence is required");
  }
  const Scalar sourceStep = uniformStep.value();
  if (!std::isfinite(sourceStep) || sourceStep <= 0.0 ||
      source.rows().rows() != n || d == 0U ||
      (!source.valid().empty() && source.valid().size() != n)) {
    return Result<Series>::failure(ErrorCode::InvalidDomain,
                                   "invalid uniform series");
  }
  if ((up == 0U) || (down == 0U) || (l == 0U) || l % 2U == 0U) {
    return Result<Series>::failure(ErrorCode::InvalidDomain,
                                   "invalid rate or tap extent");
  }
  for (Index i = 0; i < n; ++i) {
    if (!std::isfinite(source.times().at(i)) ||
        ((i != 0U) && !(source.times().at(i) > source.times().at(i - 1)))) {
      return Result<Series>::failure(ErrorCode::InvalidDomain,
                                     "invalid time axis");
    }
    if ((i != 0U) &&
        std::abs((static_cast<long double>(source.times().at(i)) -
                  source.times().at(0)) -
                 (static_cast<long double>(i) * sourceStep)) >
            8.0L * std::numeric_limits<Scalar>::epsilon() *
                std::max(
                    {static_cast<long double>(sourceStep),
                     std::abs(static_cast<long double>(source.times().at(i)) -
                              source.times().at(0)),
                     static_cast<long double>(i) * sourceStep})) {
      return Result<Series>::failure(ErrorCode::InvalidDomain,
                                     "timestamps disagree with cadence");
    }
    if (!source.valid().empty() && source.valid()[i] > 1U) {
      return Result<Series>::failure(ErrorCode::InvalidDomain, "invalid mask");
    }
    if (source.valid().empty() || (source.valid()[i] != 0U)) {
      for (Index c = 0; c < d; ++c) {
        if (!std::isfinite(source.rows().at(i, c))) {
          return Result<Series>::failure(ErrorCode::NonFiniteInput,
                                         "nonfinite sample");
        }
      }
    }
  }
  for (Index k = 0; k < l; ++k) {
    if (!std::isfinite(taps.at(k)) || taps.at(k) != taps.at(l - 1U - k)) {
      return Result<Series>::failure(ErrorCode::InvalidDomain,
                                     "taps must be finite and symmetric");
    }
  }
  const Index rateGcd = std::gcd(up, down);
  up /= rateGcd;
  down /= rateGcd;
  if (l > static_cast<Index>(std::numeric_limits<std::int64_t>::max()) ||
      up > static_cast<Index>(std::numeric_limits<std::int64_t>::max()) ||
      down > static_cast<Index>(std::numeric_limits<std::int64_t>::max())) {
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "polyphase index range exceeded");
  }
  if ((boundary == Extension::periodic || boundary == Extension::symmetric) &&
      n > static_cast<Index>(std::numeric_limits<std::int64_t>::max())) {
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "boundary extension index range exceeded");
  }
  if (static_cast<unsigned>(boundary) >
      static_cast<unsigned>(Extension::reject)) {
    return Result<Series>::failure(ErrorCode::InvalidDomain,
                                   "unknown boundary extension");
  }
  if (!std::isfinite(passbandEnd) || !std::isfinite(stopbandStart) ||
      !std::isfinite(maxRipple) || !std::isfinite(maxStopbandGain) ||
      passbandEnd < 0.0 || passbandEnd >= stopbandStart ||
      stopbandStart > 0.5 || maxRipple < 0.0 || maxStopbandGain < 0.0 ||
      maxStopbandGain > 1.0) {
    return Result<Series>::failure(ErrorCode::InvalidDomain,
                                   "invalid response band policy");
  }
  if ((up != 1U || down != 1U) &&
      static_cast<long double>(stopbandStart) * 2.0L *
              static_cast<long double>(std::max(up, down)) >
          1.0L) {
    return Result<Series>::failure(
        ErrorCode::InvalidDomain,
        "stopband does not cover rate-change aliases");
  }
  const Index span = n == 0U ? 0U : n - 1U;
  const Index quotient = span / down;
  const Index remainder = span % down;
  if (quotient != 0U && up > std::numeric_limits<Index>::max() / quotient) {
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "resampling output extent overflow");
  }
  if (remainder != 0U && up > std::numeric_limits<Index>::max() / remainder) {
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "resampling output extent overflow");
  }
  const Index whole = quotient * up;
  const Index fraction = (remainder * up) / down;
  if (whole == std::numeric_limits<Index>::max() ||
      fraction > std::numeric_limits<Index>::max() - whole - 1U) {
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "resampling output extent overflow");
  }
  const Index m = n == 0U ? 0U : whole + fraction + 1U;
  const bool identityFast =
      up == 1U && down == 1U && l == 1U && taps.at(0) == 1.0;
  if (d != 0U && m > std::numeric_limits<Index>::max() / d) {
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "resampling matrix extent overflow");
  }
  if (d == std::numeric_limits<Index>::max() ||
      m > std::numeric_limits<Index>::max() / (d + 1U)) {
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "resampling output extent overflow");
  }
  const Index scalarCount = m * (d + 1U);
  if (d + 1U < d ||
      m > (std::numeric_limits<Index>::max() - scalarCount) / 2U ||
      scalarCount + (2U * m) > limits.elements ||
      scalarCount > limits.bytes / sizeof(Scalar) ||
      m > (limits.bytes - scalarCount * sizeof(Scalar)) / 2U) {
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "resampling output exceeds limits");
  }
  const long double phaseTolerance =
      32.0L * std::numeric_limits<Scalar>::epsilon() *
      static_cast<long double>(std::max<Index>(1U, l));
  if (up > l && phaseTolerance < 1.0L) {
    return Result<Series>::failure(ErrorCode::InvalidDomain,
                                   "empty polyphase branch violates DC gain");
  }
  for (Index phase = 0U; phase < std::min(up, l); ++phase) {
    long double phaseSum = 0.0L;
    for (Index k = phase; k < l;) {
      phaseSum += static_cast<long double>(taps.at(k));
      if (up > l - 1U - k) {
        break;
      }
      k += up;
    }
    if (std::abs(phaseSum - 1.0L) > phaseTolerance) {
      return Result<Series>::failure(ErrorCode::InvalidDomain,
                                     "polyphase tap sum violates DC gain");
    }
  }
  if (!identityFast &&
      d > (std::numeric_limits<Index>::max() - scalarCount - 2U * m) /
              (2U * sizeof(long double))) {
    return Result<Series>::failure(ErrorCode::ResourceLimit,
                                   "resampling workspace extent overflow");
  }
  const Index workspaceElements = identityFast ? 0U : 2U * d;
  const Index outputElements = scalarCount + (2U * m) + workspaceElements;
  const Index workspaceBytes = workspaceElements * sizeof(long double);
  const Index outputBytes =
      (scalarCount * sizeof(Scalar)) + (2U * m) + workspaceBytes;
  if (outputElements > limits.elements || outputBytes > limits.bytes) {
    return Result<Series>::failure(
        ErrorCode::ResourceLimit,
        "resampling output and workspace exceed limits");
  }
  const Limits certificateLimits{.elements = limits.elements - outputElements,
                                 .bytes = limits.bytes - outputBytes,
                                 .evaluations = limits.evaluations};
  const Status certificate =
      detail::certifyResponse(taps, up, passbandEnd, stopbandStart, maxRipple,
                              maxStopbandGain, checkStop, certificateLimits);
  if (!certificate.ok()) {
    return Result<Series>::failure(certificate.code(),
                                   std::string(certificate.message()));
  }
  if (identityFast) {
    try {
      auto workspaceBudget = makeWorkspaceBudget(
          limits, scalarCount + m, (scalarCount * sizeof(Scalar)) + m);
      Series out{.times = Vector(n),
                 .rows = Matrix(n, d),
                 .valid = Array<std::uint8_t>{},
                 .uniform_step = sourceStep};
      ByteWorkspace mask(
          n, 1U, detail::CountedAllocator<std::uint8_t>(workspaceBudget));
      for (Index i = 0; i < n; ++i) {
        out.times.at(i) = source.times().at(i);
        if (!source.valid().empty() && (source.valid()[i] == 0U)) {
          mask[i] = 0U;
          for (Index c = 0; c < d; ++c) {
            out.rows.at(i, c) = 0.0;
          }
        } else {
          for (Index c = 0; c < d; ++c) {
            out.rows.at(i, c) = source.rows().at(i, c);
          }
        }
      }
      auto owned = Array<std::uint8_t>::copy(
          std::span<const std::uint8_t>{mask.data(), mask.size()}, limits);
      if (!owned) {
        return Result<Series>::failure(owned.status().code(),
                                       std::string(owned.status().message()));
      }
      out.valid = std::move(owned).value();
      return Result<Series>::success(std::move(out));
    } catch (const std::bad_alloc&) {
      return Result<Series>::failure(ErrorCode::ResourceLimit,
                                     "resampling allocation failed");
    } catch (const std::length_error&) {
      return Result<Series>::failure(ErrorCode::ResourceLimit,
                                     "resampling extent unavailable");
    }
  }
  {
    try {
      auto workspaceBudget = makeWorkspaceBudget(
          limits, scalarCount + m, (scalarCount * sizeof(Scalar)) + m);
      const long double outputStep =
          static_cast<long double>(sourceStep) * down / up;
      if (!std::isfinite(outputStep) ||
          outputStep > std::numeric_limits<Scalar>::max() ||
          static_cast<Scalar>(outputStep) <= 0.0) {
        return Result<Series>::failure(ErrorCode::NonFiniteResult,
                                       "output cadence is not representable");
      }
      Series out{.times = Vector(m),
                 .rows = Matrix(m, d),
                 .valid = Array<std::uint8_t>{},
                 .uniform_step = static_cast<Scalar>(outputStep)};
      ByteWorkspace mask(
          m, 0U, detail::CountedAllocator<std::uint8_t>(workspaceBudget));
      if (l > static_cast<Index>(std::numeric_limits<std::int64_t>::max()) ||
          down > static_cast<Index>(std::numeric_limits<std::int64_t>::max()) ||
          up > static_cast<Index>(std::numeric_limits<std::int64_t>::max())) {
        return Result<Series>::failure(ErrorCode::ResourceLimit,
                                       "polyphase index range exceeded");
      }
      const auto center = static_cast<std::int64_t>(l / 2U);
      for (Index j = 0; j < m; ++j) {
        if (j > static_cast<Index>(std::numeric_limits<std::int64_t>::max()) /
                    down) {
          return Result<Series>::failure(ErrorCode::ResourceLimit,
                                         "polyphase index overflow");
        }
        const auto jd = static_cast<std::int64_t>(j * down);
        if (jd > std::numeric_limits<std::int64_t>::max() - center) {
          return Result<Series>::failure(ErrorCode::ResourceLimit,
                                         "polyphase phase overflow");
        }
        const auto basePhase = center + jd;
        const long double time =
            static_cast<long double>(source.times().at(0)) +
            (static_cast<long double>(j) * outputStep);
        if (!std::isfinite(time) ||
            std::abs(time) > std::numeric_limits<Scalar>::max()) {
          return Result<Series>::failure(
              ErrorCode::NonFiniteResult,
              "output timestamp is not representable");
        }
        out.times.at(j) = static_cast<Scalar>(time);
        if (j != 0U && !(out.times.at(j) > out.times.at(j - 1U))) {
          return Result<Series>::failure(ErrorCode::NonFiniteResult,
                                         "output timestamps are not distinct");
        }
        LongDoubleWorkspace sums(
            d, 0.0L, detail::CountedAllocator<long double>(workspaceBudget));
        LongDoubleWorkspace corrections(
            d, 0.0L, detail::CountedAllocator<long double>(workspaceBudget));
        bool valid = true;
        const auto firstPhaseTap =
            static_cast<Index>(basePhase % static_cast<std::int64_t>(up));
        for (Index k = firstPhaseTap; k < l;) {
          if (taps.at(k) != 0.0) {
            const std::int64_t phase = basePhase - static_cast<std::int64_t>(k);
            const std::int64_t i = phase / static_cast<std::int64_t>(up);
            Index mapped = 0U;
            bool zeroPadding = false;
            if (i < 0 || std::cmp_greater_equal(i, n)) {
              if (boundary == Extension::zero) {
                zeroPadding = true;
              } else if (boundary == Extension::reject || n == 0U) {
                valid = false;
                break;
              } else if (boundary == Extension::periodic) {
                const auto nn = static_cast<std::int64_t>(n);
                const auto wrapped = ((i % nn) + nn) % nn;
                mapped = static_cast<Index>(wrapped);
              } else {
                if (n > static_cast<Index>(
                            std::numeric_limits<std::int64_t>::max() / 2)) {
                  valid = false;
                  break;
                }
                const auto period = static_cast<std::int64_t>(2U * n);
                const auto wrapped = ((i % period) + period) % period;
                if (std::cmp_less(wrapped, n)) {
                  mapped = static_cast<Index>(wrapped);
                } else {
                  mapped = static_cast<Index>(period - 1 - wrapped);
                }
              }
            } else {
              mapped = static_cast<Index>(i);
            }
            if (!zeroPadding) {
              if (!source.valid().empty() && (source.valid()[mapped] == 0U)) {
                valid = false;
                break;
              }
              for (Index c = 0; c < d; ++c) {
                const long double product =
                    static_cast<long double>(taps.at(k)) *
                    static_cast<long double>(source.rows().at(mapped, c));
                const long double updated = sums.at(c) + product;
                if (!std::isfinite(product) || !std::isfinite(updated)) {
                  return Result<Series>::failure(
                      ErrorCode::NonFiniteResult,
                      "resampled value is not finite");
                }
                if (std::abs(sums.at(c)) >= std::abs(product)) {
                  corrections.at(c) += (sums.at(c) - updated) + product;
                } else {
                  corrections.at(c) += (product - updated) + sums.at(c);
                }
                if (!std::isfinite(corrections.at(c))) {
                  return Result<Series>::failure(
                      ErrorCode::NonFiniteResult,
                      "resampling accumulator is not finite");
                }
                sums.at(c) = updated;
              }
            }
          }
          if (up > l - 1U - k) {
            break;
          }
          k += up;
        }
        mask[j] = valid ? 1U : 0U;
        for (Index c = 0; c < d; ++c) {
          const long double value =
              valid ? sums.at(c) + corrections.at(c) : 0.0L;
          if (!std::isfinite(value) ||
              std::abs(value) > std::numeric_limits<Scalar>::max()) {
            return Result<Series>::failure(ErrorCode::NonFiniteResult,
                                           "resampled value is not finite");
          }
          out.rows.at(j, c) = static_cast<Scalar>(value);
        }
      }
      auto owned = Array<std::uint8_t>::copy(
          std::span<const std::uint8_t>{mask.data(), mask.size()}, limits);
      if (!owned) {
        return Result<Series>::failure(owned.status().code(),
                                       std::string(owned.status().message()));
      }
      out.valid = std::move(owned).value();
      return Result<Series>::success(std::move(out));
    } catch (const std::bad_alloc&) {
      return Result<Series>::failure(ErrorCode::ResourceLimit,
                                     "decimation allocation failed");
    } catch (const std::length_error&) {
      return Result<Series>::failure(ErrorCode::ResourceLimit,
                                     "decimation extent unavailable");
    }
  }
  return Result<Series>::failure(ErrorCode::InvalidDomain,
                                 "response certificate is required");
}
} // namespace
Result<Series> resample(const SeriesView& source, const ResampleSpec& spec,
                        Limits limits) {
  return filterSeries(source, spec.up, spec.down, spec.taps, spec.boundary,
                      limits, spec.passband_end, spec.stopband_start,
                      spec.max_ripple, spec.max_stopband_gain, true);
}
Result<Series> decimate(const SeriesView& source, Index factor,
                        ConstVectorView antiAliasTaps, Limits limits) {
  if (factor == 0U) {
    return Result<Series>::failure(ErrorCode::InvalidDomain,
                                   "decimation factor must be positive");
  }
  return filterSeries(
      source, 1U, factor, antiAliasTaps, Extension::reject, limits, 0.0,
      factor == 1U ? 0.5 : 1.0 / (2.0 * static_cast<Scalar>(factor)), 0.0, 0.5,
      factor != 1U);
}
} // namespace vss::math::signal
