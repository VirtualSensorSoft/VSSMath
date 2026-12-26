#include "../signal/detail/ExactInteger.hpp"
#include "../signal/detail/ExactRational.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/covariance/TaylorCertificate.hpp>

namespace vss::math::covariance {
namespace {
using signal::detail::BudgetExceeded;
using signal::detail::CertificateBudget;
using Rational = signal::detail::ExactRational;

bool checkedMultiply(std::size_t a, std::size_t b, std::size_t& out) {
  if (b != 0U && a > std::numeric_limits<std::size_t>::max() / b) {
    return false;
  }
  out = a * b;
  return true;
}
bool checkedAdd(std::size_t a, std::size_t b, std::size_t& out) {
  if (a > std::numeric_limits<std::size_t>::max() - b) {
    return false;
  }
  out = a + b;
  return true;
}

// Search the ordered positive binary64 encodings using exact comparisons.
Scalar upperBound(const Rational& value, CertificateBudget& budget, bool root) {
  constexpr std::uint64_t largest = 0x7fefffffffffffffULL;
  auto reaches = [&](std::uint64_t bits) {
    auto candidate =
        Rational::fromBinary64(budget, std::bit_cast<Scalar>(bits));
    if (root) {
      candidate.multiply(candidate);
    }
    return candidate.compare(value) >= 0;
  };
  if (!reaches(largest)) {
    throw std::overflow_error("certificate bound exceeds binary64");
  }
  std::uint64_t lo = 0U;
  std::uint64_t hi = largest;
  while (lo < hi) {
    const auto mid = lo + ((hi - lo) / 2U);
    if (reaches(mid)) {
      hi = mid;
    } else {
      lo = mid + 1U;
    }
  }
  return std::bit_cast<Scalar>(lo);
}

Scalar lowerProbability(const Rational& value, CertificateBudget& budget) {
  if (value.compare(Rational(budget, 0)) <= 0) {
    return 0.0;
  }
  const Scalar upper = upperBound(value, budget, false);
  if (Rational::fromBinary64(budget, upper).compare(value) == 0) {
    return upper;
  }
  return std::nextafter(upper, 0.0);
}

bool validProbability(ProbabilityBounds p) {
  return std::isfinite(p.lower) && std::isfinite(p.upper) && p.lower >= 0.0 &&
         p.upper <= 1.0 && p.lower <= p.upper;
}
} // namespace

Result<TaylorRemainderCertificate>
certifyTaylorRemainder(const TaylorRemainderInput& input, Limits limits) {
  using Outcome = Result<TaylorRemainderCertificate>;
  const auto d = input.input_center.size();
  const auto k = input.third_derivative_bounds.size();
  if (d == 0U || k == 0U || input.polynomial_standard_deviations.size() != k ||
      (input.exterior_remainder_l2 &&
       input.exterior_remainder_l2->size() != k) ||
      (!input.intervals.empty() && input.intervals.size() != k)) {
    return Outcome::failure(ErrorCode::DimensionMismatch,
                            "invalid certificate dimensions");
  }
  if (!std::isfinite(input.support_radius) || input.support_radius < 0.0) {
    return Outcome::failure(ErrorCode::InvalidDomain, "invalid support radius");
  }
  for (Index i = 0U; i < d; ++i) {
    if (!std::isfinite(input.input_center.at(i))) {
      return Outcome::failure(ErrorCode::NonFiniteInput, "nonfinite center");
    }
  }
  for (Index i = 0U; i < k; ++i) {
    const Scalar m = input.third_derivative_bounds.at(i);
    const Scalar s = input.polynomial_standard_deviations.at(i);
    const Scalar e =
        input.exterior_remainder_l2 ? input.exterior_remainder_l2->at(i) : 0.0;
    if (!std::isfinite(m) || !std::isfinite(s) || !std::isfinite(e)) {
      return Outcome::failure(ErrorCode::NonFiniteInput,
                              "nonfinite remainder data");
    }
    if (m < 0.0 || s < 0.0 || e < 0.0) {
      return Outcome::failure(ErrorCode::InvalidDomain,
                              "negative remainder data");
    }
  }
  for (const auto& interval : input.intervals) {
    if (!std::isfinite(interval.lower) || !std::isfinite(interval.upper) ||
        !std::isfinite(interval.delta) || interval.lower > interval.upper ||
        interval.delta <= 0.0 || !validProbability(interval.shrunken) ||
        !validProbability(interval.expanded) ||
        interval.shrunken.lower > interval.expanded.upper) {
      return Outcome::failure(ErrorCode::InvalidDomain,
                              "invalid interval evidence");
    }
  }
  std::size_t square{};
  std::size_t elements{};
  if (!checkedMultiply(k, k, square) || !checkedAdd(d, k, elements) ||
      !checkedAdd(elements, k, elements) ||
      !checkedAdd(elements, square, elements)) {
    return Outcome::failure(ErrorCode::SizeOverflow,
                            "certificate extent overflow");
  }
  std::size_t probabilityElements{};
  if (!checkedMultiply(input.intervals.size(), 2U, probabilityElements) ||
      !checkedAdd(elements, probabilityElements, elements)) {
    return Outcome::failure(ErrorCode::SizeOverflow,
                            "certificate extent overflow");
  }
  std::size_t bytes{};
  std::size_t probabilityBytes{};
  if (!checkedMultiply(elements - probabilityElements, sizeof(Scalar), bytes) ||
      !checkedMultiply(input.intervals.size(), sizeof(ProbabilityBounds),
                       probabilityBytes) ||
      !checkedAdd(bytes, probabilityBytes, bytes)) {
    return Outcome::failure(ErrorCode::SizeOverflow,
                            "certificate storage overflow");
  }
  try {
    CertificateBudget budget(limits.bytes,
                             std::numeric_limits<std::size_t>::max());
    if (elements > limits.elements) {
      throw BudgetExceeded{};
    }
    budget.acquire(bytes, 0U);
    TaylorRemainderCertificate result{.input_center = Vector(d),
                                      .support_radius = input.support_radius,
                                      .remainder_l2 = Vector(k),
                                      .mean_absolute_error = Vector(k),
                                      .covariance_absolute_error = Matrix(k, k),
                                      .interval_probability = std::nullopt};
    for (Index i = 0U; i < d; ++i) {
      result.input_center.at(i) = input.input_center.at(i);
    }
    const auto radius = Rational::fromBinary64(budget, input.support_radius);
    for (Index i = 0U; i < k; ++i) {
      auto interior =
          Rational::fromBinary64(budget, input.third_derivative_bounds.at(i));
      for (int power = 0; power < 3; ++power) {
        interior.multiply(radius);
      }
      interior.divide(Rational(budget, 6));
      interior.multiply(interior);
      if (input.exterior_remainder_l2) {
        auto exterior =
            Rational::fromBinary64(budget, input.exterior_remainder_l2->at(i));
        exterior.multiply(exterior);
        interior.add(exterior);
      }
      const Scalar r = upperBound(interior, budget, true);
      result.remainder_l2.at(i) = r;
      result.mean_absolute_error.at(i) = r;
    }
    for (Index i = 0U; i < k; ++i) {
      for (Index j = 0U; j < k; ++j) {
        const auto ri =
            Rational::fromBinary64(budget, result.remainder_l2.at(i));
        const auto rj =
            Rational::fromBinary64(budget, result.remainder_l2.at(j));
        auto bound = ri;
        bound.multiply(Rational::fromBinary64(
            budget, input.polynomial_standard_deviations.at(j)));
        auto term = rj;
        term.multiply(Rational::fromBinary64(
            budget, input.polynomial_standard_deviations.at(i)));
        bound.add(term);
        term = ri;
        term.multiply(rj);
        bound.add(term);
        result.covariance_absolute_error.at(i, j) =
            upperBound(bound, budget, false);
      }
    }
    if (!input.intervals.empty()) {
      auto& probabilities = result.interval_probability.emplace(k);
      for (Index i = 0U; i < k; ++i) {
        const auto& interval = input.intervals[i];
        auto width = Rational::fromBinary64(budget, interval.upper);
        width.subtract(Rational::fromBinary64(budget, interval.lower));
        auto margin = Rational::fromBinary64(budget, interval.delta);
        margin.multiply(Rational(budget, 2));
        if (width.compare(margin) < 0 && (interval.shrunken.lower != 0.0 ||
                                          interval.shrunken.upper != 0.0)) {
          return Outcome::failure(ErrorCode::InvalidDomain,
                                  "nonempty evidence for empty interval");
        }
        auto penalty =
            Rational::fromBinary64(budget, result.remainder_l2.at(i));
        penalty.divide(Rational::fromBinary64(budget, interval.delta));
        penalty.multiply(penalty);
        auto lower = Rational::fromBinary64(budget, interval.shrunken.lower);
        lower.subtract(penalty);
        auto upper = Rational::fromBinary64(budget, interval.expanded.upper);
        upper.add(penalty);
        probabilities.at(i) = {.lower = lowerProbability(lower, budget),
                               .upper = upper.compare(Rational(budget, 1)) >= 0
                                            ? 1.0
                                            : upperBound(upper, budget, false)};
      }
    }
    return Outcome::success(std::move(result));
  } catch (const BudgetExceeded&) {
    return Outcome::failure(ErrorCode::ResourceLimit,
                            "certificate storage limit");
  } catch (const std::bad_alloc&) {
    return Outcome::failure(ErrorCode::ResourceLimit,
                            "certificate allocation denied");
  } catch (const std::overflow_error&) {
    return Outcome::failure(ErrorCode::NonFiniteResult,
                            "certificate bound overflow");
  }
}
} // namespace vss::math::covariance
