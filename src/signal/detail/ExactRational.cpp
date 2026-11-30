#include "ExactRational.hpp"

#include "signal/detail/ExactInteger.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace vss::math::signal::detail {

ExactRational::ExactRational(CertificateBudget& budget)
    : budget_(&budget), numerator_(budget), denominator_(budget, 1) {}

ExactRational::ExactRational(CertificateBudget& budget, std::int64_t value)
    : budget_(&budget), numerator_(budget, value), denominator_(budget, 1) {}

ExactRational::ExactRational(CertificateBudget& budget, ExactInteger numerator,
                             ExactInteger denominator)
    : budget_(&budget), numerator_(std::move(numerator)),
      denominator_(std::move(denominator)) {
  if (denominator_.isZero()) {
    throw std::domain_error("rational denominator is zero");
  }
  if (denominator_.sign() < 0) {
    denominator_.negate();
    numerator_.negate();
  }
  reduce();
}

ExactRational& ExactRational::operator=(const ExactRational& other) {
  if (this == &other) {
    return *this;
  }
  if (budget_ != other.budget_) {
    throw std::invalid_argument("rationals use different budgets");
  }
  numerator_ = other.numerator_;
  denominator_ = other.denominator_;
  return *this;
}

ExactRational& ExactRational::operator=(ExactRational&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  budget_ = other.budget_;
  numerator_ = std::move(other.numerator_);
  denominator_ = std::move(other.denominator_);
  return *this;
}

ExactRational ExactRational::fromBinary64(CertificateBudget& budget,
                                          double value) {
  if (!std::isfinite(value)) {
    throw std::domain_error("nonfinite value has no exact rational form");
  }
  const auto bits = std::bit_cast<std::uint64_t>(value);
  const bool negative = (bits >> 63U) != 0U;
  const std::uint64_t exponent = (bits >> 52U) & 0x7ffU;
  const std::uint64_t fraction = bits & ((std::uint64_t{1} << 52U) - 1U);
  if (exponent == 0U && fraction == 0U) {
    return ExactRational(budget, 0);
  }
  const std::uint64_t significand =
      exponent == 0U ? fraction : (std::uint64_t{1} << 52U) | fraction;
  const int power =
      exponent == 0U ? -1074 : static_cast<int>(exponent) - 1023 - 52;
  ExactInteger numerator(budget, static_cast<std::int64_t>(significand));
  ExactInteger denominator(budget, 1);
  if (power >= 0) {
    numerator.shiftLeft(static_cast<std::size_t>(power));
  } else {
    denominator.shiftLeft(static_cast<std::size_t>(-power));
  }
  if (negative) {
    numerator.negate();
  }
  return ExactRational(budget, std::move(numerator), std::move(denominator));
}

void ExactRational::reduce() {
  if (numerator_.isZero()) {
    denominator_ = ExactInteger(*budget_, 1);
    return;
  }
  const auto divisor = numerator_.gcd(denominator_);
  numerator_ = numerator_.quotient(divisor);
  denominator_ = denominator_.quotient(divisor);
}

int ExactRational::compare(const ExactRational& other) const {
  if (budget_ != other.budget_) {
    throw std::invalid_argument("rationals use different budgets");
  }
  ExactInteger lhs(numerator_);
  ExactInteger rhs(other.numerator_);
  lhs.multiply(other.denominator_);
  rhs.multiply(denominator_);
  return lhs.compare(rhs);
}

ExactRational ExactRational::midpoint(const ExactRational& other) const {
  ExactRational result(*this);
  result.add(other);
  ExactInteger const two(*budget_, 2);
  result.denominator_.multiply(two);
  result.reduce();
  return result;
}

void ExactRational::add(const ExactRational& other) {
  if (budget_ != other.budget_) {
    throw std::invalid_argument("rationals use different budgets");
  }
  const auto common = denominator_.gcd(other.denominator_);
  const auto leftScale = other.denominator_.quotient(common);
  const auto rightScale = denominator_.quotient(common);
  ExactInteger left(numerator_);
  ExactInteger right(other.numerator_);
  left.multiply(leftScale);
  right.multiply(rightScale);
  left.add(right);
  ExactInteger newDenominator(denominator_);
  newDenominator.multiply(leftScale);
  const auto reduction = left.gcd(common);
  left = left.quotient(reduction);
  newDenominator = newDenominator.quotient(reduction);
  numerator_ = std::move(left);
  denominator_ = std::move(newDenominator);
}

void ExactRational::subtract(const ExactRational& other) {
  ExactRational negative(other);
  negative.negate();
  add(negative);
}

void ExactRational::multiply(const ExactRational& other) {
  if (budget_ != other.budget_) {
    throw std::invalid_argument("rationals use different budgets");
  }
  const auto g1 = numerator_.gcd(other.denominator_);
  const auto g2 = other.numerator_.gcd(denominator_);
  ExactInteger a = numerator_.quotient(g1);
  ExactInteger const b = other.numerator_.quotient(g2);
  ExactInteger c = denominator_.quotient(g2);
  ExactInteger const d = other.denominator_.quotient(g1);
  a.multiply(b);
  c.multiply(d);
  numerator_ = std::move(a);
  denominator_ = std::move(c);
  if (denominator_.sign() < 0) {
    denominator_.negate();
    numerator_.negate();
  }
  if (numerator_.isZero()) {
    denominator_ = ExactInteger(*budget_, 1);
  }
}

void ExactRational::divide(const ExactRational& other) {
  if (other.isZero()) {
    throw std::domain_error("rational division by zero");
  }
  ExactRational const reciprocal(*budget_, ExactInteger(other.denominator_),
                                 ExactInteger(other.numerator_));
  multiply(reciprocal);
}

} // namespace vss::math::signal::detail
