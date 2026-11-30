#include "ExactInteger.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

namespace vss::math::signal::detail {
CertificateBudget::CertificateBudget(std::size_t maxBytes,
                                     std::size_t maxElements,
                                     std::size_t maxRefinements) noexcept
    : maxBytes_(maxBytes), maxElements_(maxElements),
      maxRefinements_(maxRefinements) {}

void CertificateBudget::acquire(std::size_t bytes, std::size_t elements) {
  if (bytes > maxBytes_ - bytes_ || elements > maxElements_ - elements_) {
    throw BudgetExceeded{};
  }
  bytes_ += bytes;
  elements_ += elements;
}

void CertificateBudget::release(std::size_t bytes,
                                std::size_t elements) noexcept {
  bytes_ = bytes > bytes_ ? 0U : bytes_ - bytes;
  elements_ = elements > elements_ ? 0U : elements_ - elements;
}

void CertificateBudget::refine() {
  if (refinements_ == maxRefinements_) {
    throw RefinementLimit{};
  }
  ++refinements_;
}

ExactInteger::ExactInteger(CertificateBudget& budget) noexcept
    : budget_(&budget), limbs_(CountedAllocator<std::uint32_t>(&budget)) {}

ExactInteger::ExactInteger(CertificateBudget& budget, std::int64_t value)
    : budget_(&budget), limbs_(CountedAllocator<std::uint32_t>(&budget)) {
  if (value == 0) {
    return;
  }
  sign_ = value < 0 ? -1 : 1;
  std::uint64_t magnitude = value < 0
                                ? static_cast<std::uint64_t>(-(value + 1)) + 1U
                                : static_cast<std::uint64_t>(value);
  std::array<std::uint32_t, 2U> words{};
  std::size_t count = 0U;
  while (magnitude != 0U) {
    words.at(count++) = static_cast<std::uint32_t>(magnitude);
    magnitude >>= 32U;
  }
  assignMagnitude(std::span<const std::uint32_t>(words).first(count));
}

ExactInteger::ExactInteger(const ExactInteger& other) = default;

ExactInteger::ExactInteger(ExactInteger&& other) noexcept
    : budget_(other.budget_), sign_(other.sign_),
      limbs_(std::move(other.limbs_)), size_(other.size_) {
  other.size_ = 0U;
  other.sign_ = 1;
}

ExactInteger& ExactInteger::operator=(const ExactInteger& other) {
  if (this == &other) {
    return *this;
  }
  if (budget_ != other.budget_) {
    throw std::invalid_argument("exact integers use different budgets");
  }
  ExactInteger copy(other);
  *this = std::move(copy);
  return *this;
}

ExactInteger& ExactInteger::operator=(ExactInteger&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  budget_ = other.budget_;
  sign_ = other.sign_;
  limbs_ = std::move(other.limbs_);
  size_ = other.size_;
  other.size_ = 0U;
  other.sign_ = 1;
  return *this;
}

ExactInteger::~ExactInteger() = default;

void ExactInteger::reserve(std::size_t capacity) {
  if (capacity <= limbs_.size()) {
    return;
  }
  limbs_.resize(capacity, 0U);
}

void ExactInteger::assignMagnitude(std::span<const std::uint32_t> words) {
  reserve(words.size());
  std::ranges::copy(words, limbs_.begin());
  size_ = words.size();
  normalize();
}

void ExactInteger::normalize() noexcept {
  while (size_ != 0U && limbs_.at(size_ - 1U) == 0U) {
    --size_;
  }
  if (size_ == 0U) {
    sign_ = 1;
  }
}

bool ExactInteger::isZero() const noexcept { return size_ == 0U; }
int ExactInteger::sign() const noexcept { return isZero() ? 1 : sign_; }

int ExactInteger::compare(const ExactInteger& other) const noexcept {
  if (sign() != other.sign()) {
    return sign() < other.sign() ? -1 : 1;
  }
  int magnitude = 0;
  if (size_ != other.size_) {
    magnitude = size_ < other.size_ ? -1 : 1;
  } else {
    for (std::size_t i = size_; i > 0U; --i) {
      if (limbs_.at(i - 1U) != other.limbs_.at(i - 1U)) {
        magnitude = limbs_.at(i - 1U) < other.limbs_.at(i - 1U) ? -1 : 1;
        break;
      }
    }
  }
  return sign() > 0 ? magnitude : -magnitude;
}

void ExactInteger::add(const ExactInteger& other) {
  if (budget_ != other.budget_) {
    throw std::invalid_argument("exact integers use different budgets");
  }
  if (other.isZero()) {
    return;
  }
  if (isZero()) {
    *this = other;
    return;
  }
  ExactInteger result(*budget_);
  if (sign_ == other.sign_) {
    const auto n = std::max(size_, other.size_);
    if (n == std::numeric_limits<std::size_t>::max()) {
      throw BudgetExceeded{};
    }
    result.reserve(n + 1U);
    std::uint64_t carry = 0U;
    for (std::size_t i = 0U; i < n; ++i) {
      const std::uint64_t a = i < size_ ? limbs_.at(i) : 0U;
      const std::uint64_t b = i < other.size_ ? other.limbs_.at(i) : 0U;
      const std::uint64_t sum = a + b + carry;
      result.limbs_.at(i) = static_cast<std::uint32_t>(sum);
      carry = sum >> 32U;
    }
    result.size_ = n;
    if (carry != 0U) {
      result.limbs_.at(result.size_++) = static_cast<std::uint32_t>(carry);
    }
    result.sign_ = sign_;
  } else {
    int order = 0;
    if (size_ != other.size_) {
      order = size_ < other.size_ ? -1 : 1;
    } else {
      for (std::size_t i = size_; i > 0U; --i) {
        if (limbs_.at(i - 1U) != other.limbs_.at(i - 1U)) {
          order = limbs_.at(i - 1U) < other.limbs_.at(i - 1U) ? -1 : 1;
          break;
        }
      }
    }
    if (order == 0) {
      *this = std::move(result);
      return;
    }
    const ExactInteger& larger = order > 0 ? *this : other;
    const ExactInteger& smaller = order > 0 ? other : *this;
    result.reserve(larger.size_);
    std::uint64_t borrow = 0U;
    for (std::size_t i = 0U; i < larger.size_; ++i) {
      const std::uint64_t a = larger.limbs_.at(i);
      const std::uint64_t b =
          (i < smaller.size_ ? smaller.limbs_.at(i) : 0U) + borrow;
      result.limbs_.at(i) = static_cast<std::uint32_t>(a - b);
      borrow = a < b ? 1U : 0U;
    }
    result.size_ = larger.size_;
    result.sign_ = larger.sign_;
    result.normalize();
  }
  *this = std::move(result);
}

void ExactInteger::subtract(const ExactInteger& other) {
  ExactInteger negated(other);
  negated.sign_ = -negated.sign_;
  add(negated);
}

void ExactInteger::multiply(const ExactInteger& other) {
  if (budget_ != other.budget_) {
    throw std::invalid_argument("exact integers use different budgets");
  }
  ExactInteger result(*budget_);
  if (isZero() || other.isZero()) {
    *this = std::move(result);
    return;
  }
  if (other.size_ > std::numeric_limits<std::size_t>::max() - size_) {
    throw BudgetExceeded{};
  }
  const std::size_t n = size_ + other.size_;
  result.reserve(n); // Reserve the entire output before the first product.
  for (std::size_t i = 0U; i < n; ++i) {
    result.limbs_.at(i) = 0U;
  }
  for (std::size_t i = 0U; i < size_; ++i) {
    std::uint64_t carry = 0U;
    for (std::size_t j = 0U; j < other.size_; ++j) {
      const std::uint64_t cur =
          (static_cast<std::uint64_t>(limbs_.at(i)) * other.limbs_.at(j)) +
          result.limbs_.at(i + j) + carry;
      result.limbs_.at(i + j) = static_cast<std::uint32_t>(cur);
      carry = cur >> 32U;
    }
    result.limbs_.at(i + other.size_) = static_cast<std::uint32_t>(carry);
  }
  result.size_ = n;
  result.sign_ = sign_ * other.sign_;
  result.normalize();
  *this = std::move(result);
}

ExactInteger ExactInteger::quotient(const ExactInteger& divisor) const {
  if (budget_ != divisor.budget_) {
    throw std::invalid_argument("exact integers use different budgets");
  }
  if (divisor.isZero()) {
    throw std::domain_error("division by zero");
  }
  ExactInteger q(*budget_);
  ExactInteger r(*budget_);
  ExactInteger d(divisor);
  if (size_ > std::numeric_limits<std::size_t>::max() / 32U) {
    throw BudgetExceeded{};
  }
  if (divisor.size_ == std::numeric_limits<std::size_t>::max()) {
    throw BudgetExceeded{};
  }
  q.reserve(size_);
  for (std::size_t i = 0U; i < size_; ++i) {
    q.limbs_.at(i) = 0U;
  }
  q.size_ = size_;
  q.sign_ = sign_ * divisor.sign_;
  d.sign_ = 1;
  r.reserve(std::min(size_, divisor.size_) + 1U);
  for (std::size_t bit = size_ * 32U; bit > 0U; --bit) {
    if (!r.isZero()) {
      std::uint64_t carry = 0U;
      for (std::size_t k = 0U; k < r.size_; ++k) {
        const std::uint64_t x =
            (static_cast<std::uint64_t>(r.limbs_.at(k)) << 1U) | carry;
        r.limbs_.at(k) = static_cast<std::uint32_t>(x);
        carry = x >> 32U;
      }
      if (carry != 0U) {
        r.limbs_.at(r.size_++) = static_cast<std::uint32_t>(carry);
      }
    }
    const std::size_t sourceBit = bit - 1U;
    const std::uint32_t incoming =
        (limbs_.at(sourceBit / 32U) >> (sourceBit % 32U)) & 1U;
    if (r.isZero() && incoming != 0U) {
      r.limbs_.at(0) = 1U;
      r.size_ = 1U;
    } else if (incoming != 0U) {
      r.limbs_.at(0) |= 1U;
    }
    if (r.compare(d) >= 0) {
      std::uint64_t borrow = 0U;
      for (std::size_t k = 0U; k < r.size_; ++k) {
        const std::uint64_t a = r.limbs_.at(k);
        const std::uint64_t b = (k < d.size_ ? d.limbs_.at(k) : 0U) + borrow;
        r.limbs_.at(k) = static_cast<std::uint32_t>(a - b);
        borrow = a < b ? 1U : 0U;
      }
      r.normalize();
      q.limbs_.at(sourceBit / 32U) |= std::uint32_t{1} << (sourceBit % 32U);
    }
  }
  q.normalize();
  return q;
}

ExactInteger ExactInteger::remainder(const ExactInteger& divisor) const {
  if (divisor.isZero()) {
    throw std::domain_error("division by zero");
  }
  ExactInteger magnitude(*this);
  ExactInteger positiveDivisor(divisor);
  magnitude.sign_ = positiveDivisor.sign_ = 1;
  auto q = magnitude.quotient(positiveDivisor);
  q.multiply(positiveDivisor);
  magnitude.subtract(q);
  magnitude.sign_ = isZero() ? 1 : sign_;
  return magnitude;
}

ExactInteger ExactInteger::gcd(const ExactInteger& other) const {
  if (budget_ != other.budget_) {
    throw std::invalid_argument("exact integers use different budgets");
  }
  ExactInteger a(*this);
  ExactInteger b(other);
  a.sign_ = b.sign_ = 1;
  while (!b.isZero()) {
    ExactInteger r = a.remainder(b);
    r.sign_ = 1;
    a = std::move(b);
    b = std::move(r);
  }
  return a;
}

void ExactInteger::shiftLeft(std::size_t bits) {
  if (isZero() || bits == 0U) {
    return;
  }
  const std::size_t whole = bits / 32U;
  const std::size_t part = bits % 32U;
  if (whole > std::numeric_limits<std::size_t>::max() - size_) {
    throw BudgetExceeded{};
  }
  const std::size_t base = size_ + whole;
  if (part != 0U && base == std::numeric_limits<std::size_t>::max()) {
    throw BudgetExceeded{};
  }
  const std::size_t n = base + (part == 0U ? 0U : 1U);
  ExactInteger result(*budget_);
  result.reserve(n);
  for (std::size_t i = 0U; i < n; ++i) {
    result.limbs_.at(i) = 0U;
  }
  std::uint64_t carry = 0U;
  for (std::size_t i = 0U; i < size_; ++i) {
    const std::uint64_t value =
        (static_cast<std::uint64_t>(limbs_.at(i)) << part) | carry;
    result.limbs_.at(i + whole) = static_cast<std::uint32_t>(value);
    carry = value >> 32U;
  }
  result.size_ = size_ + whole;
  if (carry != 0U) {
    result.limbs_.at(result.size_++) = static_cast<std::uint32_t>(carry);
  }
  result.sign_ = sign_;
  *this = std::move(result);
}

} // namespace vss::math::signal::detail
