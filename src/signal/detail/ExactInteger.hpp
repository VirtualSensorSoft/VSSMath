#ifndef VSS_MATH_SIGNAL_DETAIL_EXACT_INTEGER_HPP
#define VSS_MATH_SIGNAL_DETAIL_EXACT_INTEGER_HPP

#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace vss::math::signal::detail {

class BudgetExceeded final : public std::runtime_error {
public:
  BudgetExceeded() : std::runtime_error("exact certificate storage limit") {}
};
class RefinementLimit final : public std::runtime_error {
public:
  RefinementLimit() : std::runtime_error("certificate refinement limit") {}
};

/// Per-invocation storage budget shared by exact certificate temporaries.
class CertificateBudget final {
public:
  CertificateBudget(std::size_t maxBytes, std::size_t maxElements,
                    std::size_t maxRefinements = 16384U) noexcept;
  void acquire(std::size_t bytes, std::size_t elements);
  void release(std::size_t bytes, std::size_t elements) noexcept;
  void refine();
  [[nodiscard]] std::size_t bytesInUse() const noexcept { return bytes_; }
  [[nodiscard]] std::size_t elementsInUse() const noexcept { return elements_; }

private:
  std::size_t maxBytes_{};
  std::size_t maxElements_{};
  std::size_t bytes_{};
  std::size_t elements_{};
  std::size_t refinements_{};
  std::size_t maxRefinements_{};
};

template <class T> class CountedAllocator {
public:
  using value_type = T;
  using propagate_on_container_move_assignment = std::true_type;
  explicit CountedAllocator(CertificateBudget* budget = nullptr) noexcept
      : budget_(budget) {}
  explicit CountedAllocator(CertificateBudget& budget) noexcept
      : budget_(&budget) {}
  template <class U>
  CountedAllocator(const CountedAllocator<U>& other) noexcept
      : budget_(other.budget_) {}
  [[nodiscard]] T* allocate(std::size_t count) {
    if (budget_ == nullptr ||
        count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::bad_alloc{};
    }
    const std::size_t bytes = count * sizeof(T);
    budget_->acquire(bytes, count);
    try {
      return static_cast<T*>(::operator new(bytes));
    } catch (...) {
      budget_->release(bytes, count);
      throw;
    }
  }
  void deallocate(T* pointer, std::size_t count) noexcept {
    ::operator delete(pointer);
    if (budget_ != nullptr &&
        count <= std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      budget_->release(count * sizeof(T), count);
    }
  }
  template <class U> struct rebind {
    using other = CountedAllocator<U>;
  };
  template <class U> friend class CountedAllocator;
  template <class U>
  friend bool operator==(const CountedAllocator& left,
                         const CountedAllocator<U>& right) noexcept {
    return left.budget_ == right.budget_;
  }
  template <class U>
  friend bool operator!=(const CountedAllocator& left,
                         const CountedAllocator<U>& right) noexcept {
    return !(left == right);
  }

private:
  CertificateBudget* budget_{};
};

/// Private exact signed integer. Limbs are little-endian base 2^32.
class ExactInteger final {
public:
  explicit ExactInteger(CertificateBudget& budget) noexcept;
  ExactInteger(CertificateBudget& budget, std::int64_t value);
  ExactInteger(const ExactInteger& other);
  ExactInteger(ExactInteger&& other) noexcept;
  ExactInteger& operator=(const ExactInteger& other);
  ExactInteger& operator=(ExactInteger&& other) noexcept;
  ~ExactInteger();

  [[nodiscard]] bool isZero() const noexcept;
  [[nodiscard]] int sign() const noexcept;
  [[nodiscard]] int compare(const ExactInteger& other) const noexcept;
  void add(const ExactInteger& other);
  void subtract(const ExactInteger& other);
  void multiply(const ExactInteger& other);
  void multiplySmall(std::uint32_t value);
  [[nodiscard]] std::uint32_t divideSmall(std::uint32_t divisor);
  [[nodiscard]] ExactInteger quotient(const ExactInteger& divisor) const;
  [[nodiscard]] ExactInteger remainder(const ExactInteger& divisor) const;
  [[nodiscard]] ExactInteger gcd(const ExactInteger& other) const;
  [[nodiscard]] std::pair<long double, long double>
  scaledToWideInterval(std::size_t denominatorBits) const noexcept;
  void shiftLeft(std::size_t bits);
  void negate() noexcept {
    if (!isZero()) {
      sign_ = -sign_;
    }
  }

private:
  CertificateBudget* budget_{};
  int sign_{1};
  std::vector<std::uint32_t, CountedAllocator<std::uint32_t>> limbs_;
  std::size_t size_{};

  void reserve(std::size_t capacity);
  void normalize() noexcept;
  void assignMagnitude(std::span<const std::uint32_t> words);
};

} // namespace vss::math::signal::detail

#endif
