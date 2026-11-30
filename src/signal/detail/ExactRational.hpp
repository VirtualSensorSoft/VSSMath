#ifndef VSS_MATH_SIGNAL_DETAIL_EXACT_RATIONAL_HPP
#define VSS_MATH_SIGNAL_DETAIL_EXACT_RATIONAL_HPP

#include "ExactInteger.hpp"

#include <limits>

namespace vss::math::signal::detail {

/// Reduced rational backed by the per-call counted exact-integer domain.
class ExactRational final {
public:
  explicit ExactRational(CertificateBudget& budget);
  ExactRational(CertificateBudget& budget, std::int64_t value);
  ExactRational(CertificateBudget& budget, ExactInteger numerator,
                ExactInteger denominator);
  [[nodiscard]] static ExactRational fromBinary64(CertificateBudget& budget,
                                                  double value);
  ExactRational(const ExactRational&) = default;
  ExactRational(ExactRational&&) noexcept = default;
  ExactRational& operator=(const ExactRational& other);
  ExactRational& operator=(ExactRational&& other) noexcept;
  ~ExactRational() = default;

  [[nodiscard]] int compare(const ExactRational& other) const;
  [[nodiscard]] bool isZero() const noexcept { return numerator_.isZero(); }
  [[nodiscard]] ExactRational midpoint(const ExactRational& other) const;
  void add(const ExactRational& other);
  void subtract(const ExactRational& other);
  void multiply(const ExactRational& other);
  void divide(const ExactRational& other);
  void negate() noexcept { numerator_.negate(); }
  [[nodiscard]] const ExactInteger& numerator() const noexcept {
    return numerator_;
  }
  [[nodiscard]] const ExactInteger& denominator() const noexcept {
    return denominator_;
  }

private:
  CertificateBudget* budget_{};
  ExactInteger numerator_;
  ExactInteger denominator_;
  void reduce();
};

} // namespace vss::math::signal::detail

#endif
