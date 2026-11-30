#include "signal/detail/ExactInteger.hpp"
#include "signal/detail/ExactRational.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

int main() {
  using vss::math::signal::detail::CertificateBudget;
  using vss::math::signal::detail::ExactInteger;
  using vss::math::signal::detail::ExactRational;
  CertificateBudget budget(1U << 20U, 1U << 18U);
  {
    ExactInteger a(budget, std::numeric_limits<std::int64_t>::max());
    ExactInteger const one(budget, 1);
    a.add(one);
    ExactInteger expected(budget, std::numeric_limits<std::int64_t>::max());
    expected.add(one);
    if (a.compare(expected) != 0) {
      std::cerr << "signed carry failed\n";
      return 1;
    }
    ExactInteger min(budget, std::numeric_limits<std::int64_t>::min());
    min.subtract(one);
    ExactInteger const minusOne(budget, -1);
    ExactInteger three(budget, 3);
    const ExactInteger minusFive(budget, -5);
    three.add(minusFive);
    ExactInteger const minusTwo(budget, -2);
    if (three.compare(minusTwo) != 0) {
      std::cerr << "opposite-sign addition failed\n";
      return 1;
    }
    ExactInteger reconstructed(budget,
                               std::numeric_limits<std::int64_t>::min());
    reconstructed.subtract(one);
    if (reconstructed.compare(min) != 0 || minusOne.sign() != -1) {
      std::cerr << "signed borrow failed\n";
      return 1;
    }

    ExactInteger const dividend(budget, -1234567890123LL);
    ExactInteger const divisor(budget, 12345);
    const auto q = dividend.quotient(divisor);
    const auto r = dividend.remainder(divisor);
    ExactInteger product(q);
    product.multiply(divisor);
    product.add(r);
    ExactInteger const zero(budget);
    if (product.compare(dividend) != 0 || r.sign() != -1 ||
        r.compare(zero) >= 0) {
      std::cerr << "signed quotient/remainder reconstruction failed\n";
      return 1;
    }
    ExactInteger const negativeDivisor(budget, -12345);
    if (dividend.quotient(negativeDivisor).sign() != 1 ||
        dividend.remainder(negativeDivisor).compare(r) != 0) {
      std::cerr << "negative-divisor quotient/remainder signs failed\n";
      return 1;
    }
    const auto g = dividend.gcd(divisor);
    ExactInteger const expectedGcd(budget, 3);
    if (g.compare(expectedGcd) != 0) {
      std::cerr << "Euclidean gcd failed\n";
      return 1;
    }
    ExactInteger const wideLeft(budget, 1234567890123LL);
    ExactInteger const wideRight(budget, 9876543210987LL);
    ExactInteger wideProduct(wideLeft);
    wideProduct.multiply(wideRight);
    if (wideProduct.quotient(wideLeft).compare(wideRight) != 0 ||
        !wideProduct.remainder(wideLeft).isZero()) {
      std::cerr << "multi-limb multiplication/division failed\n";
      return 1;
    }

    ExactRational third(budget, ExactInteger(budget, 1),
                        ExactInteger(budget, 3));
    ExactRational const sixth(budget, ExactInteger(budget, 1),
                              ExactInteger(budget, 6));
    third.add(sixth);
    ExactRational const half(budget, ExactInteger(budget, 1),
                             ExactInteger(budget, 2));
    if (third.compare(half) != 0 || third.midpoint(half).compare(half) != 0) {
      std::cerr << "rational reduction/addition/midpoint failed\n";
      return 1;
    }
    CertificateBudget otherBudget(1024U, 128U);
    ExactRational const foreign(otherBudget, 7);
    bool crossBudgetRejected = false;
    try {
      third = foreign;
    } catch (const std::invalid_argument&) {
      crossBudgetRejected = true;
    }
    if (!crossBudgetRejected || third.compare(half) != 0) {
      std::cerr << "cross-budget rational assignment was not atomic\n";
      return 1;
    }
    const auto subnormal = ExactRational::fromBinary64(
        budget, std::numeric_limits<double>::denorm_min());
    ExactInteger subnormalDenominator(budget, 1);
    subnormalDenominator.shiftLeft(1074U);
    ExactRational const exactSubnormal(budget, ExactInteger(budget, 1),
                                       std::move(subnormalDenominator));
    const auto negativeZero = ExactRational::fromBinary64(budget, -0.0);
    ExactRational const zeroRational(budget, 0);
    if (subnormal.compare(exactSubnormal) != 0 ||
        negativeZero.compare(zeroRational) != 0) {
      std::cerr << "binary64 subnormal or signed-zero decoding failed\n";
      return 1;
    }

    bool zeroDivision = false;
    try {
      (void)dividend.quotient(zero);
    } catch (const std::domain_error&) {
      zeroDivision = true;
    }
    if (!zeroDivision) {
      std::cerr << "division by zero was not rejected\n";
      return 1;
    }

    bool denied = false;
    try {
      CertificateBudget tiny(sizeof(std::uint32_t), 1U);
      ExactInteger const tooLarge(tiny,
                                  std::numeric_limits<std::int64_t>::max());
      (void)tooLarge;
    } catch (const std::runtime_error&) {
      denied = true;
    }
    if (!denied) {
      std::cerr << "limb allocation was not denied before growth\n";
      return 1;
    }
    {
      CertificateBudget growthBudget(12U, 3U);
      ExactInteger retained(growthBudget, 0xffffffffLL);
      ExactInteger const original(retained);
      bool growthDenied = false;
      try {
        retained.shiftLeft(32U);
      } catch (const std::runtime_error&) {
        growthDenied = true;
      }
      if (!growthDenied || retained.compare(original) != 0 ||
          growthBudget.bytesInUse() != 2U * sizeof(std::uint32_t) ||
          growthBudget.elementsInUse() != 2U) {
        std::cerr << "old-plus-new allocation denial changed integer state\n";
        return 1;
      }
    }
  }
  if (budget.bytesInUse() != 0U || budget.elementsInUse() != 0U) {
    std::cerr << "limb storage was not released\n";
    return 1;
  }
  return 0;
}
