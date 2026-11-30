#include "ResponseCertificate.hpp"

#include "ExactInteger.hpp"
#include "ExactRational.hpp"
#include "vss/math/Core.hpp"
#include "vss/math/Error.hpp"
#include "vss/math/Limits.hpp"
#include "vss/math/VectorView.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vss::math::signal::detail {
namespace {
using Rational = ExactRational;
using Polynomial = std::vector<Rational, CountedAllocator<Rational>>;
using PolynomialList = std::vector<Polynomial, CountedAllocator<Polynomial>>;

Rational integer(CertificateBudget& b, std::int64_t n) {
  return Rational(b, n);
}
Rational add(Rational a, const Rational& b) {
  a.add(b);
  return a;
}
Rational sub(Rational a, const Rational& b) {
  a.subtract(b);
  return a;
}
Rational mul(Rational a, const Rational& b) {
  a.multiply(b);
  return a;
}
Rational div(Rational a, const Rational& b) {
  a.divide(b);
  return a;
}
Rational abs(Rational a) {
  if (a.numerator().sign() < 0) {
    a.negate();
  }
  return a;
}
Rational min(Rational a, const Rational& b) {
  if (a.compare(b) > 0) {
    a = b;
  }
  return a;
}
Rational max(Rational a, const Rational& b) {
  if (a.compare(b) < 0) {
    a = b;
  }
  return a;
}

struct Interval {
  Rational lo;
  Rational hi;
};
Interval point(const Rational& x) { return {.lo = x, .hi = x}; }
Interval iadd(const Interval& a, const Interval& b) {
  return {.lo = add(a.lo, b.lo), .hi = add(a.hi, b.hi)};
}
Interval imul(const Interval& a, const Interval& b) {
  const Rational p1 = mul(a.lo, b.lo);
  const Rational p2 = mul(a.lo, b.hi);
  const Rational p3 = mul(a.hi, b.lo);
  const Rational p4 = mul(a.hi, b.hi);
  Rational lo = min(min(p1, p2), min(p3, p4));
  Rational hi = max(max(p1, p2), max(p3, p4));
  return {.lo = std::move(lo), .hi = std::move(hi)};
}
Rational dyadicRounded(const Rational& value, std::size_t bits, bool roundUp,
                       CertificateBudget& b) {
  ExactInteger scaled(value.numerator());
  scaled.shiftLeft(bits);
  ExactInteger q = scaled.quotient(value.denominator());
  const ExactInteger r = scaled.remainder(value.denominator());
  if (!r.isZero()) {
    if (roundUp && scaled.sign() > 0) {
      q.add(ExactInteger(b, 1));
    }
    if (!roundUp && scaled.sign() < 0) {
      q.subtract(ExactInteger(b, 1));
    }
  }
  ExactInteger denominator(b, 1);
  denominator.shiftLeft(bits);
  return Rational(b, std::move(q), std::move(denominator));
}
Interval quantize(const Interval& value, std::size_t bits,
                  CertificateBudget& b) {
  return {.lo = dyadicRounded(value.lo, bits, false, b),
          .hi = dyadicRounded(value.hi, bits, true, b)};
}
bool spansZero(const Interval& x, CertificateBudget& b) {
  const Rational zero(b, 0);
  return x.lo.compare(zero) <= 0 && x.hi.compare(zero) >= 0;
}
Interval magnitude(const Interval& x, CertificateBudget& b) {
  if (spansZero(x, b)) {
    return {.lo = Rational(b, 0), .hi = max(abs(x.lo), abs(x.hi))};
  }
  return {.lo = min(abs(x.lo), abs(x.hi)), .hi = max(abs(x.lo), abs(x.hi))};
}

Polynomial polynomial(CertificateBudget& b) {
  return Polynomial{CountedAllocator<Rational>(b)};
}
void trim(Polynomial& p) {
  while (!p.empty() && p.back().isZero()) {
    p.pop_back();
  }
}
Polynomial derivative(const Polynomial& p, CertificateBudget& b) {
  auto d = polynomial(b);
  if (p.size() < 2U) {
    return d;
  }
  d.reserve(p.size() - 1U);
  for (std::size_t i = 1U; i < p.size(); ++i) {
    d.push_back(mul(p[i], integer(b, static_cast<std::int64_t>(i))));
  }
  trim(d);
  return d;
}
Polynomial pAdd(const Polynomial& a, const Polynomial& b,
                CertificateBudget& budget, bool subtract = false) {
  auto out = polynomial(budget);
  out.reserve(std::max(a.size(), b.size()));
  for (std::size_t i = 0U; i < std::max(a.size(), b.size()); ++i) {
    Rational x(budget, 0);
    if (i < a.size()) {
      x = a[i];
    }
    if (i < b.size()) {
      if (subtract) {
        x.subtract(b[i]);
      } else {
        x.add(b[i]);
      }
    }
    out.push_back(std::move(x));
  }
  trim(out);
  return out;
}
Polynomial pScale(const Polynomial& a, const Rational& scale,
                  CertificateBudget& b) {
  auto out = polynomial(b);
  out.reserve(a.size());
  for (const auto& x : a) {
    out.push_back(mul(x, scale));
  }
  trim(out);
  return out;
}
struct Division {
  Polynomial quotient;
  Polynomial remainder;
};
Division pDivide(const Polynomial& numerator, const Polynomial& denominator,
                 CertificateBudget& b) {
  if (denominator.empty()) {
    throw std::domain_error("zero polynomial divisor");
  }
  auto rem = polynomial(b);
  rem = numerator;
  auto quotient = polynomial(b);
  if (rem.size() >= denominator.size()) {
    quotient.reserve(rem.size() - denominator.size() + 1U);
    for (std::size_t i = 0U; i <= rem.size() - denominator.size(); ++i) {
      quotient.emplace_back(b, 0);
    }
  }
  while (!rem.empty() && rem.size() >= denominator.size()) {
    const std::size_t shift = rem.size() - denominator.size();
    Rational const factor = div(rem.back(), denominator.back());
    quotient[shift] = factor;
    for (std::size_t j = 0U; j < denominator.size(); ++j) {
      rem[shift + j].subtract(mul(factor, denominator[j]));
    }
    trim(rem);
  }
  trim(quotient);
  return {.quotient = std::move(quotient), .remainder = std::move(rem)};
}
Polynomial pGcd(Polynomial a, Polynomial b, CertificateBudget& budget) {
  while (!b.empty()) {
    auto division = pDivide(a, b, budget);
    a = std::move(b);
    b = std::move(division.remainder);
  }
  if (!a.empty()) {
    a = pScale(a, div(integer(budget, 1), a.back()), budget);
  }
  return a;
}
Rational evaluate(const Polynomial& p, const Rational& x,
                  CertificateBudget& b) {
  Rational value(b, 0);
  for (std::size_t i = p.size(); i > 0U; --i) {
    value.multiply(x);
    value.add(p[i - 1U]);
  }
  return value;
}
Interval evaluate(const Polynomial& p, const Interval& x,
                  CertificateBudget& b) {
  Interval value{.lo = Rational(b, 0), .hi = Rational(b, 0)};
  for (std::size_t i = p.size(); i > 0U; --i) {
    value = iadd(imul(value, x), point(p[i - 1U]));
  }
  return value;
}
Polynomial squareFree(Polynomial p, CertificateBudget& b) {
  if (p.size() < 2U) {
    return p;
  }
  auto d = derivative(p, b);
  auto g = pGcd(p, d, b);
  auto divided = pDivide(p, g, b);
  if (!divided.remainder.empty()) {
    throw std::logic_error("non-exact square-free quotient");
  }
  return std::move(divided.quotient);
}
PolynomialList sturm(const Polynomial& input, CertificateBudget& b) {
  PolynomialList sequence{CountedAllocator<Polynomial>(b)};
  if (input.empty()) {
    return sequence;
  }
  sequence.push_back(squareFree(input, b));
  if (sequence.back().size() < 2U) {
    return sequence;
  }
  sequence.push_back(derivative(sequence.front(), b));
  while (!sequence.back().empty()) {
    auto rem =
        pDivide(sequence[sequence.size() - 2U], sequence.back(), b).remainder;
    if (rem.empty()) {
      break;
    }
    rem = pScale(rem, Rational(b, -1), b);
    // Positive normalization controls coefficient growth without changing
    // signs.
    Rational const scale = abs(rem.back());
    if (scale.compare(Rational(b, 0)) != 0) {
      for (auto& c : rem) {
        c.divide(scale);
      }
    }
    sequence.push_back(std::move(rem));
  }
  return sequence;
}
int variations(const PolynomialList& chain, const Rational& x,
               CertificateBudget& b) {
  int previous = 0;
  int count = 0;
  for (const auto& p : chain) {
    const int current = evaluate(p, x, b).numerator().sign();
    if (current == 0) {
      continue;
    }
    if (previous != 0 && current != previous) {
      ++count;
    }
    previous = current;
  }
  return count;
}
int rootsBetween(const PolynomialList& chain, const Rational& a,
                 const Rational& bValue, CertificateBudget& b) {
  return variations(chain, a, b) - variations(chain, bValue, b);
}

Polynomial divideLinear(const Polynomial& p, const Rational& root,
                        CertificateBudget& b) {
  auto linear = polynomial(b);
  linear.emplace_back(root);
  linear.back().negate();
  linear.emplace_back(b, 1);
  auto result = pDivide(p, linear, b);
  if (!result.remainder.empty()) {
    throw std::logic_error("root factor not exact");
  }
  return std::move(result.quotient);
}

struct RootInterval {
  Rational lo;
  Rational hi;
};
using RootList = std::vector<RootInterval, CountedAllocator<RootInterval>>;
RootList isolate(Polynomial p, CertificateBudget& b) {
  RootList found{CountedAllocator<RootInterval>(b)};
  if (p.size() < 2U) {
    return found;
  }
  p = squareFree(std::move(p), b);
  const Rational minusOne(b, -1);
  const Rational plusOne(b, 1);
  for (;;) {
    bool restarted = false;
    RootList passRoots{CountedAllocator<RootInterval>(b)};
    if (evaluate(p, minusOne, b).isZero()) {
      found.push_back({minusOne, minusOne});
      p = divideLinear(p, minusOne, b);
      restarted = true;
    } else if (evaluate(p, plusOne, b).isZero()) {
      found.push_back({plusOne, plusOne});
      p = divideLinear(p, plusOne, b);
      restarted = true;
    }
    if (restarted) {
      if (p.size() < 2U) {
        break;
      }
      continue;
    }
    auto chain = sturm(p, b);
    struct Pending {
      Rational lo;
      Rational hi;
      int count;
    };
    std::vector<Pending, CountedAllocator<Pending>> pending{
        CountedAllocator<Pending>(b)};
    const int total = rootsBetween(chain, minusOne, plusOne, b);
    if (total > 0) {
      pending.push_back({minusOne, plusOne, total});
    }
    while (!pending.empty()) {
      Pending const interval = std::move(pending.back());
      pending.pop_back();
      if (interval.count == 1) {
        passRoots.push_back({interval.lo, interval.hi});
        continue;
      }
      b.refine();
      Rational const mid = interval.lo.midpoint(interval.hi);
      if (evaluate(p, mid, b).isZero()) {
        found.push_back({mid, mid});
        p = divideLinear(p, mid, b);
        restarted = true;
        break;
      }
      const int left = rootsBetween(chain, interval.lo, mid, b);
      const int right = interval.count - left;
      if (right > 0) {
        pending.push_back({mid, interval.hi, right});
      }
      if (left > 0) {
        pending.push_back({interval.lo, mid, left});
      }
    }
    if (restarted) {
      if (p.size() < 2U) {
        break;
      }
      continue;
    }
    found.insert(found.end(), passRoots.begin(), passRoots.end());
    break;
  }
  return found;
}

Interval atanReciprocal(std::int64_t q, CertificateBudget& b) {
  Rational z(b, 1);
  const Rational denominator(b, q);
  z.divide(denominator);
  const Rational z2 = mul(z, z);
  Rational term(z);
  Rational sum(b, 0);
  Rational next(b, 0);
  const std::size_t terms = q == 5 ? 32U : 10U;
  for (std::size_t k = 0U; k < terms; ++k) {
    Rational const divided =
        div(term, integer(b, static_cast<std::int64_t>((2U * k) + 1U)));
    if ((k & 1U) == 0U) {
      sum.add(divided);
    } else {
      sum.subtract(divided);
    }
    term.multiply(z2);
  }
  next = div(term, integer(b, static_cast<std::int64_t>((2U * terms) + 1U)));
  if ((terms & 1U) != 0U) {
    next.negate();
  }
  Rational const other = add(sum, next);
  return {.lo = min(sum, other), .hi = max(sum, other)};
}
Interval piInterval(CertificateBudget& b) {
  const auto a = atanReciprocal(5, b);
  const auto c = atanReciprocal(239, b);
  const Rational sixteen(b, 16);
  const Rational four(b, 4);
  Interval const left{.lo = mul(a.lo, sixteen), .hi = mul(a.hi, sixteen)};
  Interval const right{.lo = mul(c.lo, four), .hi = mul(c.hi, four)};
  return {.lo = sub(left.lo, right.hi), .hi = sub(left.hi, right.lo)};
}
Rational power(Rational base, std::size_t exponent, CertificateBudget& b) {
  Rational result(b, 1);
  while (exponent != 0U) {
    if ((exponent & 1U) != 0U) {
      result.multiply(base);
    }
    exponent >>= 1U;
    if (exponent != 0U) {
      base.multiply(base);
    }
  }
  return result;
}
Interval cosine(Scalar frequency, CertificateBudget& b,
                std::optional<Interval>& piCache) {
  if (frequency == 0.0) {
    return point(Rational(b, 1));
  }
  if (frequency == 0.25) {
    return point(Rational(b, 0));
  }
  if (frequency == 0.5) {
    return point(Rational(b, -1));
  }
  const Rational f = Rational::fromBinary64(b, frequency);
  if (!piCache) {
    piCache = piInterval(b);
  }
  const auto& pi = *piCache;
  Rational const twoF = mul(f, Rational(b, 2));
  Interval theta{.lo = mul(pi.lo, twoF), .hi = mul(pi.hi, twoF)};
  constexpr std::size_t precision = 128U;
  theta = quantize(theta, precision, b);
  const Interval angleSquared = quantize(imul(theta, theta), precision, b);
  constexpr std::size_t order = 20U;
  ExactInteger factorial(b, 1);
  for (std::size_t i = 2U; i <= 2U * order; ++i) {
    factorial.multiply(ExactInteger(b, static_cast<std::int64_t>(i)));
  }
  Rational coefficient(b, ExactInteger(b, 1), std::move(factorial));
  if ((order & 1U) != 0U) {
    coefficient.negate();
  }
  Interval approximation = point(coefficient);
  for (std::size_t k = order; k > 0U; --k) {
    ExactInteger denominator(b, 1);
    for (std::size_t j = 2U; j <= 2U * (k - 1U); ++j) {
      denominator.multiply(ExactInteger(b, static_cast<std::int64_t>(j)));
    }
    Rational c(b, ExactInteger(b, 1), std::move(denominator));
    if (((k - 1U) & 1U) != 0U) {
      c.negate();
    }
    approximation = quantize(iadd(point(c), imul(angleSquared, approximation)),
                             precision, b);
  }
  ExactInteger tailDenominator(b, 1);
  for (std::size_t j = 2U; j <= (2U * order) + 2U; ++j) {
    tailDenominator.multiply(ExactInteger(b, static_cast<std::int64_t>(j)));
  }
  Rational piUpper(b, 22);
  const Rational seven(b, 7);
  piUpper.divide(seven);
  Rational remainder = power(mul(piUpper, piUpper), order + 1U, b);
  remainder.divide(Rational(b, std::move(tailDenominator), ExactInteger(b, 1)));
  Rational lo = sub(approximation.lo, remainder);
  Rational hi = add(approximation.hi, remainder);
  lo = max(std::move(lo), Rational(b, -1));
  hi = min(std::move(hi), Rational(b, 1));
  return {.lo = std::move(lo), .hi = std::move(hi)};
}

bool outside(const RootInterval& root, const Interval& band) {
  return root.hi.compare(band.lo) < 0 || root.lo.compare(band.hi) > 0;
}
bool contained(const RootInterval& root, const Interval& band) {
  return root.lo.compare(band.lo) >= 0 && root.hi.compare(band.hi) <= 0;
}
void refineRoot(const Polynomial& p, const PolynomialList& chain,
                RootInterval& root, CertificateBudget& b) {
  if (root.lo.compare(root.hi) == 0) {
    return;
  }
  b.refine();
  Rational mid = root.lo.midpoint(root.hi);
  if (evaluate(p, mid, b).isZero()) {
    root.lo = mid;
    root.hi = mid;
    return;
  }
  if (rootsBetween(chain, root.lo, mid, b) != 0) {
    root.hi = std::move(mid);
  } else {
    root.lo = std::move(mid);
  }
}
bool equalAtRoot(const Polynomial& rootPolynomial, const Polynomial& response,
                 const RootInterval& root, const Rational& level,
                 CertificateBudget& b) {
  if (root.lo.compare(root.hi) == 0) {
    return evaluate(response, root.lo, b).compare(level) == 0;
  }
  auto difference = response;
  if (difference.empty()) {
    difference.emplace_back(b, 0);
  }
  difference[0].subtract(level);
  trim(difference);
  auto common = pGcd(squareFree(rootPolynomial, b), std::move(difference), b);
  if (common.size() < 2U) {
    return false;
  }
  const auto chain = sturm(common, b);
  return rootsBetween(chain, root.lo, root.hi, b) != 0;
}

enum class Decision : std::uint8_t { accept, reject, unresolved };
Decision passDecision(const Interval& p, const Rational& low,
                      const Rational& high, CertificateBudget& b) {
  const auto mag = magnitude(p, b);
  if (mag.lo.compare(low) >= 0 && mag.hi.compare(high) <= 0) {
    return Decision::accept;
  }
  if (mag.hi.compare(low) < 0 || mag.lo.compare(high) > 0) {
    return Decision::reject;
  }
  return Decision::unresolved;
}
Decision stopDecision(const Interval& p, const Rational& limit,
                      CertificateBudget& b) {
  const auto mag = magnitude(p, b);
  if (mag.hi.compare(limit) <= 0) {
    return Decision::accept;
  }
  if (mag.lo.compare(limit) > 0) {
    return Decision::reject;
  }
  return Decision::unresolved;
}
Polynomial responsePolynomial(ConstVectorView taps, Index up,
                              CertificateBudget& b) {
  const Index center = taps.size() / 2U;
  Polynomial t0 = polynomial(b);
  t0.emplace_back(b, 1);
  Polynomial response =
      pScale(t0, Rational::fromBinary64(b, taps.at(center)), b);
  if (center == 0U) {
    return pScale(
        response,
        div(Rational(b, 1), Rational(b, static_cast<std::int64_t>(up))), b);
  }
  Polynomial t1 = polynomial(b);
  t1.emplace_back(b, 0);
  t1.emplace_back(b, 1);
  Rational const two(b, 2);
  response = pAdd(
      response,
      pScale(t1, mul(Rational::fromBinary64(b, taps.at(center + 1U)), two), b),
      b);
  Polynomial previous = std::move(t0);
  Polynomial current = std::move(t1);
  for (Index r = 2U; r <= center; ++r) {
    Polynomial xCurrent = polynomial(b);
    xCurrent.emplace_back(b, 0);
    xCurrent.insert(xCurrent.end(), current.begin(), current.end());
    auto next = pAdd(pScale(xCurrent, two, b), previous, b, true);
    const Rational coefficient =
        mul(Rational::fromBinary64(b, taps.at(center + r)), two);
    response = pAdd(response, pScale(next, coefficient, b), b);
    previous = std::move(current);
    current = std::move(next);
  }
  response = pScale(
      response, div(Rational(b, 1), Rational(b, static_cast<std::int64_t>(up))),
      b);
  return response;
}

Status failed(ErrorCode code, const char* message) {
  return Status::failure(code, message);
}
} // namespace

Status certifyResponse(ConstVectorView taps, Index up, Scalar passbandEnd,
                       Scalar stopbandStart, Scalar maxRipple,
                       Scalar maxStopbandGain, bool checkStop,
                       Limits certificateLimits, std::size_t refinementLimit) {
  try {
    CertificateBudget budget(certificateLimits.bytes,
                             certificateLimits.elements, refinementLimit);
    auto response = responsePolynomial(taps, up, budget);
    Rational sumAbs(budget, 0);
    for (Index i = 0U; i < taps.size(); ++i) {
      sumAbs.add(abs(Rational::fromBinary64(budget, taps.at(i))));
    }
    Rational eps(budget, ExactInteger(budget, 1), ExactInteger(budget, 1));
    ExactInteger epsDenominator(budget, 1);
    epsDenominator.shiftLeft(52U);
    eps = Rational(budget, ExactInteger(budget, 1), std::move(epsDenominator));
    Rational error = mul(
        mul(Rational(budget, 64), eps),
        Rational(budget,
                 static_cast<std::int64_t>(std::max<Index>(1U, taps.size()))));
    Rational normalized =
        div(sumAbs, Rational(budget, static_cast<std::int64_t>(up)));
    if (normalized.compare(Rational(budget, 1)) < 0) {
      normalized = Rational(budget, 1);
    }
    error.multiply(normalized);
    Rational low =
        sub(sub(Rational(budget, 1), Rational::fromBinary64(budget, maxRipple)),
            error);
    if (low.compare(Rational(budget, 0)) < 0) {
      low = Rational(budget, 0);
    }
    Rational const high =
        add(add(Rational(budget, 1), Rational::fromBinary64(budget, maxRipple)),
            error);
    Rational const stop =
        add(Rational::fromBinary64(budget, maxStopbandGain), error);

    std::optional<Interval> piCache;
    const auto passLoX = cosine(passbandEnd, budget, piCache);
    const auto passHiX = cosine(0.0, budget, piCache);
    const Interval passBand{.lo = passLoX.lo, .hi = passHiX.hi};
    const Interval passBandInterior{.lo = passLoX.hi, .hi = passHiX.lo};
    const auto passLowValue = evaluate(response, passLoX, budget);
    const auto passHighValue = evaluate(response, passHiX, budget);
    if (passDecision(passLowValue, low, high, budget) == Decision::reject ||
        passDecision(passHighValue, low, high, budget) == Decision::reject) {
      return failed(ErrorCode::InvalidDomain,
                    "passband endpoint violates response bounds");
    }
    if (passDecision(passLowValue, low, high, budget) == Decision::unresolved ||
        passDecision(passHighValue, low, high, budget) ==
            Decision::unresolved) {
      return failed(ErrorCode::NoConvergence,
                    "passband endpoint comparison is unresolved");
    }

    const auto derivativePoly = derivative(response, budget);
    auto extrema = isolate(derivativePoly, budget);
    const auto derivativeChain = sturm(derivativePoly, budget);
    for (auto root : extrema) {
      for (;;) {
        if (outside(root, passBand)) {
          break;
        }
        const auto range =
            evaluate(response, Interval{.lo = root.lo, .hi = root.hi}, budget);
        const auto decision = passDecision(range, low, high, budget);
        if (decision == Decision::accept) {
          break;
        }
        if (decision == Decision::reject && contained(root, passBandInterior)) {
          return failed(ErrorCode::InvalidDomain,
                        "passband extremum violates response bounds");
        }
        if (decision == Decision::unresolved || !contained(root, passBand)) {
          const Rational negativeLow =
              abs(low).compare(Rational(budget, 0)) == 0 ? Rational(budget, 0)
                                                         : Rational(low);
          Rational minusLow(negativeLow);
          minusLow.negate();
          Rational minusHigh(high);
          minusHigh.negate();
          if (equalAtRoot(derivativePoly, response, root, low, budget) ||
              equalAtRoot(derivativePoly, response, root, minusLow, budget) ||
              equalAtRoot(derivativePoly, response, root, high, budget) ||
              equalAtRoot(derivativePoly, response, root, minusHigh, budget)) {
            break;
          }
          if (root.lo.compare(root.hi) == 0) {
            return failed(ErrorCode::NoConvergence,
                          "stationary root overlaps passband edge");
          }
          refineRoot(derivativePoly, derivativeChain, root, budget);
        }
      }
    }

    if (low.compare(Rational(budget, 0)) > 0) {
      auto zeros = isolate(response, budget);
      const auto zeroChain = sturm(response, budget);
      for (auto root : zeros) {
        for (;;) {
          if (outside(root, passBand)) {
            break;
          }
          if (contained(root, passBandInterior)) {
            return failed(
                ErrorCode::InvalidDomain,
                "response zero lies in positive-lower-bound passband");
          }
          if (root.lo.compare(root.hi) == 0) {
            return failed(ErrorCode::NoConvergence,
                          "response zero overlaps passband edge");
          }
          refineRoot(response, zeroChain, root, budget);
        }
      }
    }

    if (checkStop) {
      const auto stopLoX = cosine(stopbandStart, budget, piCache);
      const auto stopHiX = cosine(0.5, budget, piCache);
      const Interval stopBand{.lo = stopHiX.lo, .hi = stopLoX.hi};
      const Interval stopBandInterior{.lo = stopHiX.hi, .hi = stopLoX.lo};
      for (const auto& edge : {stopLoX, stopHiX}) {
        const auto decision =
            stopDecision(evaluate(response, edge, budget), stop, budget);
        if (decision == Decision::reject) {
          return failed(ErrorCode::InvalidDomain,
                        "stopband endpoint violates response bound");
        }
        if (decision == Decision::unresolved) {
          return failed(ErrorCode::NoConvergence,
                        "stopband endpoint comparison is unresolved");
        }
      }
      for (auto root : extrema) {
        for (;;) {
          if (outside(root, stopBand)) {
            break;
          }
          const auto decision = stopDecision(
              evaluate(response, Interval{.lo = root.lo, .hi = root.hi},
                       budget),
              stop, budget);
          if (decision == Decision::accept) {
            break;
          }
          if (decision == Decision::reject &&
              contained(root, stopBandInterior)) {
            return failed(ErrorCode::InvalidDomain,
                          "stopband extremum violates response bound");
          }
          Rational negativeStop(stop);
          negativeStop.negate();
          if (equalAtRoot(derivativePoly, response, root, stop, budget) ||
              equalAtRoot(derivativePoly, response, root, negativeStop,
                          budget)) {
            break;
          }
          if (root.lo.compare(root.hi) == 0) {
            return failed(ErrorCode::NoConvergence,
                          "stationary root overlaps stopband edge");
          }
          refineRoot(derivativePoly, derivativeChain, root, budget);
        }
      }
    }
    return Status::success();
  } catch (const BudgetExceeded&) {
    return failed(ErrorCode::ResourceLimit,
                  "response certificate storage limit exceeded");
  } catch (const std::bad_alloc&) {
    return failed(ErrorCode::ResourceLimit,
                  "response certificate allocation failed");
  } catch (const RefinementLimit&) {
    return failed(ErrorCode::NoConvergence,
                  "response certificate refinement limit reached");
  } catch (const std::length_error&) {
    return failed(ErrorCode::ResourceLimit,
                  "response certificate extent exceeds container limits");
  } catch (const std::domain_error&) {
    return failed(ErrorCode::InvalidDomain,
                  "invalid exact response arithmetic");
  }
}

} // namespace vss::math::signal::detail
