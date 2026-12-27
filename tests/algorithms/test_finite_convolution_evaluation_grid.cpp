#include "Test.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/Result.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

constexpr ProbabilityPolicy policy{.iteration = {.abs = 1e-13,
                                                 .rel = 1e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2e-9};
constexpr Limits limits{
    .elements = 8192U, .bytes = 1048576U, .evaluations = 100000U};
constexpr long double minusInfinity =
    -std::numeric_limits<long double>::infinity();

void checkLog(Scalar actual, long double expected) {
  if (std::isinf(expected)) {
    VSS_CHECK(std::isinf(actual) &&
              std::signbit(actual) == std::signbit(expected));
  } else {
    VSS_CHECK(std::abs(static_cast<long double>(actual) - expected) < 3e-9L);
  }
}

void checkValue(Scalar actual, long double expected) {
  if (std::isinf(expected)) {
    VSS_CHECK(std::isinf(actual) && actual > 0.0);
    return;
  }
  const long double tolerance =
      (5e-9L * expected) + (16.0L * std::numeric_limits<Scalar>::denorm_min());
  VSS_CHECK(std::abs(static_cast<long double>(actual) - expected) <= tolerance);
}

void checkLogs(const Distribution& law, Scalar x, long double logDensity,
               long double logCdf, long double logSurvival) {
  const auto actual = evaluate(law, x, policy);
  VSS_CHECK(actual);
  const auto& value = actual.value();
  checkLog(value.log_density_or_mass, logDensity);
  checkLog(value.log_tails.log_cdf, logCdf);
  checkLog(value.log_tails.log_survival, logSurvival);
  checkValue(value.density_or_mass, std::exp(logDensity));
  checkValue(value.cdf, std::exp(logCdf));
  checkValue(value.survival, std::exp(logSurvival));
}

long double logProbability(long double p) {
  return p == 0.0L ? minusInfinity : std::log(p);
}

long double normalLogSmallTail(long double z) {
  if (z < 26.0L) {
    return std::log(0.5L * std::erfc(z / std::numbers::sqrt2_v<long double>));
  }
  // Alternating Mills expansion avoids underflow of erfc in the far tail.
  const long double inverseSquare = 1.0L / (z * z);
  long double term = 1.0L;
  long double series = 1.0L;
  for (int n = 1; n <= 8; ++n) {
    term *= -(static_cast<long double>((2 * n) - 1) * inverseSquare);
    series += term;
  }
  return (-0.5L * z * z) - std::log(z) -
         (0.5L * std::log(2.0L * std::numbers::pi_v<long double>)) +
         std::log(series);
}

std::array<long double, 3> normalLogs(long double z, long double scale) {
  const long double small = normalLogSmallTail(std::abs(z));
  const long double large = std::log1p(-std::exp(small));
  const long double density =
      (-0.5L * z * z) - std::log(scale) -
      (0.5L * std::log(2.0L * std::numbers::pi_v<long double>));
  return {density, z < 0.0L ? small : large, z < 0.0L ? large : small};
}

long double weightedLog(long double a, long double b, long double p) {
  if (p == 0.0L) {
    return a;
  }
  if (p == 1.0L) {
    return b;
  }
  a += std::log1p(-p);
  b += std::log(p);
  const long double high = std::max(a, b);
  return high + std::log(std::exp(a - high) + std::exp(b - high));
}

void normalGrids() {
  constexpr std::array<Scalar, 3> locations{-2.0, 0.0, 3.0};
  constexpr std::array<Scalar, 3> scales{0.25, 1.0, 4.0};
  constexpr std::array<Scalar, 9> points{-40.0, -20.0, -8.0, -1.0, 0.0,
                                         1.0,   8.0,   20.0, 40.0};
  for (const Scalar meanA : locations) {
    for (const Scalar meanB : locations) {
      for (const Scalar scaleA : scales) {
        for (const Scalar scaleB : scales) {
          const auto a = normal(meanA, scaleA);
          const auto b = normal(meanB, scaleB);
          VSS_CHECK(a && b);
          const std::array<Distribution, 2> terms{a.value(), b.value()};
          const auto sum = finiteConvolution(terms, policy, limits);
          VSS_CHECK(sum);
          const Scalar mean = meanA + meanB;
          const Scalar scale = std::hypot(scaleA, scaleB);
          for (const Scalar z : points) {
            const Scalar x = mean + (scale * z);
            const auto ref =
                normalLogs((static_cast<long double>(x) - mean) / scale, scale);
            checkLogs(sum.value(), x, ref.at(0), ref.at(1), ref.at(2));
          }
        }
      }
    }
  }
  for (const Scalar mean : locations) {
    for (const Scalar scale : scales) {
      const auto gaussian = normal(mean, scale);
      VSS_CHECK(gaussian);
      for (const Scalar p : {0.0, 0.25, 0.5, 1.0}) {
        const auto coin = bernoulli(p);
        VSS_CHECK(coin);
        const std::array<Distribution, 2> terms{gaussian.value(), coin.value()};
        const auto sum = finiteConvolution(terms, policy, limits);
        VSS_CHECK(sum);
        for (const Scalar z : points) {
          const Scalar x = mean + (scale * z);
          const auto a =
              normalLogs((static_cast<long double>(x) - mean) / scale, scale);
          const auto b = normalLogs(
              (static_cast<long double>(x) - mean - 1.0L) / scale, scale);
          checkLogs(sum.value(), x, weightedLog(a.at(0), b.at(0), p),
                    weightedLog(a.at(1), b.at(1), p),
                    weightedLog(a.at(2), b.at(2), p));
        }
      }
    }
  }
}

void addTrials(std::array<long double, 129>& masses, std::size_t& count,
               std::uint64_t trials, long double p) {
  for (std::uint64_t trial = 0U; trial < trials; ++trial) {
    for (std::size_t k = count + 1U; k > 0U; --k) {
      masses.at(k) = (masses.at(k) * (1.0L - p)) + (masses.at(k - 1U) * p);
    }
    masses.at(0) *= 1.0L - p;
    ++count;
  }
}

void binomialGrid() {
  constexpr std::array<std::uint64_t, 5> trials{0U, 1U, 2U, 16U, 64U};
  constexpr std::array<Scalar, 4> probabilities{0.0, 0.25, 0.5, 1.0};
  for (const std::uint64_t n : trials) {
    for (const std::uint64_t m : trials) {
      for (const Scalar p : probabilities) {
        for (const Scalar q : probabilities) {
          const auto a = binomial(n, p);
          const auto b = binomial(m, q);
          VSS_CHECK(a && b);
          const std::array<Distribution, 2> terms{a.value(), b.value()};
          const auto sum = finiteConvolution(terms, policy, limits);
          VSS_CHECK(sum);
          std::array<long double, 129> masses{};
          masses.at(0) = 1.0L;
          std::size_t count = 0U;
          addTrials(masses, count, n, p);
          addTrials(masses, count, m, q);
          for (std::size_t k = 0U; k <= count; ++k) {
            long double lower = 0.0L;
            long double upper = 0.0L;
            for (std::size_t j = 0U; j <= count; ++j) {
              if (j <= k) {
                lower += masses.at(j);
              } else {
                upper += masses.at(j);
              }
            }
            const auto logMass = logProbability(masses.at(k));
            const auto logLower = logProbability(std::min(lower, 1.0L));
            const auto logUpper = logProbability(std::min(upper, 1.0L));
            checkLogs(sum.value(), static_cast<Scalar>(k), logMass, logLower,
                      logUpper);
            checkLogs(sum.value(), static_cast<Scalar>(k) + 0.5, minusInfinity,
                      logLower, logUpper);
          }
          checkLogs(sum.value(), -1.0, minusInfinity, minusInfinity, 0.0L);
          checkLogs(sum.value(), static_cast<Scalar>(count) + 1.0,
                    minusInfinity, 0.0L, minusInfinity);
        }
      }
    }
  }
}

long double uniformSumSmallCdf(long double t, long double a, long double b) {
  const long double shortWidth = std::min(a, b);
  const long double longWidth = std::max(a, b);
  if (t <= 0.0L) {
    return 0.0L;
  }
  if (t < shortWidth) {
    return (t * t) / (2.0L * a * b);
  }
  return (t - (shortWidth / 2.0L)) / longWidth;
}

void uniformGrid() {
  for (const Scalar lowerA : {-2.0, 0.0, 3.0}) {
    for (const Scalar lowerB : {-2.0, 0.0, 3.0}) {
      for (const Scalar a : {0.25, 1.0, 4.0}) {
        for (const Scalar b : {0.25, 1.0, 4.0}) {
          const auto left = uniform(lowerA, lowerA + a);
          const auto right = uniform(lowerB, lowerB + b);
          VSS_CHECK(left && right);
          const std::array<Distribution, 2> terms{left.value(), right.value()};
          const auto sum = finiteConvolution(terms, policy, limits);
          VSS_CHECK(sum);
          const Scalar lower = lowerA + lowerB;
          const Scalar total = a + b;
          const Scalar delta = std::min(a, b) * 0x1p-12;
          for (const Scalar t :
               {-delta, 0.0, delta, a - delta, a, a + delta, b - delta, b,
                b + delta, total / 2.0, total - delta, total, total + delta}) {
            const long double x = t;
            const long double widthA = a;
            const long double widthB = b;
            const long double width = total;
            const auto tail = [&](long double coordinate) {
              if (coordinate <= (width / 2.0L)) {
                return uniformSumSmallCdf(coordinate, widthA, widthB);
              }
              return 1.0L -
                     uniformSumSmallCdf(width - coordinate, widthA, widthB);
            };
            const long double density =
                x <= 0.0L || x >= width
                    ? 0.0L
                    : std::min({x, widthA, widthB, width - x}) /
                          (widthA * widthB);
            checkLogs(sum.value(), lower + t, logProbability(density),
                      logProbability(tail(x)), logProbability(tail(width - x)));
          }
        }
      }
    }
  }
}

long double gaussianCdf(long double z) {
  return 0.5L * std::erfc(-z / std::numbers::sqrt2_v<long double>);
}

long double gaussianIntegral(long double z) {
  const long double density = std::exp((-0.5L * z) * z) /
                              std::sqrt(2.0L * std::numbers::pi_v<long double>);
  return (z * gaussianCdf(z)) + density;
}

void normalUniformGrid() {
  for (const Scalar mean : {-2.0, 0.0, 3.0}) {
    for (const Scalar scale : {0.25, 1.0, 4.0}) {
      for (const Scalar lower : {-2.0, 0.0, 3.0}) {
        for (const Scalar width : {0.25, 1.0, 4.0}) {
          const auto gaussian = normal(mean, scale);
          const auto bounded = uniform(lower, lower + width);
          VSS_CHECK(gaussian && bounded);
          const std::array<Distribution, 2> terms{gaussian.value(),
                                                  bounded.value()};
          const auto sum = finiteConvolution(terms, policy, limits);
          VSS_CHECK(sum);
          for (const Scalar x :
               {mean + lower - (8.0 * scale), mean + lower,
                mean + lower + (scale / 2.0), mean + lower + (width / 2.0),
                mean + lower + width, mean + lower + width + (8.0 * scale)}) {
            const long double hi =
                (static_cast<long double>(x) - mean - lower) / scale;
            const long double lo =
                (static_cast<long double>(x) - mean - lower - width) / scale;
            const long double density =
                (hi < 0.0L ? gaussianCdf(hi) - gaussianCdf(lo)
                           : gaussianCdf(-lo) - gaussianCdf(-hi)) /
                width;
            const long double cdf =
                (scale / static_cast<long double>(width)) *
                (gaussianIntegral(hi) - gaussianIntegral(lo));
            const long double survival =
                (scale / static_cast<long double>(width)) *
                (gaussianIntegral(-lo) - gaussianIntegral(-hi));
            checkLogs(sum.value(), x, logProbability(density),
                      logProbability(cdf), logProbability(survival));
          }
        }
      }
    }
  }
}

long double logAdd(long double a, long double b) {
  if (a == minusInfinity) {
    return b;
  }
  if (b == minusInfinity) {
    return a;
  }
  const long double high = std::max(a, b);
  return high + std::log1p(std::exp(std::min(a, b) - high));
}

template <typename LogMass>
void countReferences(const Distribution& law, const std::array<int, 7>& points,
                     int cutoff, LogMass logMass) {
  for (const int k : points) {
    long double lower = minusInfinity;
    long double upper = minusInfinity;
    for (int j = 0; j <= cutoff; ++j) {
      if (j <= k) {
        lower = logAdd(lower, logMass(j));
      } else {
        upper = logAdd(upper, logMass(j));
      }
    }
    lower = std::min(lower, 0.0L);
    upper = std::min(upper, 0.0L);
    checkLogs(law, static_cast<Scalar>(k), logMass(k), lower, upper);
    checkLogs(law, static_cast<Scalar>(k) + 0.5, minusInfinity, lower, upper);
  }
}

void countClosureGrids() {
  // The cutoffs put the remaining upper mass far below binary64 precision
  // for every rate, success probability and queried step in this grid.
  for (const Scalar a : {0.0, 1.0, 2.0, 8.0, 15.0, 1000.0}) {
    for (const Scalar b : {0.0, 1.0, 2.0, 8.0, 15.0, 1000.0}) {
      const auto left = poisson(a);
      const auto right = poisson(b);
      VSS_CHECK(left && right);
      const std::array<Distribution, 2> terms{left.value(), right.value()};
      const auto sum = finiteConvolution(terms, policy, limits);
      VSS_CHECK(sum);
      const long double rate = static_cast<long double>(a) + b;
      const int center = static_cast<int>(rate);
      const int spread = static_cast<int>(std::sqrt(rate));
      const std::array<int, 7> points{0,
                                      1,
                                      2,
                                      std::max(0, center - (8 * spread)),
                                      std::max(0, center - spread),
                                      center,
                                      center + (8 * spread) + 1};
      const auto mass = [rate](int k) {
        if (rate == 0.0L) {
          return k == 0 ? 0.0L : minusInfinity;
        }
        return (-rate + (static_cast<long double>(k) * std::log(rate))) -
               std::lgamma(static_cast<long double>(k) + 1.0L);
      };
      countReferences(sum.value(), points, 4000, mass);
    }
  }
  for (const Scalar p : {0.1, 0.25, 0.5, 1.0}) {
    for (const Scalar a : {0.5, 1.0, 2.0, 8.0}) {
      for (const Scalar b : {0.5, 1.0, 2.0, 8.0}) {
        const auto left = negativeBinomial(a, p);
        const auto right = negativeBinomial(b, p);
        VSS_CHECK(left && right);
        const std::array<Distribution, 2> terms{left.value(), right.value()};
        const auto sum = finiteConvolution(terms, policy, limits);
        VSS_CHECK(sum);
        const long double shape = static_cast<long double>(a) + b;
        const long double probability = p;
        const auto mass = [shape, probability](int k) {
          if (probability == 1.0L) {
            return k == 0 ? 0.0L : minusInfinity;
          }
          const long double count = k;
          return ((std::lgamma(count + shape) - std::lgamma(shape)) -
                  std::lgamma(count + 1.0L)) +
                 (shape * std::log(probability)) +
                 (count * std::log1p(-probability));
        };
        constexpr std::array<int, 7> points{0, 1, 2, 8, 16, 64, 256};
        countReferences(sum.value(), points, 5000, mass);
      }
    }
  }
}
// Reference log tails computed with mpmath 1.3.0 at 300 decimal digits.
// log(gammainc(shape, 0, x, regularized=True)) and its upper counterpart.
struct GammaReference {
  long double shape;
  std::array<std::array<long double, 2>, 5> tails;
};
constexpr std::array<GammaReference, 15> gammaReferences{{
    GammaReference{
        .shape = 5.0e-1L,
        .tails = {{
            {-9.59916333695622319333e-1L, -4.82764581033673299462e-1L},
            {-1.71143315241040956651e-1L, -1.84960550993324824858L},
            {-6.3344489886078091871e-5L, -9.66695430596734551844L},
            {-1.122429717298292708e-29L, -6.66594719708051614897e+1L},
            {-2.32848575157153069336e-113L, -2.59346897344050304672e+2L},
        }}},
    GammaReference{
        .shape = 1.25L,
        .tails = {{
            {-2.79302331598987371512L, -6.31909480316672961603e-2L},
            {-6.42052587234493611185e-1L, -7.46993669168633962907e-1L},
            {-6.40573175220442952607e-4L, -7.35346746561708755435L},
            {-5.02401516892367451306e-28L, -6.28581531553798069875e+1L},
            {-2.92263254593771736905e-111L, -2.5451446055538915402e+2L},
        }}},
    GammaReference{
        .shape = 2L,
        .tails = {{
            {-4.93492717749650884484L, -7.21696434361654546121e-3L},
            {-1.33089326820405453357L, -3.06852819440054690583e-1L},
            {-3.02373052009837545703e-3L, -5.80277542266378061721L},
            {-1.04247707885661460443e-26L, -5.98256127301043628893e+1L},
            {-1.70037909157433771208e-109L, -2.50450923915104780202e+2L},
        }}},
    GammaReference{
        .shape = 2.25L,
        .tails = {{
            {-5.70068990520898499559L, -3.34926037058626709133e-3L},
            {-1.60188102650687336754L, -2.25041729527722878359e-1L},
            {-4.63468989368147195279e-3L, -5.3765024374895728852L},
            {-2.61264076112942255405e-26L, -5.89068509221475736398e+1L},
            {-6.00895519299718338506e-109L, -2.49188524247675819134e+2L},
        }}},
    GammaReference{
        .shape = 3L,
        .tails = {{
            {-8.12353908982205123753L, -2.96521499042764136593e-4L},
            {-2.52196826003139978552L, -8.37092681258449348165e-2L},
            {-1.38494298912386001289e-2L, -4.28642793329569219613L},
            {-3.38885241172927178334e-25L, -5.63441359823839433006e+1L},
            {-2.18502021397830750746e-107L, -2.45594979870609473932e+2L},
        }}},
    GammaReference{
        .shape = 4L,
        .tails = {{
            {-1.15956101706509058024e+1L, -9.2064561238843354657e-6L},
            {-3.96393981646950486093L, -1.91707469882737631435e-2L},
            {-4.33043563572167565803e-2L, -3.16107608358568334358L},
            {-7.34604194270596253384e-24L, -5.32678805748780492452e+1L},
            {-1.87189088315317113296e-105L, -2.41144485676932165586e+2L},
        }}},
    GammaReference{
        .shape = 1.625e+1L,
        .tails = {{
            {-6.5283277521624920742e+1L, -4.44460132910081732192e-29L},
            {-3.2315107887793964412e+1L, -9.24117005639490898355e-15L},
            {-4.99351858823348095193L, -6.80486087770664673153e-3L},
            {-2.81831830147802198662e-13L, -2.88974658488519147479e+1L},
            {-1.43833662520785338162e-87L, -1.99961415765944412718e+2L},
        }}},
    GammaReference{
        .shape = 17L,
        .tails = {{
            {-6.89736135595680641318e+1L, -1.10953302682582092263e-30L},
            {-3.44480949745963900707e+1L, -1.09492013037818409059e-15L},
            {-5.59456366584662284865L, -3.72495030257251713641e-3L},
            {-8.04449034894181974761e-13L, -2.7848618780523655066e+1L},
            {-1.14747080437325926333e-86L, -1.97884757777671013987e+2L},
        }}},
    GammaReference{
        .shape = 18L,
        .tails = {{
            {-7.39437944643531682176e+1L, -7.70225855322147595281e-33L},
            {-3.73415306478093515202e+1L, -6.06428067721557350334e-17L},
            {-6.4413447096496433839L, -1.59553360689344449216e-3L},
            {-3.09080686198250480657e-12L, -2.6502588938723745436e+1L},
            {-1.7351519062600930247e-85L, -1.95168637940887292477e+2L},
        }}},
    GammaReference{
        .shape = 32L,
        .tails = {{
            {-1.4822129414393214338e+2L, -4.24922622086199080788e-65L},
            {-8.25272164159240504766e+1L, -1.44173454214139764463e-36L},
            {-2.27410869466490134353e+1L, -1.32944821918634772757e-10L},
            {-3.61702763660213484259e-6L, -1.25298597727841821429e+1L},
            {-4.13831956035701508802e-71L, -1.62063251800436468802e+2L},
        }}},
    GammaReference{
        .shape = 6.425e+1L,
        .tails = {{
            {-3.39937553716448022654e+2L, -2.32807104419801719387e-148L},
            {-2.07194911484725147503e+2L, -1.03846834742290539437e-90L},
            {-8.04757268166176218083e+1L, -1.12159461731520052353e-35L},
            {-6.84895611682339907155e-1L, -7.01467404733185526695e-1L},
            {-3.2821792916538785824e-47L, -1.07032991750764979613e+2L},
        }}},
    GammaReference{
        .shape = 65L,
        .tails = {{
            {-3.44629391280296047499e+2L, -2.13479936667570765535e-150L},
            {-2.10327322809816040928e+2L, -4.52902074767770696268e-92L},
            {-8.20499563010468454518e+1L, -2.32357522963253681598e-36L},
            {-7.61809196037280452188e-1L, -6.28898248254112361121e-1L},
            {-9.30570178028078827273e-47L, -1.05990872063772833582e+2L},
        }}},
    GammaReference{
        .shape = 66L,
        .tails = {{
            {-3.5089851588263081301e+2L, -4.04306612299526434052e-153L},
            {-2.14517206990215873041e+2L, -6.86057838745969625993e-94L},
            {-8.41622126710520612557e+1L, -2.81070620345928880192e-37L},
            {-8.72789782738488790006e-1L, -5.40914443252617230588e-1L},
            {-3.68403875152183752799e-46L, -1.04614904640517072589e+2L},
        }}},
    GammaReference{
        .shape = 80L,
        .tails = {{
            {-4.40151903247359521155e+2L, -6.98967882562704044946e-192L},
            {-2.7466070367002729229e+2L, -5.20441596509920688096e-120L},
            {-1.15213956879617471571e+2L, -9.18785830607202252029e-51L},
            {-3.51921503760107267291L, -3.00702921251819773212e-2L},
            {-1.9016143789771262341e-38L, -8.68555303352233706388e+1L},
        }}},
    GammaReference{
        .shape = 128L,
        .tails = {{
            {-7.62698026367448536058e+2L, 0.0L},
            {-4.97397696816164267461e+2L, -9.61446142607979530264e-217L},
            {-2.38172972848276955925e+2L, -3.65419865565064279285e-104L},
            {-2.73901419462860125547e+1L, -1.27236728542647505758e-12L},
            {-3.03795975190583524106e-19L, -4.26379306110216393941e+1L},
        }}},
}};

// Independent 100-digit log tails at the incomplete-gamma branch switch.
struct GammaSwitchReference {
  long double shape;
  std::array<std::array<long double, 2>, 3> tails;
};
constexpr std::array<GammaSwitchReference, 15> gammaSwitchReferences{{
    GammaSwitchReference{
        .shape = 5.0e-1L,
        .tails = {{
            {-8.6963685621230547646e-2L, -2.4854314050100982402L},
            {-8.6936307076773896013e-2L, -2.4857327909860796369L},
            {-8.690893819235174115e-2L, -2.4860341696871448582L},
        }}},
    GammaSwitchReference{
        .shape = 1.25L,
        .tails = {{
            {-1.6845926943618768568e-1L, -1.8641087584876913276L},
            {-1.6841811647098070016e-1L, -1.8643330795202830874L},
            {-1.6837697412851544362e-1L, -1.8645574021922107438L},
        }}},
    GammaSwitchReference{
        .shape = 2L,
        .tails = {{
            {-2.221249971879778028e-1L, -1.6135225352740803251L},
            {-2.2207945950008767602e-1L, -1.6137056388801093812L},
            {-2.2203393129640788501e-1L, -1.6138887462114287426L},
        }}},
    GammaSwitchReference{
        .shape = 2.25L,
        .tails = {{
            {-2.3638911727176267135e-1L, -1.5581433460193285689L},
            {-2.3634293331105689836e-1L, -1.5583165545920165181L},
            {-2.3629675842090505711e-1L, -1.5584897671433818271L},
        }}},
    GammaSwitchReference{
        .shape = 3L,
        .tails = {{
            {-2.7199126025511911497e-1L, -1.4349004042700498316L},
            {-2.7194430407872768518e-1L, -1.4350506425384632639L},
            {-2.7189735583831685375e-1L, -1.4352008850391591693L},
        }}},
    GammaSwitchReference{
        .shape = 4L,
        .tails = {{
            {-3.0796667147800876123e-1L, -1.327798354477488963L},
            {-3.0792003929888539315e-1L, -1.3279276642024449314L},
            {-3.0787341384760364856e-1L, -1.3280569780208324993L},
        }}},
    GammaSwitchReference{
        .shape = 1.625e+1L,
        .tails = {{
            {-4.6585840723897059969e-1L, -9.8777637065452343239e-1L},
            {-4.6582337722559093812e-1L, -9.8783540799990067838e-1L},
            {-4.6578834943076914135e-1L, -9.8789444715964700119e-1L},
        }}},
    GammaSwitchReference{
        .shape = 17L,
        .tails = {{
            {-4.7011873150468474556e-1L, -9.8063744534976143891e-1L},
            {-4.7008419739787705234e-1L, -9.8069498718142776606e-1L},
            {-4.7004966542036908016e-1L, -9.8075253076331137453e-1L},
        }}},
    GammaSwitchReference{
        .shape = 18L,
        .tails = {{
            {-4.7542984568086858587e-1L, -9.7185048123867147376e-1L},
            {-4.7539594078824369752e-1L, -9.7190618372414017003e-1L},
            {-4.753620379163883547e-1L, -9.7196188788094846939e-1L},
        }}},
    GammaSwitchReference{
        .shape = 32L,
        .tails = {{
            {-5.2355968516868974872e-1L, -8.9748861526300279794e-1L},
            {-5.2353200244610763132e-1L, -8.9752885163548636656e-1L},
            {-5.2350432089942207027e-1L, -8.9756908903161569793e-1L},
        }}},
    GammaSwitchReference{
        .shape = 6.425e+1L,
        .tails = {{
            {-5.6955548196455537457e-1L, -8.3419677753324040101e-1L},
            {-5.6953452397099635853e-1L, -8.3422408569317839527e-1L},
            {-5.6951356657349375848e-1L, -8.3425139439451129977e-1L},
        }}},
    GammaSwitchReference{
        .shape = 65L,
        .tails = {{
            {-5.7021692483748429045e-1L, -8.3333559749056234366e-1L},
            {-5.7019606848465486024e-1L, -8.3336273186251327193e-1L},
            {-5.7017521272109789882e-1L, -8.3338986677000536086e-1L},
        }}},
    GammaSwitchReference{
        .shape = 66L,
        .tails = {{
            {-5.7108220456031574744e-1L, -8.3221100440397201617e-1L},
            {-5.7106148136984437003e-1L, -8.3223791192934174716e-1L},
            {-5.7104075875983552172e-1L, -8.322648199826425601e-1L},
        }}},
    GammaSwitchReference{
        .shape = 80L,
        .tails = {{
            {-5.8152121564131806477e-1L, -8.1881763811427285809e-1L},
            {-5.8150211647588765757e-1L, -8.1884185288284952351e-1L},
            {-5.8148301779035765181e-1L, -8.1886606809181995679e-1L},
        }}},
    GammaSwitchReference{
        .shape = 128L,
        .tails = {{
            {-6.0366756329407444329e-1L, -7.9142731297742613111e-1L},
            {-6.0365201216567167542e-1L, -7.9144607641392506229e-1L},
            {-6.0363646133796423687e-1L, -7.9146484013147331352e-1L},
        }}},
}};

void gammaGrid() {
  constexpr std::array<Scalar, 5> shapes{0.25, 1.0, 2.0, 16.0, 64.0};
  constexpr std::array<Scalar, 5> points{0.125, 1.0, 8.0, 64.0, 256.0};
  for (const Scalar scale : {0.25, 1.0, 4.0}) {
    for (const Scalar a : shapes) {
      for (const Scalar b : shapes) {
        const auto left = gamma(a, scale);
        const auto right = gamma(b, scale);
        VSS_CHECK(left && right);
        const std::array<Distribution, 2> terms{left.value(), right.value()};
        const auto sum = finiteConvolution(terms, policy, limits);
        VSS_CHECK(sum);
        const long double shape = static_cast<long double>(a) + b;
        const auto* const reference =
            std::ranges::find(gammaReferences, shape, &GammaReference::shape);
        VSS_CHECK(reference != gammaReferences.end());
        long double atZero = minusInfinity;
        if (shape < 1.0L) {
          atZero = std::numeric_limits<long double>::infinity();
        } else if (shape == 1.0L) {
          atZero = -std::log(static_cast<long double>(scale));
        }
        checkLogs(sum.value(), 0.0, atZero, minusInfinity, 0.0L);
        checkLogs(sum.value(), -scale, minusInfinity, minusInfinity, 0.0L);
        const auto* const switchReference = std::ranges::find(
            gammaSwitchReferences, shape, &GammaSwitchReference::shape);
        VSS_CHECK(switchReference != gammaSwitchReferences.end());
        constexpr std::array<long double, 3> offsets{-0x1p-12L, 0.0L, 0x1p-12L};
        for (std::size_t i = 0U; i < offsets.size(); ++i) {
          const long double x = shape + 1.0L + offsets.at(i);
          const long double logDensity =
              ((shape - 1.0L) * std::log(x)) - x - std::lgamma(shape) -
              std::log(static_cast<long double>(scale));
          const auto& tails = switchReference->tails.at(i);
          checkLogs(sum.value(), static_cast<Scalar>(x) * scale, logDensity,
                    tails.at(0), tails.at(1));
        }
        for (std::size_t i = 0U; i < points.size(); ++i) {
          const long double x = points.at(i);
          const long double logDensity =
              ((shape - 1.0L) * std::log(x)) - x - std::lgamma(shape) -
              std::log(static_cast<long double>(scale));
          const auto& tails = reference->tails.at(i);
          checkLogs(sum.value(), points.at(i) * scale, logDensity, tails.at(0),
                    tails.at(1));
        }
      }
    }
  }
}

} // namespace

int main() try {
  normalGrids();
  binomialGrid();
  uniformGrid();
  normalUniformGrid();
  countClosureGrids();
  gammaGrid();
} catch (...) {
  return 1;
}
