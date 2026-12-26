#include "SamplingQualification.hpp"
#include "Test.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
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

enum class Kind : std::uint8_t {
  normalWeight,
  separated,
  coins,
  uniforms,
  normalCoin
};
struct StreamReference {
  Kind kind;
  Scalar a;
  Scalar b;
  std::uint64_t seed;
  std::array<Scalar, 4> prefix;
  std::uint64_t next;
};
#include "CompositeSupplementStreams.inc"

Scalar gaussianCdf(Scalar x) {
  return 0.5 * std::erfc(-x / std::numbers::sqrt2);
}

Scalar referenceCdf(const StreamReference& cell, Scalar x) {
  const Scalar a = cell.a;
  const Scalar b = cell.b;
  switch (cell.kind) {
  case Kind::normalWeight:
    return gaussianCdf((x - (a - 3.0 * b)) / b);
  case Kind::separated:
    return b * gaussianCdf(x / a + 40.0) +
           (1.0 - b) * gaussianCdf(x / a - 40.0);
  case Kind::coins:
    if (x < 0.0) {
      return 0.0;
    }
    if (x < 1.0) {
      return (1.0 - a) * (1.0 - b);
    }
    if (x < 2.0) {
      return 1.0 - a * b;
    }
    return 1.0;
  case Kind::uniforms: {
    if (x <= -a) {
      return 0.0;
    }
    if (x >= b) {
      return 1.0;
    }
    const auto squarePositive = [](Scalar v) {
      const Scalar positive = std::max(0.0, v);
      return positive * positive;
    };
    const Scalar t = x + a;
    return (squarePositive(t) - squarePositive(t - a) - squarePositive(t - b) +
            squarePositive(t - a - b)) /
           (2.0 * a * b);
  }
  case Kind::normalCoin:
    return (1.0 - a) * gaussianCdf(x) + a * gaussianCdf(x - 1.0);
  }
  return 0.0;
}

void qualify(const StreamReference& cell, Index selected) {
  const Scalar a = cell.a;
  const Scalar b = cell.b;
  const auto left = [&]() {
    switch (cell.kind) {
    case Kind::normalWeight:
      return normal(a - 3.0 * b, b);
    case Kind::separated:
      return normal(-40.0 * a, a);
    case Kind::coins:
      return bernoulli(a);
    case Kind::uniforms:
      return uniform(-a, 0.0);
    case Kind::normalCoin:
      return normal(0.0, 1.0);
    }
    return normal(0.0, 1.0);
  }();
  const auto right = [&]() {
    switch (cell.kind) {
    case Kind::normalWeight:
      return normal(a + 3.0 * b, b);
    case Kind::separated:
      return normal(40.0 * a, a);
    case Kind::coins:
      return bernoulli(b);
    case Kind::uniforms:
      return uniform(0.0, b);
    case Kind::normalCoin:
      return bernoulli(a);
    }
    return normal(0.0, 1.0);
  }();
  VSS_CHECK(left && right);
  if (!left || !right) {
    return;
  }
  const Scalar weight = cell.kind == Kind::normalWeight ? 1.0 : b;
  const std::array<WeightedLaw, 2> weights{
      {{.law = left.value(), .weight = weight},
       {.law = right.value(), .weight = 1.0 - weight}}};
  const std::array<Distribution, 2> terms{left.value(), right.value()};
  const bool isMixture =
      cell.kind == Kind::normalWeight || cell.kind == Kind::separated;
  const auto law =
      isMixture ? mixture(weights, policy) : finiteConvolution(terms, policy);
  VSS_CHECK(law);
  if (!law) {
    return;
  }

  constexpr Index bins = 16U;
  std::array<Scalar, bins - 1U> boundaries{};
  if (cell.kind != Kind::coins) {
    for (Index i = 0U; i < boundaries.size(); ++i) {
      const Scalar p = static_cast<Scalar>(i + 1U) / static_cast<Scalar>(bins);
      Scalar low = -60.0 * (cell.kind == Kind::separated ? a : 1.0);
      Scalar high = -low;
      if (cell.kind == Kind::normalWeight) {
        low = a - 16.0 * b;
        high = a + 16.0 * b;
      } else if (cell.kind == Kind::uniforms) {
        low = -a;
        high = b;
      }
      for (Index iteration = 0U; iteration < 100U; ++iteration) {
        const Scalar mid = (low + high) / 2.0;
        if (referenceCdf(cell, mid) < p) {
          low = mid;
        } else {
          high = mid;
        }
      }
      boundaries.at(i) = (low + high) / 2.0;
      VSS_CHECK(std::abs(referenceCdf(cell, boundaries.at(i)) - p) < 1e-14);
    }
  }

  const auto screen = [&](std::uint64_t seed, Index draws, bool canonical) {
    Rng rng(seed);
    Rng replay(seed);
    std::array<Index, bins> counts{};
    for (Index i = 0U; i < draws; ++i) {
      const auto value = sample(law.value(), rng, policy);
      const auto repeated = sample(law.value(), replay, policy);
      VSS_CHECK(value && repeated);
      if (!value || !repeated) {
        return;
      }
      const Scalar x = value.value();
      VSS_CHECK(std::isfinite(x) &&
                std::bit_cast<std::uint64_t>(x) ==
                    std::bit_cast<std::uint64_t>(repeated.value()));
      if (!std::isfinite(x)) {
        return;
      }
      if (canonical && i < cell.prefix.size()) {
        VSS_CHECK(std::abs(x - cell.prefix.at(i)) <=
                  2e-9 * (1.0 + std::abs(cell.prefix.at(i))));
      }
      if (cell.kind == Kind::coins) {
        VSS_CHECK(x == 0.0 || x == 1.0 || x == 2.0);
        if (x != 0.0 && x != 1.0 && x != 2.0) {
          return;
        }
        ++counts.at(static_cast<Index>(x));
      } else {
        Index bin = 0U;
        while (bin < boundaries.size() && boundaries.at(bin) < x) {
          ++bin;
        }
        ++counts.at(bin);
      }
    }
    const auto next = rng.next();
    VSS_CHECK(replay.next() == next);
    if (canonical) {
      if (draws == 4096U) {
        VSS_CHECK(next == cell.next);
        // P07 screen with a conservative DKW bound across at most 4096 cells.
        const Scalar tolerance = std::sqrt(std::log(8192.0 / 0.001) /
                                           (2.0 * static_cast<Scalar>(draws)));
        Index cumulative = 0U;
        for (Index i = 0U; i + 1U < bins; ++i) {
          cumulative += counts.at(i);
          const Scalar expected =
              cell.kind == Kind::coins
                  ? referenceCdf(cell, static_cast<Scalar>(i))
                  : static_cast<Scalar>(i + 1U) / static_cast<Scalar>(bins);
          const Scalar observed =
              static_cast<Scalar>(cumulative) / static_cast<Scalar>(draws);
          VSS_CHECK(std::abs(observed - expected) <= tolerance + 1e-8);
        }
      }
      return;
    }
    // P08 allocates 65536 marginal bin tests with familywise alpha 0.001.
    constexpr Scalar tolerance = 0.008444020861;
    for (Index i = 0U; i < bins; ++i) {
      Scalar expected = 0.0;
      if (cell.kind == Kind::coins) {
        if (i < 3U) {
          const Scalar lo =
              i == 0U ? 0.0 : referenceCdf(cell, static_cast<Scalar>(i - 1U));
          expected = referenceCdf(cell, static_cast<Scalar>(i)) - lo;
        }
      } else {
        const Scalar lo =
            i == 0U ? 0.0 : referenceCdf(cell, boundaries.at(i - 1U));
        const Scalar hi =
            i + 1U == bins ? 1.0 : referenceCdf(cell, boundaries.at(i));
        expected = hi - lo;
      }
      const Scalar observed =
          static_cast<Scalar>(counts.at(i)) / static_cast<Scalar>(draws);
      VSS_CHECK(std::abs(observed - expected) <= tolerance + 1e-8);
    }
    VSS_CHECK(1.0 - std::exp(-2.0 * static_cast<Scalar>(draws) *
                             std::pow(0.02 - tolerance - 1e-8, 2)) >=
              0.99);
  };
  screen(cell.seed, sampling_qualification::full() ? 4096U : 64U, true);
  if (sampling_qualification::full()) {
    constexpr std::uint64_t rootSeed = 0x735B2D18C409A6EFULL;
    const auto id = static_cast<std::uint64_t>(selected);
    screen(rootSeed + id, 131072U, false);
  }
}
} // namespace

int main(int argc, char** argv) {
  if (!sampling_qualification::settings(argc, argv).valid) {
    return 1;
  }
  const auto selected = sampling_qualification::settings().selected;
  if (selected < 460U || selected > 498U) {
    return 1;
  }
  try {
    qualify(streams.at(selected - 460U), selected);
  } catch (...) {
    VSS_CHECK(false);
  }
}
