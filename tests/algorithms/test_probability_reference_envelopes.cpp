#include "Test.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
// Probabilities use units of 1/1024. Tolerances use the same units.
// Products stay below 2^22, so the endpoint comparisons are exact.
constexpr std::int64_t unit = 1024;
enum class Verdict : std::uint8_t { pass, fail, refine };

constexpr std::int64_t magnitude(std::int64_t x) { return x < 0 ? -x : x; }

std::optional<Verdict> qualify(std::int64_t y, std::int64_t lo, std::int64_t hi,
                               std::int64_t absolute, std::int64_t relative) {
  if (y < 0 || y > unit || lo < 0 || lo > hi || hi > unit || absolute < 0 ||
      absolute > unit || relative < 0 || relative > unit) {
    return std::nullopt;
  }
  const auto margin = [=](std::int64_t p) {
    return (absolute * unit) + (relative * p) - (magnitude(y - p) * unit);
  };
  if (std::min(margin(lo), margin(hi)) >= 0) {
    return Verdict::pass;
  }
  const auto peak = std::clamp(y, lo, hi);
  if (margin(peak) < 0) {
    return Verdict::fail;
  }
  return Verdict::refine;
}
} // namespace

int main() {
  try {
    using namespace vss::math::probability;
    const auto law = uniform(0.0, 1.0);
    VSS_CHECK(law);
    if (!law) {
      return 1;
    }
    const vss::math::ProbabilityPolicy policy{
        .iteration = {.abs = 1e-13,
                      .rel = 1e-13,
                      .max_iterations = 1000U,
                      .max_evaluations = 10000U,
                      .bracket = std::nullopt},
        .max_draws = 10000U,
        .abs_log_error = 2e-9};
    const auto evaluated = evaluate(law.value(), 0.5, policy);
    VSS_CHECK(evaluated);
    if (!evaluated) {
      return 1;
    }
    // The uniform midpoint is exactly representable. Convert only after
    // checking the dyadic representation so rounding cannot certify a wrong
    // result.
    const double scaled = evaluated.value().cdf * static_cast<double>(unit);
    VSS_CHECK(std::isfinite(scaled) && scaled == std::floor(scaled) &&
              scaled >= 0 && scaled <= unit);
    if (!std::isfinite(scaled) || scaled != std::floor(scaled) || scaled < 0 ||
        scaled > unit) {
      return 1;
    }
    const auto y = static_cast<std::int64_t>(scaled);
    VSS_CHECK(qualify(y, 512, 512, 0, 0) == Verdict::pass);
    VSS_CHECK(qualify(y, 480, 544, 32, 0) == Verdict::pass);
    VSS_CHECK(qualify(y, 480, 544, 0, 64) == Verdict::refine);
    VSS_CHECK(qualify(y, 480, 544, 2, 64) == Verdict::pass);
    VSS_CHECK(qualify(y, 600, 640, 32, 0) == Verdict::fail);
    VSS_CHECK(qualify(y, 480, 544, 16, 0) == Verdict::refine);
    VSS_CHECK(qualify(y, 508, 516, 16, 0) == Verdict::pass);
    VSS_CHECK(qualify(y, 560, 568, 16, 0) == Verdict::fail);
    VSS_CHECK(!qualify(-1, 0, 1, 0, 0));
    VSS_CHECK(!qualify(0, 2, 1, 0, 0));
    VSS_CHECK(!qualify(0, 0, 1025, 0, 0));
    VSS_CHECK(!qualify(0, 0, 1, -1, 0));
  } catch (...) {
    return 1;
  }
}
