#include "Test.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/SampleView.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/VectorView.hpp>
#include <vss/math/covariance/PropagationResult.hpp>
#include <vss/math/linear/SolvePolicy.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/Gaussian.hpp>
#include <vss/math/statistics/Weighted.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;
struct CanonicalStream {
  std::uint64_t seed;
  std::uint64_t next;
};
#include "JointCanonicalGrid.inc"

constexpr Limits limits{
    .elements = 128U, .bytes = 16384U, .evaluations = 10000U};
constexpr ProbabilityPolicy policy{.iteration = {.abs = 1e-13,
                                                 .rel = 1e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2e-9};
constexpr SolvePolicy solve{.iteration = {.abs = 1e-12,
                                          .rel = 1e-12,
                                          .max_iterations = 100U,
                                          .max_evaluations = 1000U,
                                          .bracket = std::nullopt},
                            .rank_abs = 1e-14,
                            .rank_rel = 1e-12,
                            .reciprocal_condition_floor = 0.0,
                            .rank = RankPolicy::supported_subspace,
                            .restart = 0U};

void checkGrid() {
  constexpr std::array<Index, 3> dimensions{1U, 2U, 4U};
  Index stream = 0U;
  for (Index family = 0U; family < 3U; ++family) {
    for (const Index d : dimensions) {
      for (Index kind = 0U; kind < 3U; ++kind) {
        const auto& reference = canonicalStreams.at(stream++);
        const std::array<Scalar, 4> zeros{};
        const auto location =
            ConstVectorView::create(std::span(zeros).first(d), d);
        VSS_CHECK(location);
        if (!location) {
          continue;
        }
        Matrix scale(d, d, 0.0);
        Matrix rows(16U, d, 0.0);
        Vector masses(16U, 1.0);
        for (Index i = 0U; i < d; ++i) {
          for (Index j = 0U; j < d; ++j) {
            Scalar entry = 1.0;
            if (kind == 0U) {
              entry = i == j ? 1.0 : 0.0;
            } else if (kind == 1U && i == j) {
              entry = 2.0;
            }
            scale.at(i, j) = entry;
          }
        }
        for (Index i = 0U; i < 16U; ++i) {
          masses.at(i) = kind == 1U ? static_cast<Scalar>(i + 1U) : 1.0;
          for (Index j = 0U; j < d; ++j) {
            rows.at(i, j) =
                static_cast<Scalar>((kind == 2U ? i / 2U : i) * (j + 1U));
          }
        }
        const std::array<Index, 1> shape{d};
        const SampleView observations{
            .rows = rows.view(), .observation_shape = shape, .valid = {}};
        const statistics::WeightSpec weights{.rule = WeightRule::empirical,
                                             .rowWeights = masses.view(),
                                             .componentWeights = std::nullopt,
                                             .frequencyCounts = {}};
        const auto makeLaw = [&]() {
          if (family == 0U) {
            return multivariateNormal(location.value(), scale.view(), solve,
                                      limits);
          }
          if (family == 1U) {
            return multivariateStudentT(location.value(), scale.view(), 3.0,
                                        solve, limits);
          }
          return empiricalJoint(observations, weights, limits);
        };
        const auto law = makeLaw();
        VSS_CHECK(law);
        if (!law) {
          continue;
        }
        if (family != 2U) {
          VSS_CHECK(law.value().supportRank() == (kind == 2U ? 1U : d));
        }
        Rng first(reference.seed);
        Rng replay(reference.seed);
        for (Index n = 0U; n < 4096U; ++n) {
          const auto a = sample(law.value(), first, policy, limits);
          const auto b = sample(law.value(), replay, policy, limits);
          VSS_CHECK(a && b);
          if (!a || !b || a.value().size() != d || b.value().size() != d) {
            VSS_CHECK(false);
            return;
          }
          for (Index j = 0U; j < d; ++j) {
            const Scalar x = a.value().at(j);
            VSS_CHECK(std::isfinite(x));
            VSS_CHECK(std::bit_cast<std::uint64_t>(x) ==
                      std::bit_cast<std::uint64_t>(b.value().at(j)));
            if (family != 2U && kind == 2U) {
              VSS_CHECK(std::abs(x - a.value().at(0U)) <
                        1e-10 * (1.0 + std::abs(x)));
            }
          }
        }
        VSS_CHECK(first.next() == reference.next);
        VSS_CHECK(replay.next() == reference.next);
      }
    }
  }
}
} // namespace

int main() { checkGrid(); }
