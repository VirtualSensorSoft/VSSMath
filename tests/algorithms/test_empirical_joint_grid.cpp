#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <vss/math/Core.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/Matrix.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/SampleView.hpp>
#include <vss/math/Vector.hpp>
#include <vss/math/covariance/PropagationResult.hpp>
#include <vss/math/probability/Distribution.hpp>
#include <vss/math/probability/DistributionMoments.hpp>
#include <vss/math/probability/Gaussian.hpp>
#include <vss/math/probability/Likelihood.hpp>
#include <vss/math/statistics/Weighted.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;

struct EmpiricalStream {
  std::uint64_t seed;
  std::uint64_t first_word;
  std::uint64_t after_draws;
};

// Independently generated xoshiro continuation words, before and after
// 4096 draws. A single distinct atom consumes no words.
constexpr std::array<EmpiricalStream, 4> streams{{
    {.seed = 123ULL,
     .first_word = 3628370374969813497ULL,
     .after_draws = 11711754082603309541ULL},
    {.seed = 456ULL,
     .first_word = 10683566989966844401ULL,
     .after_draws = 5182545515405024783ULL},
    {.seed = 789ULL,
     .first_word = 6601175727002653040ULL,
     .after_draws = 3066876274055885138ULL},
    {.seed = 305419896ULL,
     .first_word = 10071458145178912551ULL,
     .after_draws = 4036580238971778162ULL},
}};

void checkEmpiricalStreams(const Matrix& rows, const Vector& masses,
                           const JointDistribution& law,
                           ProbabilityPolicy policy, Limits limits) {
  const Index count = rows.rows();
  const Index dimension = rows.columns();
  std::array<Index, 8> order{};
  VSS_CHECK(count > 0U && count <= order.size());
  if (count == 0U || count > order.size()) {
    return;
  }
  for (Index i = 0U; i < count; ++i) {
    order.at(i) = i;
  }
  const auto less = [&](Index a, Index b) {
    for (Index j = 0U; j < dimension; ++j) {
      if (rows.at(a, j) != rows.at(b, j)) {
        return rows.at(a, j) < rows.at(b, j);
      }
    }
    return false;
  };
  // The fixture contains at most eight rows. Insertion sort keeps the
  // bound explicit for optimized builds and preserves equal-row order.
  for (Index i = 1U; i < count; ++i) {
    const Index row = order.at(i);
    Index position = i;
    while (position > 0U && less(row, order.at(position - 1U))) {
      order.at(position) = order.at(position - 1U);
      --position;
    }
    order.at(position) = row;
  }
  const bool singleAtom = !less(order.front(), order.at(count - 1U));
  // This grid uses small integer masses, so the reference comparison is exact.
  std::uint64_t total = 0U;
  for (Index i = 0U; i < count; ++i) {
    total += static_cast<std::uint64_t>(masses.at(i));
  }
  for (const auto& reference : streams) {
    Rng first(reference.seed);
    Rng replay(reference.seed);
    Rng words(reference.seed);
    for (Index n = 0U; n < 4096U; ++n) {
      Index atom = order.front();
      if (!singleAtom) {
        // Exact midpoint-uniform comparison with integer replication masses.
        const std::uint64_t numerator = (2U * (words.next() >> 12U)) + 1U;
        std::uint64_t cumulative = 0U;
        for (Index k = 0U; k < count; ++k) {
          const Index row = order.at(k);
          cumulative += static_cast<std::uint64_t>(masses.at(row));
          atom = row;
          if (cumulative * (std::uint64_t{1} << 53U) > numerator * total) {
            break;
          }
        }
      }
      const auto a = sample(law, first, policy, limits);
      const auto b = sample(law, replay, policy, limits);
      VSS_CHECK(a && b);
      if (!a || !b || a.value().size() != dimension ||
          b.value().size() != dimension) {
        VSS_CHECK(false);
        return;
      }
      for (Index j = 0U; j < dimension; ++j) {
        VSS_CHECK(a.value().at(j) == rows.at(atom, j));
        VSS_CHECK(b.value().at(j) == rows.at(atom, j));
      }
    }
    const auto next = singleAtom ? reference.first_word : reference.after_draws;
    VSS_CHECK(first.next() == next);
    VSS_CHECK(replay.next() == next);
    VSS_CHECK(words.next() == next);
  }
}

void empiricalJointGrid() {
  const ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                               .rel = 1.0e-13,
                                               .max_iterations = 1000U,
                                               .max_evaluations = 10000U,
                                               .bracket = std::nullopt},
                                 .max_draws = 10000U,
                                 .abs_log_error = 2.0e-9};
  constexpr Limits limits{
      .elements = 256U, .bytes = 16384U, .evaluations = 1000U};
  for (const Index dimension : {1U, 2U, 4U}) {
    for (const bool deficient : {false, true}) {
      for (const bool rotated : {false, true}) {
        if (rotated && dimension == 1U) {
          continue;
        }
        const Index count = 2U * dimension;
        Matrix rows(count, dimension, 0.0);
        Vector masses(count, 0.0);
        Scalar total = 0.0;
        for (Index i = 0; i < count; ++i) {
          const Index axis = i / 2U;
          const Scalar amplitude = deficient && axis + 1U == dimension
                                       ? 0.0
                                       : static_cast<Scalar>(axis + 1U);
          rows.at(i, axis) = i % 2U == 0U ? amplitude : -amplitude;
          if (rotated) {
            const Scalar a = rows.at(i, 0U);
            const Scalar b = rows.at(i, 1U);
            rows.at(i, 0U) = (0.6 * a) - (0.8 * b);
            rows.at(i, 1U) = (0.8 * a) + (0.6 * b);
          }
          masses.at(i) = static_cast<Scalar>(i + 1U);
          total += masses.at(i);
        }
        const std::array<Index, 1> shape{dimension};
        const SampleView observations{
            .rows = rows.view(), .observation_shape = shape, .valid = {}};
        const ConstVectorView massView = masses.view();
        const statistics::WeightSpec weights{.rule = WeightRule::empirical,
                                             .rowWeights = massView,
                                             .componentWeights = std::nullopt,
                                             .frequencyCounts = {}};
        const auto law = empiricalJoint(observations, weights, limits);
        VSS_CHECK(law.hasValue());
        if (!law) {
          continue;
        }
        checkEmpiricalStreams(rows, masses, law.value(), policy, limits);
        Vector referenceMean(dimension, 0.0);
        for (Index i = 0; i < count; ++i) {
          for (Index j = 0; j < dimension; ++j) {
            referenceMean.at(j) += masses.at(i) * rows.at(i, j) / total;
          }
        }
        const auto actualMean = mean(law.value(), policy, limits);
        const auto actualCovariance =
            probability::covariance(law.value(), policy, limits);
        VSS_CHECK(actualMean.hasValue() && actualCovariance.hasValue());
        if (actualMean && actualCovariance) {
          for (Index j = 0; j < dimension; ++j) {
            VSS_CHECK(std::abs(actualMean.value().at(j) - referenceMean.at(j)) <
                      1.0e-12);
            for (Index k = 0; k < dimension; ++k) {
              Scalar reference = 0.0;
              for (Index i = 0; i < count; ++i) {
                reference += masses.at(i) *
                             (rows.at(i, j) - referenceMean.at(j)) *
                             (rows.at(i, k) - referenceMean.at(k)) / total;
              }
              VSS_CHECK(std::abs(actualCovariance.value().at(j, k) -
                                 reference) < 1.0e-12);
            }
          }
        }
        for (Index i = 0; i < count; ++i) {
          Vector atom(dimension, 0.0);
          Scalar atomMass = 0.0;
          for (Index j = 0; j < dimension; ++j) {
            atom.at(j) = rows.at(i, j);
          }
          for (Index k = 0; k < count; ++k) {
            bool equal = true;
            for (Index j = 0; j < dimension; ++j) {
              equal = equal && rows.at(k, j) == atom.at(j);
            }
            if (equal) {
              atomMass += masses.at(k) / total;
            }
          }
          const auto logMass = logLikelihood(law.value(), atom.view(), policy);
          VSS_CHECK(logMass.hasValue());
          if (logMass) {
            VSS_CHECK(std::abs(logMass.value() - std::log(atomMass)) < 1.0e-12);
          }
        }
        Vector absent(dimension, 100.0);
        const auto offSupport =
            logLikelihood(law.value(), absent.view(), policy);
        VSS_CHECK(offSupport.hasValue());
        if (offSupport) {
          VSS_CHECK(offSupport.value() ==
                    -std::numeric_limits<Scalar>::infinity());
        }
      }
    }
  }
}
} // namespace

int main() {
  try {
    empiricalJointGrid();
  } catch (...) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
