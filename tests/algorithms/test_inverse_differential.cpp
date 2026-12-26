#include "Test.hpp"
#include "vss/math/Core.hpp"
#include "vss/math/Error.hpp"
#include "vss/math/Limits.hpp"
#include "vss/math/Matrix.hpp"
#include "vss/math/Result.hpp"
#include "vss/math/Vector.hpp"
#include "vss/math/linear/SolvePolicy.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vss/math/linear/InverseDifferential.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::linear;

Limits limits() {
  return {.elements = 1'000'000U,
          .bytes = std::size_t{64} * 1024U * 1024U,
          .evaluations = 0U};
}
SolvePolicy policy() {
  SolvePolicy p{};
  p.iteration.max_iterations = 128U;
  return p;
}
Matrix identity(Index n) {
  Matrix a(n, n, 0);
  for (Index i = 0; i < n; ++i) {
    a.at(i, i) = 1;
  }
  return a;
}
void near(Scalar actual, Scalar expected, Scalar tolerance = 1e-11) {
  VSS_CHECK(std::abs(actual - expected) <=
            tolerance * (1 + std::abs(expected)));
}
Result<FixedRankInverseDifferential>
run(const Matrix& a, const Vector& b, const Matrix& covariance, Scalar cutoff,
    Scalar radius = 0, SolvePolicy p = policy(), Limits l = limits()) {
  return fixedRankInverseDifferential({.response = a.view(),
                                       .observed = b.view(),
                                       .joint_covariance = covariance.view(),
                                       .absolute_cutoff = cutoff,
                                       .response_perturbation_radius = radius,
                                       .solve = p},
                                      l);
}
template <class T> void failure(const T& r, ErrorCode code) {
  VSS_CHECK(!r.hasValue());
  if (!r) {
    VSS_CHECK(r.status().code() == code);
  }
}

void separatedSpectrumAndCrossCovariance() {
  Matrix a(2, 2, 0);
  a.at(0, 0) = 2;
  a.at(1, 1) = 0.25;
  Vector b(2, 0);
  b.at(0) = 4;
  b.at(1) = 1;
  Matrix c = identity(6);
  auto r = run(a, b, c, 0.5);
  VSS_CHECK(r.hasValue());
  if (!r) {
    return;
  }
  const auto& d = r.value();
  VSS_CHECK(d.retained_rank == 1 && d.certified_cutoff_gap > 0);
  near(d.value.at(0), 2);
  near(d.value.at(1), 0);
  const std::array<std::array<Scalar, 6>, 2> expected{
      {{{-1, 2.0 / 63, 16.0 / 63, 0, 0.5, 0}},
       {{0, 64.0 / 63, 8.0 / 63, 0, 0, 0}}}};
  for (Index i = 0; i < 2; ++i) {
    for (Index j = 0; j < 6; ++j) {
      near(d.jacobian.at(i, j), expected.at(i).at(j));
    }
  }
  near(d.covariance.at(0, 1), 256.0 / 3969);
  near(d.covariance.at(1, 1), 4160.0 / 3969);

  c.at(0, 4) = c.at(4, 0) = 0.25;
  r = run(a, b, c, 0.5);
  VSS_CHECK(r.hasValue());
  if (!r) {
    return;
  }
  for (Index i = 0; i < 2; ++i) {
    for (Index j = 0; j < 2; ++j) {
      Scalar v = 0;
      for (Index s = 0; s < 6; ++s) {
        for (Index t = 0; t < 6; ++t) {
          v += expected.at(i).at(s) * c.at(s, t) * expected.at(j).at(t);
        }
      }
      near(r.value().covariance.at(i, j), v);
    }
  }
  for (Index const coordinate : {Index{1}, Index{2}}) {
    Scalar previous = 1;
    for (Scalar const h : {1e-3, 5e-4, 2.5e-4}) {
      Matrix plus = a;
      Matrix minus = a;
      plus.at(coordinate / 2, coordinate % 2) += h;
      minus.at(coordinate / 2, coordinate % 2) -= h;
      auto p = run(plus, b, c, 0.5);
      auto m = run(minus, b, c, 0.5);
      VSS_CHECK(p && m);
      if (!p || !m) {
        return;
      }
      Scalar error = 0;
      for (Index i = 0; i < 2; ++i) {
        error += std::abs(
            ((p.value().value.at(i) - m.value().value.at(i)) / (2 * h)) -
            expected.at(i).at(coordinate));
      }
      VSS_CHECK(error < previous);
      previous = error;
    }
  }
}

void wideAndTiedSubspaces() {
  Matrix a(1, 2, 0);
  a.at(0, 0) = 1;
  a.at(0, 1) = 2;
  Vector const b(1, 6);
  auto r = run(a, b, identity(3), 0.5);
  VSS_CHECK(r.hasValue());
  if (!r) {
    return;
  }
  near(r.value().value.at(0), 1.2);
  near(r.value().value.at(1), 2.4);
  const std::array<std::array<Scalar, 3>, 2> j{
      {{{18.0 / 25, -24.0 / 25, 1.0 / 5}},
       {{-24.0 / 25, -18.0 / 25, 2.0 / 5}}}};
  for (Index i = 0; i < 2; ++i) {
    for (Index k = 0; k < 3; ++k) {
      near(r.value().jacobian.at(i, k), j.at(i).at(k));
    }
  }

  Matrix tied(3, 3, 0);
  tied.at(0, 0) = 2;
  tied.at(1, 1) = 2;
  tied.at(2, 2) = 0.25;
  Vector obs(3, 0);
  obs.at(0) = 4;
  obs.at(1) = 6;
  obs.at(2) = 1;
  auto t = run(tied, obs, identity(12), 0.5);
  VSS_CHECK(t.hasValue());
  if (!t) {
    return;
  }
  VSS_CHECK(t.value().retained_rank == 2);
  near(t.value().value.at(0), 2);
  near(t.value().value.at(1), 3);
  near(t.value().value.at(2), 0);
  near(t.value().jacobian.at(0, 1), -1.5);
  near(t.value().jacobian.at(1, 3), -1);
  Matrix permuted(3, 3, 0);
  permuted.at(0, 0) = 0.25;
  permuted.at(1, 1) = 2;
  permuted.at(2, 2) = 2;
  Vector bp(3, 0);
  bp.at(0) = 1;
  bp.at(1) = 6;
  bp.at(2) = 4;
  auto s = run(permuted, bp, identity(12), 0.5);
  VSS_CHECK(s.hasValue());
  if (s) {
    for (Index i = 0; i < 3; ++i) {
      near(s.value().value.at(i), t.value().value.at(2 - i));
      for (Index row = 0; row < 3; ++row) {
        for (Index column = 0; column < 3; ++column) {
          near(s.value().jacobian.at(i, (row * 3) + column),
               t.value().jacobian.at(2 - i, ((2 - row) * 3) + (2 - column)));
        }
        near(s.value().jacobian.at(i, 9 + row),
             t.value().jacobian.at(2 - i, 9 + (2 - row)));
        near(s.value().covariance.at(i, row),
             t.value().covariance.at(2 - i, 2 - row));
      }
    }
  }
}

void generalRectangularDerivativesAndScaling() {
  Matrix a(3, 2, 0);
  a.at(0, 0) = 1.2;
  a.at(0, 1) = 0.3;
  a.at(1, 0) = -0.2;
  a.at(1, 1) = 0.2;
  a.at(2, 0) = 0.4;
  a.at(2, 1) = -0.1;
  Vector b(3, 0);
  b.at(0) = 2;
  b.at(1) = -1;
  b.at(2) = 0.5;
  Matrix const c = identity(9);
  auto r = run(a, b, c, 0.5);
  VSS_CHECK(r.hasValue());
  if (!r) {
    return;
  }
  VSS_CHECK(r.value().retained_rank == 1);
  for (Index coordinate = 0; coordinate < 9; ++coordinate) {
    Matrix plus = a;
    Matrix minus = a;
    Vector bp = b;
    Vector bm = b;
    constexpr Scalar h = 1e-5;
    if (coordinate < 6) {
      plus.at(coordinate / 2, coordinate % 2) += h;
      minus.at(coordinate / 2, coordinate % 2) -= h;
    } else {
      bp.at(coordinate - 6) += h;
      bm.at(coordinate - 6) -= h;
    }
    auto p = run(plus, bp, c, 0.5);
    auto m = run(minus, bm, c, 0.5);
    VSS_CHECK(p && m);
    if (!p || !m) {
      return;
    }
    for (Index row = 0; row < 2; ++row) {
      near((p.value().value.at(row) - m.value().value.at(row)) / (2 * h),
           r.value().jacobian.at(row, coordinate), 1e-8);
    }
  }
  for (int const exponent : {-100, 100}) {
    Matrix scaled = a;
    for (Index i = 0; i < 3; ++i) {
      for (Index j = 0; j < 2; ++j) {
        scaled.at(i, j) = std::scalbn(a.at(i, j), exponent);
      }
    }
    auto t = run(scaled, b, c, std::scalbn(0.5, exponent));
    VSS_CHECK(t.hasValue());
    if (!t) {
      continue;
    }
    for (Index i = 0; i < 2; ++i) {
      near(std::scalbn(t.value().value.at(i), exponent), r.value().value.at(i));
      for (Index j = 0; j < 9; ++j) {
        near(std::scalbn(t.value().jacobian.at(i, j),
                         j < 6 ? 2 * exponent : exponent),
             r.value().jacobian.at(i, j));
      }
    }
  }
}

void cutoffAndFailures() {
  Matrix a(2, 2, 0);
  a.at(0, 0) = 2;
  a.at(1, 1) = 0.5;
  Vector const b(2, 1);
  Matrix c = identity(6);
  failure(run(a, b, c, 0.5), ErrorCode::InvalidDomain);
  a.at(1, 1) = 0.49;
  VSS_CHECK(run(a, b, c, 0.5).hasValue());
  failure(run(a, b, c, 0.5, 0.02), ErrorCode::InvalidDomain);
  a.at(1, 1) = 0.51;
  VSS_CHECK(run(a, b, c, 0.5).hasValue());
  failure(run(a, b, c, 0.5, 0.02), ErrorCode::InvalidDomain);
  auto zero = run(a, b, c, 3);
  VSS_CHECK(zero.hasValue());
  if (zero) {
    VSS_CHECK(zero.value().retained_rank == 0);
    for (Index i = 0; i < 2; ++i) {
      near(zero.value().value.at(i), 0);
      for (Index j = 0; j < 6; ++j) {
        near(zero.value().jacobian.at(i, j), 0);
      }
      for (Index j = 0; j < 2; ++j) {
        near(zero.value().covariance.at(i, j), 0);
      }
    }
  }
  // The output contains two values, a 2x6 Jacobian and a 2x2 covariance.
  VSS_CHECK(
      run(a, b, c, 0.5, 0, policy(),
          Limits{.elements = 18U, .bytes = limits().bytes, .evaluations = 0U})
          .hasValue());
  failure(
      run(a, b, c, 0.5, 0, policy(),
          Limits{.elements = 17U, .bytes = limits().bytes, .evaluations = 0U}),
      ErrorCode::ResourceLimit);
  failure(run(a, b, identity(5), 0.5), ErrorCode::DimensionMismatch);
  c.at(0, 0) = -1;
  failure(run(a, b, c, 0.5), ErrorCode::NotPositiveSemidefinite);
  c = identity(6);
  a.at(0, 0) = std::numeric_limits<Scalar>::infinity();
  failure(run(a, b, c, 0.5), ErrorCode::NonFiniteInput);
  a.at(0, 0) = 2;
  failure(run(a, b, c, -1), ErrorCode::InvalidTolerance);
  for (Limits const l :
       {Limits{.elements = 0, .bytes = limits().bytes, .evaluations = 0},
        Limits{.elements = limits().elements, .bytes = 0, .evaluations = 0}}) {
    failure(run(a, b, c, 0.5, 0, policy(), l), ErrorCode::ResourceLimit);
  }
  auto p = policy();
  p.iteration.max_iterations = 0;
  a.at(0, 1) = 1;
  auto exhausted = run(a, b, c, 0.5, 0, p);
  VSS_CHECK(!exhausted);
  if (!exhausted) {
    VSS_CHECK(exhausted.status().code() == ErrorCode::NoConvergence);
  }
  a = Matrix(2, 2, 0);
  a.at(0, 0) = std::numeric_limits<Scalar>::max();
  a.at(1, 1) = std::numeric_limits<Scalar>::denorm_min();
  failure(run(a, b, c, 0.5), ErrorCode::IllConditioned);
}
} // namespace

int main() { // NOLINT(bugprone-exception-escape)
  separatedSpectrumAndCrossCovariance();
  wideAndTiedSubspaces();
  generalRectangularDerivativesAndScaling();
  cutoffAndFailures();
  return 0;
}
