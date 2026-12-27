#include "Test.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>
#include <vss/math/Core.hpp>
#include <vss/math/Error.hpp>
#include <vss/math/Limits.hpp>
#include <vss/math/ProbabilityPolicy.hpp>
#include <vss/math/probability/Composite.hpp>
#include <vss/math/probability/Distribution.hpp>

namespace {
using namespace vss::math;
using namespace vss::math::probability;
constexpr Limits limits{.elements = 4096U,
                        .bytes = std::size_t{1024U} * 1024U,
                        .evaluations = 100000U};
constexpr ProbabilityPolicy policy{.iteration = {.abs = 1.0e-13,
                                                 .rel = 1.0e-13,
                                                 .max_iterations = 1000U,
                                                 .max_evaluations = 10000U,
                                                 .bracket = std::nullopt},
                                   .max_draws = 10000U,
                                   .abs_log_error = 2.0e-9};

Scalar cdf(Scalar x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }
Scalar survival(Scalar x) { return 0.5 * std::erfc(x / std::numbers::sqrt2); }

void checkLogReference(Scalar actual, Scalar expected) {
  if (std::isinf(expected)) {
    VSS_CHECK(actual == expected);
  } else {
    VSS_CHECK(std::abs(actual - expected) < 2e-9);
  }
}

void checkProbabilityReference(Scalar actual, Scalar expected) {
  if (expected == 0.0) {
    VSS_CHECK(actual == expected);
    return;
  }
  const Scalar relative = 2e-11 * expected;
  const Scalar tolerance =
      expected >= 1e-280 && expected <= 1e-8 ? relative : 2e-13 + relative;
  VSS_CHECK(std::abs(actual - expected) <= tolerance);
}

void smoothConvolutionProfiles() {
  const auto left = normal(0.0, 1.0);
  const auto right = normal(1.0, 2.0);
  const auto otherLeft = normal(-1.0, 1.0);
  const auto otherRight = normal(2.0, 1.0);
  VSS_CHECK(left && right && otherLeft && otherRight);
  if (!left || !right || !otherLeft || !otherRight) {
    return;
  }
  const std::array<Distribution, 2> terms{left.value(), right.value()};
  const std::array<Distribution, 2> otherTerms{otherLeft.value(),
                                               otherRight.value()};
  const auto sum = finiteConvolution(terms, policy, limits);
  const auto other = finiteConvolution(otherTerms, policy, limits);
  VSS_CHECK(sum && other);
  if (!sum || !other) {
    return;
  }
  const std::array<WeightedLaw, 2> components{{
      {.law = sum.value(), .weight = 1.0},
      {.law = other.value(), .weight = 3.0},
  }};
  const auto mixtureLaw = mixture(components, policy, limits);
  VSS_CHECK(mixtureLaw);
  if (!mixtureLaw) {
    return;
  }
  for (const Scalar x : {-12.0, 0.0, 1.0, 12.0}) {
    const auto normalAt = [](Scalar coordinate, Scalar scale) {
      return std::array<Scalar, 3>{
          std::exp(-0.5 * (coordinate / scale) * (coordinate / scale)) /
              (scale * std::sqrt(2.0 * std::numbers::pi)),
          0.5 * std::erfc(-coordinate / (scale * std::numbers::sqrt2)),
          0.5 * std::erfc(coordinate / (scale * std::numbers::sqrt2))};
    };
    const auto first = normalAt(x - 1.0, std::sqrt(5.0));
    const auto second = normalAt(x - 1.0, std::numbers::sqrt2);
    const auto actual = evaluate(sum.value(), x, policy);
    const auto mixed = evaluate(mixtureLaw.value(), x, policy);
    VSS_CHECK(actual && mixed);
    if (!actual || !mixed) {
      continue;
    }
    const std::array<Scalar, 3> observed{actual.value().density_or_mass,
                                         actual.value().cdf,
                                         actual.value().survival};
    const std::array<Scalar, 3> mixedObserved{mixed.value().density_or_mass,
                                              mixed.value().cdf,
                                              mixed.value().survival};
    for (Index i = 0U; i < first.size(); ++i) {
      const Scalar expected = (0.25 * first.at(i)) + (0.75 * second.at(i));
      VSS_CHECK(std::abs(observed.at(i) - first.at(i)) < 2e-11 * first.at(i));
      VSS_CHECK(std::abs(mixedObserved.at(i) - expected) < 2e-11 * expected);
    }
    checkLogReference(actual.value().log_density_or_mass, std::log(first[0]));
    checkLogReference(actual.value().log_tails.log_cdf, std::log(first[1]));
    checkLogReference(actual.value().log_tails.log_survival,
                      std::log(first[2]));
    checkLogReference(mixed.value().log_density_or_mass,
                      std::log((0.25 * first[0]) + (0.75 * second[0])));
    checkLogReference(mixed.value().log_tails.log_cdf,
                      std::log((0.25 * first[1]) + (0.75 * second[1])));
    checkLogReference(mixed.value().log_tails.log_survival,
                      std::log((0.25 * first[2]) + (0.75 * second[2])));
  }
}

void singularGammaSums() {
  // Independent 60-digit regularized incomplete-gamma tail references.
  constexpr std::array<std::array<std::array<Scalar, 2>, 4>, 4> tails{{

      {{
          {{-6.810689885855606252, -0.001102540003989982955}},
          {{-1.063402047154528662, -0.4235463234759657247}},
          {{-0.1711433152410409567, -1.849605509933248249}},
          {{-0.00006334448988607809187, -9.666954305967345518}},
      }},
      {{
          {{-13.8629440880360265, -9.5367431640625e-7}},
          {{-2.352168461044090809, -0.1}},
          {{-0.458675145387081891, -1.0}},
          {{-0.0003355189080768201739, -8.0}},
      }},
      {{
          {{-21.0790988594758371, -7.005895933926472529e-10}},
          {{-3.798216655723153187, -0.02266563808621799952}},
          {{-0.8495827792593130887, -0.5579055184563476701}},
          {{-0.001134627736455001436, -6.782017927577371673}},
      }},
      {{
          {{-32.12742571654230669, -1.114900970613353135e-14}},
          {{-6.185597331000801763, -0.00206099374685128234}},
          {{-1.601881026506873368, -0.2250417295277228784}},
          {{-0.004634689893681471953, -5.376502437489572885}},
      }},
  }};
  constexpr std::array<std::array<Scalar, 2>, 4> shapes{{
      {{0.25, 0.25}},
      {{0.5, 0.5}},
      {{0.75, 0.75}},
      {{0.25, 2.0}},
  }};
  constexpr std::array<Scalar, 4> points{0x1p-20, 0.1, 1.0, 8.0};
  for (Index i = 0U; i < shapes.size(); ++i) {
    const auto a = gamma(shapes.at(i)[0], 1.0);
    const auto b = gamma(shapes.at(i)[1], 1.0);
    VSS_CHECK(a && b);
    if (!a || !b) {
      continue;
    }
    const std::array<Distribution, 2> terms{a.value(), b.value()};
    const auto sum = finiteConvolution(terms, policy, limits);
    VSS_CHECK(sum);
    if (!sum) {
      continue;
    }
    const Scalar shape = shapes.at(i)[0] + shapes.at(i)[1];
    const auto atZero = evaluate(sum.value(), 0.0, policy);
    VSS_CHECK(atZero);
    if (atZero) {
      Scalar expected = 0.0;
      if (shape < 1.0) {
        expected = std::numeric_limits<Scalar>::infinity();
      } else if (shape == 1.0) {
        expected = 1.0;
      }
      VSS_CHECK(atZero.value().density_or_mass == expected);
      VSS_CHECK(atZero.value().cdf == 0.0 && atZero.value().survival == 1.0);
    }
    for (Index j = 0U; j < points.size(); ++j) {
      const Scalar x = points.at(j);
      const auto actual = evaluate(sum.value(), x, policy);
      VSS_CHECK(actual);
      if (!actual) {
        continue;
      }
      const Scalar logDensity =
          ((shape - 1.0) * std::log(x)) - x - std::lgamma(shape);
      checkLogReference(actual.value().log_density_or_mass, logDensity);
      checkLogReference(actual.value().log_tails.log_cdf, tails.at(i).at(j)[0]);
      checkLogReference(actual.value().log_tails.log_survival,
                        tails.at(i).at(j)[1]);
      VSS_CHECK(std::abs(actual.value().density_or_mass -
                         std::exp(logDensity)) < 2e-11 * std::exp(logDensity));
      checkProbabilityReference(actual.value().cdf,
                                std::exp(tails.at(i).at(j)[0]));
      checkProbabilityReference(actual.value().survival,
                                std::exp(tails.at(i).at(j)[1]));
    }
  }
}

void infiniteMixedConvolutions() {
  auto tailPolicy = policy;
  // The ordinary smaller-tail tolerance is stricter than the default
  // log-error allowance, so request a correspondingly smaller remainder.
  tailPolicy.abs_log_error = 1e-12;
  struct Reference {
    Scalar rate;
    Scalar x;
    Scalar logDensity;
    Scalar logCdf;
    Scalar logSurvival;
  };
  // Independent 60-digit Poisson sums, truncated at k=219. At rates 1 and
  // 8 the omitted Poisson mass is below 1e-220, and the normal density
  // is bounded by 1/sqrt(2*pi).
  constexpr std::array<Reference, 8> normalReferences{{

      {.rate = 1.0,
       .x = -12.0,
       .logDensity = -73.91893480655589008,
       .logCdf = -76.41066955815795449,
       .logSurvival = -6.535334970226545173e-34},
      {.rate = 1.0,
       .x = 0.0,
       .logDensity = -1.402490459411239563,
       .logCdf = -1.400094617638858829,
       .logSurvival = -0.2831239864907387649},
      {.rate = 1.0,
       .x = 1.0,
       .logDensity = -1.259959726639331118,
       .logCdf = -0.6461646837522004619,
       .logSurvival = -0.7424463211830535746},
      {.rate = 1.0,
       .x = 12.0,
       .logDensity = -18.09497617516646338,
       .logCdf = -5.885577949145471873e-9,
       .logSurvival = -18.95076089683746013},
      {.rate = 8.0,
       .x = -12.0,
       .logDensity = -80.91890872026021529,
       .logCdf = -83.41064545449122233,
       .logSurvival = -5.959597744634032358e-37},
      {.rate = 8.0,
       .x = 0.0,
       .logDensity = -6.503987940607050954,
       .logCdf = -7.037619351109154352,
       .logSurvival = -0.0008786006532181864631},
      {.rate = 8.0,
       .x = 1.0,
       .logDensity = -5.191968214137693346,
       .logCdf = -5.506894287881388359,
       .logSurvival = -0.004066951810036739297},
      {.rate = 8.0,
       .x = 12.0,
       .logDensity = -2.981505945574543433,
       .logCdf = -0.1016429485070679154,
       .logSurvival = -2.336680152567258762},
  }};
  const auto gaussian = normal(0.0, 1.0);
  VSS_CHECK(gaussian);
  if (!gaussian) {
    return;
  }
  for (const auto& reference : normalReferences) {
    const auto count = poisson(reference.rate);
    VSS_CHECK(count);
    if (!count) {
      continue;
    }
    const std::array<Distribution, 2> terms{count.value(), gaussian.value()};
    const auto sum = finiteConvolution(terms, policy, limits);
    VSS_CHECK(sum);
    if (!sum) {
      continue;
    }
    const auto actual = evaluate(sum.value(), reference.x, tailPolicy);
    VSS_CHECK(actual);
    if (!actual) {
      continue;
    }
    checkLogReference(actual.value().log_density_or_mass, reference.logDensity);
    checkLogReference(actual.value().log_tails.log_cdf, reference.logCdf);
    checkLogReference(actual.value().log_tails.log_survival,
                      reference.logSurvival);
    checkProbabilityReference(actual.value().density_or_mass,
                              std::exp(reference.logDensity));
    checkProbabilityReference(actual.value().cdf, std::exp(reference.logCdf));
    checkProbabilityReference(actual.value().survival,
                              std::exp(reference.logSurvival));
  }
  const auto count = poisson(1.0);
  const auto pole = gamma(0.5, 1.0);
  VSS_CHECK(count && pole);
  if (!count || !pole) {
    return;
  }
  const std::array<Distribution, 2> terms{count.value(), pole.value()};
  const auto sum = finiteConvolution(terms, policy, limits);
  VSS_CHECK(sum);
  if (!sum) {
    return;
  }
  // Independent finite sums of Poisson masses times Gamma(1/2,1)
  // densities and erf/erfc tails. The density poles occur at integers.
  constexpr std::array<std::array<Scalar, 4>, 7> poleReferences{{

      {{0.0, std::numeric_limits<Scalar>::infinity(),
        -std::numeric_limits<Scalar>::infinity(), 0.0}},
      {{0.9999847412109375, -2.572342054682898084, -1.171147073468269946,
        -0.3710798144059055834}},
      {{1.0, std::numeric_limits<Scalar>::infinity(), -1.171143315241040957,
        -0.3710815029772767136}},
      {{1.0000152587890625, 3.974233229346917327, -1.16592275283719929,
        -0.3734360109192653915}},
      {{1.9999847412109375, -2.341127914214885499, -0.4137720280323588003,
        -1.082202640819698796}},
      {{2.0, std::numeric_limits<Scalar>::infinity(), -0.4137698074097252102,
        -1.082206973652313467}},
      {{2.0000152587890625, 3.283265182012840346, -0.4125420701162938082,
        -1.084606865517237799}},
  }};
  for (const auto& ref : poleReferences) {
    const auto actual = evaluate(sum.value(), ref[0], policy);
    VSS_CHECK(actual);
    if (!actual) {
      continue;
    }
    checkLogReference(actual.value().log_density_or_mass, ref[1]);
    checkLogReference(actual.value().log_tails.log_cdf, ref[2]);
    checkLogReference(actual.value().log_tails.log_survival, ref[3]);
    if (ref[0] == 0.0) {
      VSS_CHECK(actual.value().cdf == 0.0);
      VSS_CHECK(actual.value().survival == 1.0);
      VSS_CHECK(actual.value().log_tails.log_cdf ==
                -std::numeric_limits<Scalar>::infinity());
      VSS_CHECK(actual.value().log_tails.log_survival == 0.0);
    }
  }
}

void interiorBetaGammaCollisions() {
  // Independent 75-digit conditional integrals. The substitution
  // y=L*u^8/(u^8+(1-u)^8), L=min(1,x), regularizes both endpoints.
  // NOLINTBEGIN(modernize-use-std-numbers): Independent numerical references.
  constexpr std::array<std::array<std::array<Scalar, 3>, 7>, 3> references{{
      {{
          {{1.70804907917993112, -0.572211019490638134, -0.830747255583684391}},
          {{4.525182355894734081, -0.6483107747317554858,
            -0.7400886419700325224}},
          {{7.300382424822626657, -0.6533807896294626834,
            -0.7345606622178373758}},
          {{std::numeric_limits<Scalar>::infinity(), -0.6537201779716013184,
            -0.7341927033344866966}},
          {{1.71193740714830939, -0.7425865556203623343,
            -0.6460373387256466858}},
          {{4.525197610490848528, -0.6591590297900703357,
            -0.7283312934377910931}},
          {{7.300382484426250426, -0.6540596815440394662,
            -0.7338248797877701325}},
      }},
      {{
          {{0.5466419929249120401, -0.7053809694372357811,
            -0.6810612502245732054}},
          {{1.192362715747331185, -0.7213007218688114323,
            -0.6657646052436774528}},
          {{1.580862848212350495, -0.7214123748915957771,
            -0.6656589954295589339}},
          {{std::numeric_limits<Scalar>::infinity(), -0.7214130053459738221,
            -0.6656583991636034354}},
          {{0.5503140024926173574, -0.7377344664136666307,
            -0.6504633525976173052}},
          {{1.192377493939567348, -0.7215253022302901579,
            -0.6655522036073522379}},
          {{1.580862906544017951, -0.7214136358007672344,
            -0.6656578028979865458}},
      }},
      {{
          {{-0.1426226947447657344, -0.8342690355544944553,
            -0.5695000288328286345}},
          {{-0.09288548536407732224, -0.842212228179592133,
            -0.5634470573730538635}},
          {{-0.08993727692147405829, -0.842244417250500412,
            -0.5634227000258276208}},
          {{-0.0897413961994171685, -0.842244543733259699,
            -0.5634226043195225172}},
          {{-0.1397293204089470526, -0.8502958202012408922,
            -0.5573732015979692373}},
          {{-0.09287399656515503126, -0.8422768605168595369,
            -0.563398151723494879}},
          {{-0.08993723200008435972, -0.8422446702160378248,
            -0.5634225086132244237}},
      }},
  }};
  // NOLINTEND(modernize-use-std-numbers)
  constexpr std::array<Scalar, 3> shapes{0.25, 0.5, 0.75};
  constexpr std::array<int, 7> offsets{8, 16, 24, 0, -8, -16, -24};
  auto collisionPolicy = policy;
  collisionPolicy.iteration.rel = 2e-11;
  collisionPolicy.iteration.max_evaluations = 100000U;
  for (Index i = 0U; i < shapes.size(); ++i) {
    const auto left = beta(1.0, shapes.at(i));
    const auto right = gamma(shapes.at(i), 1.0);
    VSS_CHECK(left && right);
    if (!left || !right) {
      continue;
    }
    const std::array<Distribution, 2> terms{left.value(), right.value()};
    const auto sum = finiteConvolution(terms, collisionPolicy, limits);
    VSS_CHECK(sum);
    if (!sum) {
      continue;
    }
    for (Index j = 0U; j < offsets.size(); ++j) {
      const int offset = offsets.at(j);
      Scalar x = 1.0;
      if (offset > 0) {
        x += std::ldexp(1.0, -offset);
      } else if (offset < 0) {
        x -= std::ldexp(1.0, offset);
      }
      const auto actual = evaluate(sum.value(), x, collisionPolicy);
      VSS_CHECK(actual);
      if (!actual) {
        continue;
      }
      const auto& ref = references.at(i).at(j);
      checkLogReference(actual.value().log_density_or_mass, ref[0]);
      checkLogReference(actual.value().log_tails.log_cdf, ref[1]);
      checkLogReference(actual.value().log_tails.log_survival, ref[2]);
      if (std::isinf(ref[0])) {
        VSS_CHECK(actual.value().density_or_mass == ref[0]);
      } else {
        checkProbabilityReference(actual.value().density_or_mass,
                                  std::exp(ref[0]));
      }
      checkProbabilityReference(actual.value().cdf, std::exp(ref[1]));
      checkProbabilityReference(actual.value().survival, std::exp(ref[2]));
    }
  }
}

void nestedConditionedConvolutions() {
  auto nestedPolicy = policy;
  nestedPolicy.iteration.max_evaluations = 1000000U;
  constexpr Limits nestedLimits{
      .elements = 4096U, .bytes = 1048576U, .evaluations = 1000000U};
  const auto gaussian = normal(0.0, 1.0);
  const auto uniformLaw = uniform(-1.0, 1.0);
  const auto gammaLaw = gamma(0.75, 1.0);
  const auto poissonLaw = poisson(1.0);
  VSS_CHECK(gaussian && uniformLaw && gammaLaw && poissonLaw);
  if (!gaussian || !uniformLaw || !gammaLaw || !poissonLaw) {
    return;
  }
  const std::array<Distribution, 2> innerTerms{gaussian.value(),
                                               uniformLaw.value()};
  const auto innerSum =
      finiteConvolution(innerTerms, nestedPolicy, nestedLimits);
  VSS_CHECK(innerSum);
  if (!innerSum) {
    return;
  }
  const auto inner =
      truncatedDistribution(innerSum.value(),
                            IntervalSupport{.lower = -1.0,
                                            .upper = 2.0,
                                            .include_lower = true,
                                            .include_upper = true},
                            nestedPolicy, nestedLimits);
  VSS_CHECK(inner);
  if (!inner) {
    return;
  }
  struct Reference {
    Scalar x;
    Scalar density;
    Scalar cdf;
  };
  // Independent 45-digit quadrature. The inner normal-uniform CDF uses
  // A(z)=z*Phi(z)+phi(z); its truncated density is normalized on [-1,2].
  // For gamma, integrate with t=u^4 to remove the endpoint pole. For Poisson,
  // sum the finitely many contributing translates. Normalize the outer law
  // by its probability on [0,3].
  // NOLINTBEGIN(modernize-use-std-numbers): Independent numerical references.
  constexpr std::array<Reference, 8> gammaReferences{{
      {.x = 0.0, .density = 0.408750930798535627, .cdf = 0.0},
      {.x = 0.125,
       .density = 0.433421134608074563,
       .cdf = 0.0526889281433416872},
      {.x = 0.5, .density = 0.47606311895826076, .cdf = 0.224702930524422724},
      {.x = 1.0, .density = 0.461913682045503522, .cdf = 0.462346625657286845},
      {.x = 1.5, .density = 0.386370536074915292, .cdf = 0.676292540207743722},
      {.x = 2.0, .density = 0.284614251365499776, .cdf = 0.844369310035629748},
      {.x = 2.5, .density = 0.144493282797258222, .cdf = 0.945392012840927851},
      {.x = 3.0, .density = 0.0807019453144018992, .cdf = 1.0},
  }};
  constexpr std::array<Reference, 8> poissonReferences{{
      {.x = 0.0, .density = 0.367671932528969444, .cdf = 0.0},
      {.x = 0.125,
       .density = 0.379818747010406749,
       .cdf = 0.0467504052788088981},
      {.x = 0.5, .density = 0.396000367765910916, .cdf = 0.193211691971052891},
      {.x = 1.0, .density = 0.443310102638668761, .cdf = 0.386423383942105782},
      {.x = 1.5, .density = 0.39283069359069133, .cdf = 0.597271592780035075},
      {.x = 2.0, .density = 0.334548745792529877, .cdf = 0.773716563625658262},
      {.x = 2.5, .density = 0.227830540354895115, .cdf = 0.902647458283892831},
      {.x = 3.0, .density = 0.167869169052215461, .cdf = 1.0},
  }};
  // NOLINTEND(modernize-use-std-numbers)
  for (const bool usePoisson : {false, true}) {
    const std::array<Distribution, 2> terms{
        inner.value(), usePoisson ? poissonLaw.value() : gammaLaw.value()};
    const auto sum = finiteConvolution(terms, nestedPolicy, nestedLimits);
    VSS_CHECK(sum);
    if (!sum) {
      continue;
    }
    const auto outer =
        truncatedDistribution(sum.value(),
                              IntervalSupport{.lower = 0.0,
                                              .upper = 3.0,
                                              .include_lower = true,
                                              .include_upper = true},
                              nestedPolicy, nestedLimits);
    VSS_CHECK(outer);
    if (!outer) {
      continue;
    }
    for (const Scalar x : {-1.0, 4.0}) {
      const auto outside = evaluate(outer.value(), x, nestedPolicy);
      VSS_CHECK(outside);
      if (outside) {
        VSS_CHECK(outside.value().density_or_mass == 0.0);
        VSS_CHECK(outside.value().cdf == (x < 0.0 ? 0.0 : 1.0));
        VSS_CHECK(outside.value().survival == (x < 0.0 ? 1.0 : 0.0));
      }
    }
    auto limited = nestedPolicy;
    limited.iteration.max_evaluations = 1U;
    const auto exhausted = evaluate(outer.value(), 1.0, limited);
    VSS_CHECK(!exhausted &&
              exhausted.status().code() == ErrorCode::ResourceLimit);
    const auto& references = usePoisson ? poissonReferences : gammaReferences;
    for (const auto& reference : references) {
      const auto value = evaluate(outer.value(), reference.x, nestedPolicy);
      VSS_CHECK(value);
      if (!value) {
        continue;
      }
      checkProbabilityReference(value.value().density_or_mass,
                                reference.density);
      checkProbabilityReference(value.value().cdf, reference.cdf);
      checkProbabilityReference(value.value().survival, 1.0 - reference.cdf);
      if (reference.cdf == 0.0 || reference.cdf == 1.0) {
        VSS_CHECK(value.value().cdf == reference.cdf);
        VSS_CHECK(value.value().survival == 1.0 - reference.cdf);
      }
      checkLogReference(value.value().log_density_or_mass,
                        std::log(reference.density));
      const Scalar negativeInfinity = -std::numeric_limits<Scalar>::infinity();
      const Scalar logCdf =
          reference.cdf == 0.0 ? negativeInfinity : std::log(reference.cdf);
      const Scalar logSurvival =
          reference.cdf == 1.0 ? negativeInfinity : std::log1p(-reference.cdf);
      checkLogReference(value.value().log_tails.log_cdf, logCdf);
      checkLogReference(value.value().log_tails.log_survival, logSurvival);
    }
  }
}

void mixedConvolutionLogTails() {
  const auto gaussian = normal(0.0, 1.0);
  const auto coin = bernoulli(0.25);
  VSS_CHECK(gaussian && coin);
  if (!gaussian || !coin) {
    return;
  }
  const std::array<Distribution, 2> terms{gaussian.value(), coin.value()};
  const auto law = finiteConvolution(terms, policy, limits);
  VSS_CHECK(law);
  if (!law) {
    return;
  }

  struct Reference {
    Scalar x;
    Scalar logDensity;
    Scalar logCdf;
    Scalar logSurvival;
  };
  // 100-decimal-digit references from log(3*f(x)/4 + f(x-1)/4),
  // with f the standard normal density, CDF or survival.
  constexpr std::array<Reference, 9> references{{
      {.x = -80.0,
       .logDensity = -3201.206620605656454,
       .logCdf = -3205.588803429342174,
       .logSurvival = 0.0},
      {.x = -40.0,
       .logDensity = -801.2066206056564537,
       .logCdf = -804.8961240862055691,
       .logSurvival = 0.0},
      {.x = -8.0,
       .logDensity = -33.20655278516664487,
       .logCdf = -35.30105876183986595,
       .logSurvival = -4.666002577805327641e-16},
      {.x = -1.0,
       .logDensity = -1.634879907525933348,
       .logCdf = -2.082013057709794023,
       .logSurvival = -0.1331645724091564857},
      {.x = 0.0,
       .logDensity = -1.02248662016172218,
       .logCdf = -0.8802871750431276686,
       .logSurvival = -0.5355689190072658198},
      {.x = 1.0,
       .logDensity = -1.268640708091867149,
       .logCdf = -0.2797025807087531535,
       .logSurvival = -1.41062213443297537},
      {.x = 2.0,
       .logDensity = -2.292774316287244361,
       .logCdf = -0.0583989137649815081,
       .logSurvival = -2.869515348776096974},
      {.x = 8.0,
       .logDensity = -26.80357501625374639,
       .logCdf = -3.204197080145804693e-13,
       .logSurvival = -28.7691446709511018},
      {.x = 40.0,
       .logDensity = -762.8052328943245633,
       .logCdf = 0.0,
       .logSurvival = -766.469450925497435},
  }};
  for (const auto& reference : references) {
    const auto value = evaluate(law.value(), reference.x, policy);
    VSS_CHECK(value);
    if (!value) {
      continue;
    }
    VSS_CHECK(std::abs(value.value().log_density_or_mass -
                       reference.logDensity) < 2e-9);
    VSS_CHECK(std::abs(value.value().log_tails.log_cdf - reference.logCdf) <
              2e-9);
    VSS_CHECK(std::abs(value.value().log_tails.log_survival -
                       reference.logSurvival) < 2e-9);
    const auto matches = [](Scalar actual, Scalar logExpected) {
      const Scalar expected = std::exp(logExpected);
      return std::abs(actual - expected) <=
             (2e-11 * expected) +
                 (8.0 * std::numeric_limits<Scalar>::denorm_min());
    };
    VSS_CHECK(matches(value.value().density_or_mass, reference.logDensity));
    VSS_CHECK(matches(value.value().cdf, reference.logCdf));
    VSS_CHECK(matches(value.value().survival, reference.logSurvival));
  }
}
void emptySum() {
  const std::array<Distribution, 0> terms{};
  const auto law = finiteConvolution(terms, policy, limits);
  VSS_CHECK(law.hasValue());
  if (!law) {
    return;
  }
  VSS_CHECK(law.value().measure() == Measure::atom_mass);
  for (const Scalar x : {-1.0, 0.0, 1.0}) {
    const auto at = evaluate(law.value(), x, policy);
    VSS_CHECK(at.hasValue());
    if (at) {
      VSS_CHECK(at.value().density_or_mass == (x == 0.0 ? 1.0 : 0.0));
      VSS_CHECK(at.value().cdf == (x < 0.0 ? 0.0 : 1.0));
      VSS_CHECK(at.value().survival == (x < 0.0 ? 1.0 : 0.0));
    }
  }
  // A depth-one law can be wrapped 31 times before the depth cap rejects it.
  auto nested = law;
  for (Index depth = 1U; depth < 32U; ++depth) {
    const std::array<WeightedLaw, 1> term{
        {{.law = nested.value(), .weight = 1.0}}};
    auto next = mixture(term, policy, limits);
    VSS_CHECK(next.hasValue());
    if (!next) {
      return;
    }
    nested = std::move(next);
  }
  const std::array<WeightedLaw, 1> overLimit{
      {{.law = nested.value(), .weight = 1.0}}};
  const auto rejected = mixture(overLimit, policy, limits);
  VSS_CHECK(!rejected.hasValue() &&
            rejected.status().code() == ErrorCode::ResourceLimit);
}
template <std::size_t... I>
auto repeated(const Distribution& law, std::index_sequence<I...> /*indices*/) {
  return std::array<Distribution, sizeof...(I)>{((void)I, law)...};
}
void limitsAndMixedSum() {
  const auto gaussian = normal(0.0, 1.0);
  const auto coin = bernoulli(0.5);
  VSS_CHECK(gaussian.hasValue() && coin.hasValue());
  if (!gaussian || !coin) {
    return;
  }
  const auto maximum =
      repeated(gaussian.value(), std::make_index_sequence<32U>{});
  const auto excessive =
      repeated(gaussian.value(), std::make_index_sequence<33U>{});
  VSS_CHECK(finiteConvolution(maximum, policy, limits).hasValue());
  const auto rejected = finiteConvolution(excessive, policy, limits);
  VSS_CHECK(!rejected.hasValue() &&
            rejected.status().code() == ErrorCode::ResourceLimit);
  const std::array<Distribution, 2> terms{gaussian.value(), coin.value()};
  const auto mixed = finiteConvolution(terms, policy, limits);
  VSS_CHECK(mixed.hasValue());
  if (!mixed) {
    return;
  }
  for (const Scalar x : {-4.0, -1.0, 0.0, 0.5, 1.0, 3.0, 5.0}) {
    const auto at = evaluate(mixed.value(), x, policy);
    VSS_CHECK(at.hasValue());
    if (at) {
      VSS_CHECK(std::abs(at.value().cdf - (0.5 * (cdf(x) + cdf(x - 1.0)))) <
                2.0e-12);
      VSS_CHECK(std::abs(at.value().survival -
                         (0.5 * (survival(x) + survival(x - 1.0)))) < 2.0e-12);
    }
  }
}
} // namespace
int main() try {
  emptySum();
  limitsAndMixedSum();
  mixedConvolutionLogTails();
  nestedConditionedConvolutions();
  smoothConvolutionProfiles();
  singularGammaSums();
  interiorBetaGammaCollisions();
  infiniteMixedConvolutions();
} catch (...) {
  return 1;
}
