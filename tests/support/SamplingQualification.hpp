#ifndef VSS_SAMPLING_QUALIFICATION_HPP
#define VSS_SAMPLING_QUALIFICATION_HPP

#include <cstdint>
#include <span>
#include <sstream>
#include <string_view>
#include <vss/math/Core.hpp>

namespace sampling_qualification {
using vss::math::Index;
inline constexpr Index fullDraws = 131072U;
inline constexpr std::uint64_t rootSeed = 0x735B2D18C409A6EFULL;
inline constexpr std::uint64_t experimentSeed(Index experiment) {
  return rootSeed + static_cast<std::uint64_t>(experiment);
}

struct Settings final {
  Index draws;
  Index selected;
  bool valid;
};

inline Settings parse(int argc, char** argv) {
  if (argc != 3 || argv == nullptr) {
    return {.draws = 0U, .selected = 0U, .valid = false};
  }
  const std::span<char*> arguments(argv, static_cast<std::size_t>(argc));
  const std::string_view mode(arguments[1]);
  if (mode != "full" && mode != "regression") {
    return {.draws = 0U, .selected = 0U, .valid = false};
  }
  std::istringstream cell(arguments[2]);
  Index selected = 0U;
  cell >> selected;
  if (!cell || !cell.eof()) {
    return {.draws = 0U, .selected = 0U, .valid = false};
  }
  return {.draws = mode == "full" ? fullDraws : 64U,
          .selected = selected,
          .valid = true};
}

// The entry point initializes the immutable settings before any fixture runs.
inline const Settings& settings(int argc = 0, char** argv = nullptr) {
  static const Settings value = parse(argc, argv);
  return value;
}
inline bool full() { return settings().draws == fullDraws; }
inline bool includes(Index experiment) {
  return settings().selected == experiment;
}
} // namespace sampling_qualification
#endif
