#ifndef VSS_SAMPLING_QUALIFICATION_HPP
#define VSS_SAMPLING_QUALIFICATION_HPP
#include <charconv>
#include <string_view>
#include <vss/math/Core.hpp>

namespace sampling_qualification {
using vss::math::Index;
inline constexpr Index fullDraws = 131072U;
inline Index draws = fullDraws;
inline Index selected = 0U;
inline bool configure(int argc, char** argv) {
  if (argc != 3)
    return false;
  const std::string_view mode(argv[1]);
  if (mode != "full" && mode != "regression")
    return false;
  const std::string_view cell(argv[2]);
  const auto parsed =
      std::from_chars(cell.data(), cell.data() + cell.size(), selected);
  if (parsed.ec != std::errc{} || parsed.ptr != cell.data() + cell.size())
    return false;
  draws = mode == "full" ? fullDraws : 64U;
  return true;
}
inline bool full() { return draws == fullDraws; }
inline bool includes(Index experiment) { return selected == experiment; }
} // namespace sampling_qualification
#endif
