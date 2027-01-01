/*
 *
 *    Copyright (c) 2026
 *      SMASH Team
 *
 *    GNU General Public License (GPLv3 or later)
 *
 */

#include "vir/test.h"  // This include has to be first

#include "smash/particletype.h"

#include <filesystem>
#include <fstream>
#include <iterator>

#include "setup.h"
#include "smash/decaymodes.h"

using namespace smash;

static const std::filesystem::path testoutputpath =
    std::filesystem::absolute(SMASH_TEST_OUTPUT_PATH) / "lazy_caches";

static std::string content(const std::filesystem::path &path) {
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

static std::vector<double> spectral_functions() {
  std::vector<double> values;
  for (const ParticleType &t : ParticleType::list_all()) {
    if (!t.is_stable()) {
      for (double m = 0.3; m < 3.; m += 0.1) {
        values.push_back(t.spectral_function(m));
      }
      values.push_back(t.min_mass_spectral());
    }
  }
  return values;
}

TEST(init) {
  std::filesystem::create_directories(testoutputpath);
  // f2 -> rho rho, a1 -> rho pi, rho -> pi pi: all kinds of hadronic decays
  ParticleType::create_type_list(
      "# NAME MASS[GEV] WIDTH[GEV] PARITY PDG\n"
      "π  0.138 7.7e-9 - 111 211\n"
      "ρ  0.776 0.149  - 113 213\n"
      "f₂ 1.275 0.185  + 225\n"
      "a₁ 1.26  0.42   + 20113 20213\n");
  DecayModes::load_decaymodes(
      "ρ\n1. 1 π π\n\n"
      "f₂\n0.85 2 π π\n0.15 0 ρ ρ\n\n"
      "a₁\n1. 0 ρ π\n");
}

TEST(write_and_read) {
  sha256::Hash hash{}, other_hash{};
  hash[0] = 1;
  const auto empty = testoutputpath / "empty.bin";
  const auto full = testoutputpath / "full.bin";
  const auto again = testoutputpath / "again.bin";
  const auto damaged = testoutputpath / "damaged.bin";

  ParticleType::write_lazy_caches(empty, hash);
  ParticleType::initialize_lazy_caches();
  const std::vector<double> computed = spectral_functions();
  ParticleType::write_lazy_caches(full, hash);
  VERIFY(content(full).size() > content(empty).size() + 2 * 200 * 8);

  // back to the start, and then to the file instead of computing
  VERIFY(ParticleType::read_lazy_caches(empty, hash));
  VERIFY(ParticleType::read_lazy_caches(full, hash));
  ParticleType::write_lazy_caches(again, hash);
  VERIFY(content(again) == content(full));
  VERIFY(spectral_functions() == computed);

  // what does not fit is refused, and changes nothing
  VERIFY(!ParticleType::read_lazy_caches(empty, other_hash));
  VERIFY(!ParticleType::read_lazy_caches(testoutputpath / "none.bin", hash));
  for (const double part : {0., 0.01, 0.3, 0.9, 0.999}) {
    const std::string bytes = content(full);
    std::ofstream(damaged, std::ios::binary)
        << bytes.substr(0, static_cast<size_t>(part * bytes.size()));
    VERIFY(!ParticleType::read_lazy_caches(damaged, hash)) << part;
  }
  VERIFY(spectral_functions() == computed);

  // a place that cannot be written is no error, and no parts are left behind
  ParticleType::write_lazy_caches(full / "no_directory" / "x.bin", hash);
  for (const auto &f : std::filesystem::directory_iterator(testoutputpath)) {
    VERIFY(f.path().extension() != ".part") << f.path();
  }
}
