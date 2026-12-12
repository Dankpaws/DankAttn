// clang++ -std=c++20 tests/pcache_dir.cpp -o build/pcache_dir && build/pcache_dir
#include "../engine/core/pcache.h"
#include <cassert>
#include <filesystem>
#include <fstream>
namespace fs = std::filesystem;
using dankattn::pcache::AsyncCache;

int main() {
  char root[] = "/tmp/dankattn-cache-XXXXXX";
  assert(mkdtemp(root));
  assert(!chmod(root, 0755));
  auto sentinel = fs::path(root) / "notes.tmp";
  std::ofstream(sentinel) << "keep";
  int scans = 0;
  auto init = [&](AsyncCache& c) {
    c.init("test", ".q4p", root, 1<<20, 0, 1, 1,
           [&](auto&, auto&) { ++scans; return false; });
  };
  fs::path staging;
  {
    AsyncCache first;
    init(first);
    assert(first.on);
    staging = fs::path(first.dir) / "0123456789abcdef-4.q4p.tmp";
    std::ofstream(staging) << "in progress";
    std::ofstream(first.dir + "/notes.tmp") << "keep";
    std::ofstream(first.dir + "/other.q4p") << "keep";
    fs::create_symlink(sentinel, first.dir + "/0123456789abcdef-3.q4p");
    AsyncCache second;
    init(second);
    assert(!second.on && fs::exists(staging));
  }
  AsyncCache restart;
  init(restart);
  assert(restart.on && !fs::exists(staging) && scans == 0);
  assert(fs::exists(sentinel) && fs::exists(restart.dir + "/notes.tmp"));
  assert(fs::exists(restart.dir + "/other.q4p"));
  struct stat st{};
  assert(!stat(root, &st) && (st.st_mode & 0777) == 0755);
  assert(!stat(restart.dir.c_str(), &st) && (st.st_mode & 0777) == 0700);
  // A failed worker must not cause the pool to load the same entry forever.
  restart.ents.push_back({"broken", {1,2,3}, 12, 0, 3});
  uint32_t keep;
  assert(restart.best({1,2,3,4}, &keep) == 0 && keep == 3);
  auto fail = [](double*) -> uint32_t { return 0; };
  assert(restart.start_load("broken", 1, 0, true, [] {}, [](auto&) {}, fail));
  assert(!restart.finish_load(fail));
  assert(restart.best({1,2,3,4}, &keep) == -1);
  fs::remove_all(root);
}
