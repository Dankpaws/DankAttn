// Page-cache residency of files, and dropping it: evict [-n] <file>...
// Maps each file, counts its resident pages (mincore), and unless -n calls msync(MS_INVALIDATE) on the whole range
// and counts again. Used to make a PLE table cold while the model weights stay cached (purge drops everything), and
// with -n to read how much of a table a live server holds.
// Build: sh build.sh bench (or clang++ -std=c++20 -O2 bench/evict.mm -o build/evict)
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

int main(int argc, char** argv) {
  const size_t pg = size_t(getpagesize());
  bool dry = false;
  size_t tot = 0, res_before = 0, res_after = 0, bytes = 0;
  for (int a = 1; a < argc; a++) {
    if (!strcmp(argv[a], "-n")) { dry = true; continue; }
    int fd = open(argv[a], O_RDONLY);
    if (fd < 0) { perror(argv[a]); return 1; }
    struct stat st;
    fstat(fd, &st);
    if (st.st_size == 0) { close(fd); continue; }
    void* m = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { perror("mmap"); return 1; }
    const size_t np = (size_t(st.st_size) + pg - 1) / pg;
    std::vector<char> v(np);
    mincore(m, st.st_size, v.data());
    for (char c : v) res_before += (c & MINCORE_INCORE) ? 1 : 0;
    if (!dry) {
      if (msync(m, st.st_size, MS_INVALIDATE) != 0) perror("msync");
      mincore(m, st.st_size, v.data());
      for (char c : v) res_after += (c & MINCORE_INCORE) ? 1 : 0;
    }
    tot += np;
    bytes += size_t(st.st_size);
    munmap(m, st.st_size);
  }
  if (dry)
    printf("resident: %zu of %zu pages (%.1f%%), %.2f of %.2f GB\n", res_before, tot, 100.0 * res_before / (tot ? tot : 1),
           res_before * double(pg) / 1e9, bytes / 1e9);
  else
    printf("evict: %zu pages, resident before %zu, after %zu\n", tot, res_before, res_after);
  return 0;
}
