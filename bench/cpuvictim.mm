// A stand-in for "other work on the machine": cpuvictim <threads> <seconds>
// Runs `threads` busy threads (a short integer loop per op) and prints, every 100 ms, the window's start time in ms
// since launch and the ops done in it. Run it beside a fetch or a prefill to see how much CPU that leaves the rest of
// the machine. Build: clang++ -std=c++20 -O2 bench/cpuvictim.mm -o build/cpuvictim (or: sh build.sh bench)
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
  const unsigned nt = argc > 1 ? unsigned(atoi(argv[1])) : 8u;
  const double secs = argc > 2 ? atof(argv[2]) : 10.0;
  std::atomic<bool> stop{false};
  std::vector<std::atomic<uint64_t>> ops(nt);
  for (auto& o : ops) o = 0;
  std::vector<std::thread> th;
  for (unsigned t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      uint64_t x = t + 1, n = 0;
      while (!stop.load(std::memory_order_relaxed)) {
        for (int i = 0; i < 4096; i++) x = x * 6364136223846793005ull + 1442695040888963407ull;
        n++;
        if ((n & 15) == 0) ops[t].store(n, std::memory_order_relaxed);
      }
      ops[t].store(n + (x == 42), std::memory_order_relaxed);
    });
  const auto t0 = std::chrono::steady_clock::now();
  uint64_t last = 0;
  for (int w = 0; w < int(secs * 10); w++) {
    std::this_thread::sleep_until(t0 + std::chrono::milliseconds(100 * (w + 1)));
    uint64_t s = 0;
    for (auto& o : ops) s += o.load(std::memory_order_relaxed);
    printf("%d %llu\n", 100 * w, (unsigned long long)(s - last));
    fflush(stdout);
    last = s;
  }
  stop = true;
  for (auto& x : th) x.join();
  return 0;
}
