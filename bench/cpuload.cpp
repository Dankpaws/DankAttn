// cpuload: background CPU memory traffic, to measure what CPU work costs a decode step (see docs/hardware.md).
// usage: cpuload <threads> <mode> <seconds>   mode: read (full-speed NEON stream over 256 MB per thread)
//                                                    trickle (64 KB read, then ~100 us idle: ~0.6 GB/s per thread)
//                                                    spin (pure ALU, no memory: tells CPU activity apart from memory traffic)
// Build: sh build.sh bench (-> build/cpuload).
#include <arm_neon.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: cpuload <threads> read|trickle|spin <seconds>\n"); return 1; }
  const int n = atoi(argv[1]);
  const std::string mode = argv[2];
  const double secs = atof(argv[3]);
  const size_t REG = size_t(256) << 20;
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> total{0};
  auto w = [&](int id) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    uint8_t* p = mode == "spin" ? nullptr : (uint8_t*)aligned_alloc(16384, REG);
    if (p) memset(p, id + 1, REG);
    uint64x2_t acc[8];
    for (int k = 0; k < 8; k++) acc[k] = vdupq_n_u64(0);
    uint64_t bytes = 0, x = id;
    size_t off = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      if (mode == "spin") {
        for (int i = 0; i < 100000; i++) x = x * 6364136223846793005ull + 1442695040888963407ull;
        continue;
      }
      const size_t chunk = mode == "trickle" ? (size_t(64) << 10) : (size_t(1) << 20);
      for (size_t c = off; c < off + chunk; c += 128)
        for (int k = 0; k < 8; k++) acc[k] = vaddq_u64(acc[k], vreinterpretq_u64_u8(vld1q_u8(p + c + 16 * k)));
      bytes += chunk;
      off = (off + chunk) % REG;
      if (mode == "trickle") usleep(100);
    }
    uint64_t s = x;
    for (int k = 0; k < 8; k++) s += vgetq_lane_u64(acc[k], 0);
    if (s == 42) printf(" ");
    total += bytes;
    free(p);
  };
  std::vector<std::thread> th;
  for (int i = 0; i < n; i++) th.emplace_back(w, i);
  const auto t0 = std::chrono::steady_clock::now();
  usleep(useconds_t(secs * 1e6));
  stop = true;
  for (auto& t : th) t.join();
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("cpuload threads=%d mode=%s secs=%.1f gbs=%.2f\n", n, mode.c_str(), dt, total / dt / 1e9);
  return 0;
}
