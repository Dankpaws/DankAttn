// Standalone experiment. Indices are logical token positions, never arena slots.
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

// 0: sink + recent, 1: rare token pairs, 2: question overlap, 3: longest match.
// The caller supplies room for min(n, budget) indices. Keep partial final pages.
extern "C" int select_kv(const int32_t* ids, int n, const int32_t* q, int m,
                         int budget, int mode, int32_t* out) {
    constexpr int page = 16;
    if (!ids || !out || n <= 0 || m < 0 || (m && !q) || budget < 64 ||
        budget % page || mode < 0 || mode > 3) return -1;
    const int pages = 1 + (n - 1) / page;
    const int slots = std::min(pages, budget / page);
    std::vector<bool> keep(pages);
    keep[0] = true;
    if (pages > 1) keep[1] = true;
    int free = slots - std::min(2, slots);
    const int tail = mode == 0 ? free : std::min(free, std::max(2, slots / 4));
    for (int i = 0; i < tail; ++i) keep[pages - 1 - i] = true;
    free -= tail;
    if (free) {
        auto pair = [](int a, int b) {
            return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
        };
        std::unordered_map<uint64_t, int> freq;
        const auto* src = mode == 1 ? ids : q;
        for (int i = 1; i < (mode == 1 ? n : m); ++i)
            ++freq[pair(src[i-1], src[i])];
        std::vector<double> score(pages);
        // Rolling longest common substring lengths. O(n*m) for a short question.
        std::vector<int> lengths(m);
        for (int i = 0; i < n; ++i) {
            if (mode == 3) {
                for (int j = m-1; j >= 0; --j) {
                    lengths[j] = ids[i] == q[j] ? 1 + (j ? lengths[j-1] : 0) : 0;
                    score[i/page] = std::max(score[i/page], double(lengths[j]));
                }
                continue;
            }
            if (!i) continue;
            auto it = freq.find(pair(ids[i-1], ids[i]));
            if (it != freq.end()) score[i/page] += mode == 1 ? 1.0 / it->second : 1.0;
        }
        std::vector<int> order;
        for (int p = 2; p < pages - tail; ++p) order.push_back(p);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return score[a] == score[b] ? a > b : score[a] > score[b];
        });
        // Copy neighboring pages as well: a name often precedes its body.
        for (int p : order) {
            for (int j : {p, p+1, p-1, p+2}) {
                if (free && j < pages && !keep[j]) {
                    keep[j] = true;
                    --free;
                }
            }
            if (!free) break;
        }
    }
    int count = 0;
    for (int i = 0; i < n; ++i) if (keep[i/page]) out[count++] = i;
    return count;
}
