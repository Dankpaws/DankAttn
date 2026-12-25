#pragma once
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RetainIndex RetainIndex;

typedef struct RetainStats {
    double select_ms;
    uint32_t pages_selected;
    uint32_t mandatory_pages;
    uint32_t hops_used;
    uint32_t symbols_resolved;
    uint32_t decoys_penalized;
} RetainStats;

enum RetainMode {
    RETAIN_MODE_RECENT      = 0,
    RETAIN_MODE_RARE        = 1,
    RETAIN_MODE_QUERY       = 2,
    RETAIN_MODE_LONGEST     = 3,
    RETAIN_MODE_IDF         = 4,
    RETAIN_MODE_SYMBOL      = 5,
    RETAIN_MODE_GRAPH       = 6,
    RETAIN_MODE_CLEAN_GRAPH = 7,
};

RetainIndex* retain_index_create(const int32_t* ids, int n, int page_tokens,
                                 const char* const* vocab_pieces, int vocab_size);

void retain_index_destroy(RetainIndex* idx);

int retain_select_pages(const RetainIndex* idx, const int32_t* q, int m,
                        int budget_tokens, int mode,
                        uint32_t* out_pages, int max_pages,
                        RetainStats* stats);

#ifdef __cplusplus
}
#endif
