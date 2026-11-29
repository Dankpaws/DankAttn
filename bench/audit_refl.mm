// Barrier-audit self-check: reflection access per buffer index for a few kernels (DANKATTN_AUDIT=1). No pack needed.
#include "../engine/mtl.h"
#include <cstdio>
int main() {
  @autoreleasepool {
    mtl::Ctx C;
    std::string src = mtl::slurp(mtl::tree_root() + "/engine/kernels/hy4.metal");
    src += "\nkernel void k_probe(device const float* a [[buffer(0)]], device float* b [[buffer(1)]], uint i [[thread_position_in_grid]]) { b[i] = a[i]; }\n";
    const std::string tiny = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k_tiny(device const float* a [[buffer(0)]], device float* b [[buffer(1)]], uint i [[thread_position_in_grid]]) { b[i] = a[i]; }\n";
    { id<MTLComputePipelineState> p = C.pipe(tiny, "k_tiny"); auto it = dankattn::audit::psos().find((__bridge const void*)p);
      printf("k_tiny (own lib):"); for (int i = 0; i < 4; i++) printf(" %d", it->second.acc[i]); printf("\n"); }
    for (const char* fn : {"h4_route", "h4_plan", "h4_combine", "k_probe"}) {
      id<MTLComputePipelineState> p = C.pipe(src, fn);
      auto it = dankattn::audit::psos().find((__bridge const void*)p);
      printf("%-12s found %d:", fn, it != dankattn::audit::psos().end());
      if (it != dankattn::audit::psos().end()) for (int i = 0; i < 12; i++) printf(" %d", it->second.acc[i]);
      printf("\n");
    }
  }
  return 0;
}
