// Chunked WY-representation Gated DeltaNet prefill kernels for Apple Silicon Metal 4 (M5 NAX).
// Mathematically identical to token-by-token gdn_scan (C=32 tokens/chunk, dk == dv == 128):
//   Pass 1 (gdn_chunk_wy): parallel over (chunk, head), 64 threads (2 SGs) — uses NAX matmul2d
//     for K@K^T, Q@K^T, W=T@(beta*exp(G)*K), U=T@(beta*V), and emits chunk-contiguous bf16 tiles.
//   Pass 2 (gdn_chunk_recur): parallel over (head, dv/32), 64 threads (2 SGs) — keeps S[32][128]
//     in threadgroup memory across all chunks with vectorized bfloat4 loads + NAX matmul2d.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#include "fragment_matmul.metal"

struct GdnArgs {
  uint M, split, N;
  uint nk, nv, dk, dv;
  uint conv_par;
  uint mode;
  uint row0;
};

static inline float psum(device const float* y, uint split, uint M, uint N, uint m, uint n) {
  float s = 0.0f;
  for (uint p = 0; p < split; p++) s += y[(size_t(p) * M + m) * N + n];
  return s;
}

static inline float gsilu(float x) { return x / (1.0f + exp(-x)); }
static inline float gsigm(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float gsoftplus(float x) { return x > 20.0f ? x : log(1.0f + exp(x)); }

// Pass 1 (fused gdn_pre + WY): Grid (nchunks, nv, 1), TG (64, 1, 1) = 2 simdgroups.
// Sliding-window causal conv (reads each y row once instead of 4x) + L2 norm + NAX matmul2d
// for K@K^T, Q@K^T, W=T@(beta*exp(G)*K), U=T@(beta*V). Eliminates gdn_pre and 12 GB of DRAM traffic.
kernel void gdn_chunk_wy(device const float* y [[buffer(0)]],
                         device const float* convh [[buffer(1)]],
                         device const float* convw [[buffer(2)]],
                         device const float* A_log [[buffer(3)]],
                         device const float* dt_bias [[buffer(4)]],
                         device bfloat* g_w [[buffer(5)]],
                         device bfloat* g_u [[buffer(6)]],
                         device bfloat* g_ks [[buffer(7)]],
                         device bfloat* g_qs [[buffer(8)]],
                         device bfloat* g_p [[buffer(9)]],
                         device float* g_gc [[buffer(10)]],
                         constant GdnArgs& a [[buffer(11)]],
                         uint2 g [[threadgroup_position_in_grid]],
                         ushort t [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort l [[thread_index_in_simdgroup]]) {
  constexpr uint C = 32u, D = 128u;
  const uint ch = g.x, hv = g.y;
  const uint nchunks = (a.M + C - 1u) / C;
  const uint r0 = ch * C;
  const uint L = min(C, a.M - r0);

  const uint CC = 2u * a.nk * a.dk + a.nv * a.dv;
  const uint hk = hv / (a.nv / a.nk);
  const uint chq = hk * a.dk, chk = a.nk * a.dk + hk * a.dk, chv = 2u * a.nk * a.dk + hv * a.dv;
  device const float* hin = convh + a.conv_par * 3u * CC;

  threadgroup bfloat K_s[C][D];      // 8 KB
  threadgroup bfloat Q_s[C][D];      // 8 KB (also reused for V_s in step 3)
  threadgroup float M_s[C][C];       // 4 KB
  threadgroup float T_s[C][C];       // 4 KB
  threadgroup float beta_s[C];
  threadgroup float gcum_s[C];
  threadgroup float red2[2][4];      // [token parity][2 SGs x {nq, nk2}]

  // Load beta and exact log-decay g = -exp(A_log[hv]) * softplus(aa + dt_bias[hv])
  if (t < C) {
    if (t < L) {
      const uint rr = r0 + t;
      const float bb = psum(y, a.split, a.M, a.N, rr, CC + a.nv * a.dv + hv);
      const float aa = psum(y, a.split, a.M, a.N, rr, CC + a.nv * a.dv + a.nv + hv);
      beta_s[t] = gsigm(bb);
      gcum_s[t] = -exp(A_log[hv]) * gsoftplus(aa + dt_bias[hv]);
    } else {
      beta_s[t] = 0.0f;
      gcum_s[t] = 0.0f;
    }
  }

  // Fused sliding-window conv + silu + L2 norm for Q and K (64 threads x 2 dims/thread = 128 dims)
  const uint d0_t = uint(t) * 2u;
  const float inv_sqrt_dk = rsqrt(float(a.dk));
  const float4 cw_q0 = *(device const float4*)(convw + (chq + d0_t + 0u) * 4u);
  const float4 cw_q1 = *(device const float4*)(convw + (chq + d0_t + 1u) * 4u);
  const float4 cw_k0 = *(device const float4*)(convw + (chk + d0_t + 0u) * 4u);
  const float4 cw_k1 = *(device const float4*)(convw + (chk + d0_t + 1u) * 4u);
  auto read_y2 = [&](int src, uint ch_base) -> float2 {
    if (src < 0) return *(device const float2*)(hin + size_t(3 + src) * CC + ch_base + d0_t);
    if (a.split == 1u) return *(device const float2*)(y + size_t(src) * a.N + ch_base + d0_t);
    return float2(psum(y, a.split, a.M, a.N, uint(src), ch_base + d0_t + 0u),
                  psum(y, a.split, a.M, a.N, uint(src), ch_base + d0_t + 1u));
  };
  float2 qh0 = read_y2(int(r0) - 3, chq), qh1 = read_y2(int(r0) - 2, chq), qh2 = read_y2(int(r0) - 1, chq);
  float2 kh0 = read_y2(int(r0) - 3, chk), kh1 = read_y2(int(r0) - 2, chk), kh2 = read_y2(int(r0) - 1, chk);
  for (uint i = 0u; i < C; i++) {
    if (i < L) {
      const float2 qcur = read_y2(int(r0 + i), chq);
      const float2 kcur = read_y2(int(r0 + i), chk);
      const float qr0 = gsilu(fma(cw_q0.w, qcur.x, fma(cw_q0.z, qh2.x, fma(cw_q0.y, qh1.x, cw_q0.x * qh0.x))));
      const float qr1 = gsilu(fma(cw_q1.w, qcur.y, fma(cw_q1.z, qh2.y, fma(cw_q1.y, qh1.y, cw_q1.x * qh0.y))));
      const float kr0 = gsilu(fma(cw_k0.w, kcur.x, fma(cw_k0.z, kh2.x, fma(cw_k0.y, kh1.x, cw_k0.x * kh0.x))));
      const float kr1 = gsilu(fma(cw_k1.w, kcur.y, fma(cw_k1.z, kh2.y, fma(cw_k1.y, kh1.y, cw_k1.x * kh0.y))));
      qh0 = qh1; qh1 = qh2; qh2 = qcur;
      kh0 = kh1; kh1 = kh2; kh2 = kcur;
      const float pq = simd_sum(fma(qr0, qr0, qr1 * qr1));
      const float pk = simd_sum(fma(kr0, kr0, kr1 * kr1));
      // One barrier per token, so the partial sums alternate between two buffers: with a single buffer, a
      // simdgroup that ran ahead overwrote token i's sums with token i+1's before the other simdgroup had read
      // them (the second race fixed 2026-12-04). Buffer i & 1 is next written at token i + 2, which neither
      // simdgroup reaches before both have passed token i + 1's barrier.
      threadgroup float* rb = red2[i & 1u];
      if (l == 0u) { rb[sg] = pq; rb[2u + sg] = pk; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float iq = rsqrt((rb[0] + rb[1]) + 1e-6f) * inv_sqrt_dk;
      const float ik = rsqrt((rb[2] + rb[3]) + 1e-6f);
      Q_s[i][d0_t + 0u] = bfloat(qr0 * iq); Q_s[i][d0_t + 1u] = bfloat(qr1 * iq);
      K_s[i][d0_t + 0u] = bfloat(kr0 * ik); K_s[i][d0_t + 1u] = bfloat(kr1 * ik);
    } else {
      Q_s[i][d0_t + 0u] = bfloat(0.0f); Q_s[i][d0_t + 1u] = bfloat(0.0f);
      K_s[i][d0_t + 0u] = bfloat(0.0f); K_s[i][d0_t + 1u] = bfloat(0.0f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Prefix sum of gcum_s (32 elements)
  if (t == 0u) {
    float acc = 0.0f;
    for (uint i = 0u; i < L; i++) { acc += gcum_s[i]; gcum_s[i] = acc; }
    for (uint i = L; i < C; i++) gcum_s[i] = acc;
    g_gc[size_t(hv) * nchunks + ch] = exp(acc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto c_kk = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto c_qk = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();

  const uint sg_row0 = sg * 16u;
  for (int i = 0; i < 16; i++) { c_kk[i] = 0.0f; c_qk[i] = 0.0f; }

  // 1. NAX matmul2d: K @ K^T and Q @ K^T simultaneously (shares wb = K^T!)
  for (uint kb = 0u; kb < 4u; kb++) {
    const uint dk0 = kb * 32u;
    // wb = K_s[0..31][dk0..+32]
    for (int hh = 0; hh < 2; hh++)
      for (int qq = 0; qq < 4; qq++) {
        const uint row_k = m0 + 8u * qq, col_k = dk0 + n0 + 16u * hh;
        const bfloat4 v4 = *(threadgroup const bfloat4*)(&K_s[row_k][col_k]);
        wb[hh * 16 + qq * 4 + 0] = v4.x; wb[hh * 16 + qq * 4 + 1] = v4.y;
        wb[hh * 16 + qq * 4 + 2] = v4.z; wb[hh * 16 + qq * 4 + 3] = v4.w;
      }
    // xa = K_s[sg_row0..+16][dk0..+32] -> c_kk += K @ K^T
    for (int h = 0; h < 2; h++)
      for (int r = 0; r < 2; r++) {
        const uint rr = sg_row0 + m0 + 8u * r, kk = dk0 + n0 + 16u * h;
        const bfloat4 v4 = *(threadgroup const bfloat4*)(&K_s[rr][kk]);
        xa[h * 8 + r * 4 + 0] = v4.x; xa[h * 8 + r * 4 + 1] = v4.y;
        xa[h * 8 + r * 4 + 2] = v4.z; xa[h * 8 + r * 4 + 3] = v4.w;
      }
    DANKATTN_FRAGMENT_RUN(op, xa, wb, c_kk, l);
    // xa = Q_s[sg_row0..+16][dk0..+32] -> c_qk += Q @ K^T
    for (int h = 0; h < 2; h++)
      for (int r = 0; r < 2; r++) {
        const uint rr = sg_row0 + m0 + 8u * r, kk = dk0 + n0 + 16u * h;
        const bfloat4 v4 = *(threadgroup const bfloat4*)(&Q_s[rr][kk]);
        xa[h * 8 + r * 4 + 0] = v4.x; xa[h * 8 + r * 4 + 1] = v4.y;
        xa[h * 8 + r * 4 + 2] = v4.z; xa[h * 8 + r * 4 + 3] = v4.w;
      }
    DANKATTN_FRAGMENT_RUN(op, xa, wb, c_qk, l);
  }

  // Write M_s (strictly lower triangular) and g_p (lower triangular including diagonal)
  const size_t p_base = (size_t(hv) * nchunks + ch) * C * C;
  for (int i = 0; i < 16; i++) {
    const uint rr = sg_row0 + m0 + 8u * ((i >> 2) & 1);
    const uint jj = n0 + (i & 3) + 16u * (i >> 3);
    const float gdiff = (jj <= rr && rr < L) ? exp(gcum_s[rr] - gcum_s[jj]) : 0.0f;
    M_s[rr][jj] = (jj < rr && rr < L) ? (beta_s[rr] * gdiff * c_kk[i]) : 0.0f;
    T_s[rr][jj] = (rr == jj) ? 1.0f : 0.0f;
    g_p[p_base + rr * C + jj] = (jj <= rr && rr < L) ? bfloat(gdiff * c_qk[i]) : bfloat(0.0f);
  }

  // Emit Q_scaled and K_scaled (transposed [D][C]) while we still have Q_s and K_s
  const size_t hc_base = (size_t(hv) * nchunks + ch) * C * D;
  const float g_end = gcum_s[L - 1u];
  for (uint i = 0u; i < C; i++) {
    const float eg = (i < L) ? exp(gcum_s[i]) : 0.0f;
    const float ek = (i < L) ? exp(g_end - gcum_s[i]) : 0.0f;
    g_qs[hc_base + i * D + d0_t + 0u] = bfloat(eg * float(Q_s[i][d0_t + 0u]));
    g_qs[hc_base + i * D + d0_t + 1u] = bfloat(eg * float(Q_s[i][d0_t + 1u]));
    g_ks[hc_base + (d0_t + 0u) * C + i] = bfloat(ek * float(K_s[i][d0_t + 0u]));
    g_ks[hc_base + (d0_t + 1u) * C + i] = bfloat(ek * float(K_s[i][d0_t + 1u]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. Forward substitution: T = (I + M)^-1 (unit lower triangular, 32 lanes parallel in j)
  for (uint i = 1u; i < L; i++) {
    if (t < i) {
      float s = 0.0f;
      for (uint m = t; m < i; m++) s = fma(M_s[i][m], T_s[m][t], s);
      T_s[i][t] = -s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Scale T_s columns: Tb[i][j] = T_s[i][j] * beta[j], and Tbg[i][j] = Tb[i][j] * exp(G_j)
  // Reuse M_s for Tbg and T_s for Tb!
  for (uint idx = t; idx < C * C; idx += 64u) {
    const uint i = idx >> 5, j = idx & 31u;
    const float tb = (j <= i && i < L) ? (T_s[i][j] * beta_s[j]) : 0.0f;
    T_s[i][j] = tb;
    M_s[i][j] = tb * exp(gcum_s[j]);
  }
  // Fused sliding-window conv + silu for V into Q_s (reusing Q_s[C][D]!)
  {
    const float4 cw_v0 = *(device const float4*)(convw + (chv + d0_t + 0u) * 4u);
    const float4 cw_v1 = *(device const float4*)(convw + (chv + d0_t + 1u) * 4u);
    float2 vh0 = read_y2(int(r0) - 3, chv), vh1 = read_y2(int(r0) - 2, chv), vh2 = read_y2(int(r0) - 1, chv);
    for (uint i = 0u; i < C; i++) {
      if (i < L) {
        const float2 vcur = read_y2(int(r0 + i), chv);
        const float vr0 = gsilu(fma(cw_v0.w, vcur.x, fma(cw_v0.z, vh2.x, fma(cw_v0.y, vh1.x, cw_v0.x * vh0.x))));
        const float vr1 = gsilu(fma(cw_v1.w, vcur.y, fma(cw_v1.z, vh2.y, fma(cw_v1.y, vh1.y, cw_v1.x * vh0.y))));
        vh0 = vh1; vh1 = vh2; vh2 = vcur;
        Q_s[i][d0_t + 0u] = bfloat(vr0); Q_s[i][d0_t + 1u] = bfloat(vr1);
      } else {
        Q_s[i][d0_t + 0u] = bfloat(0.0f); Q_s[i][d0_t + 1u] = bfloat(0.0f);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. NAX matmul2d: W = M_s @ K_s and U = T_s @ V_s (each SG handles 16 rows x 128 dims = 4 tiles of 32 dims)
  // Load xa_w = M_s[sg_row0..+16][0..31] and xa_u = T_s[sg_row0..+16][0..31] once!
  auto xa_w = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto xa_u = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  for (int i = 0; i < 16; i++) {
    const uint rr = sg_row0 + m0 + 8u * ((i >> 2) & 1);
    const uint kk = n0 + (i & 3) + 16u * (i >> 3);
    xa_w[i] = bfloat(M_s[rr][kk]);
    xa_u[i] = bfloat(T_s[rr][kk]);
  }
  for (uint db = 0u; db < 4u; db++) {
    const uint dk0 = db * 32u;
    // W tile [16, 32]: wb[n=dk, k=tok] = K_s[tok][dk]
    for (int i = 0; i < 16; i++) c_kk[i] = 0.0f;
    for (int hh = 0; hh < 2; hh++)
      for (int qq = 0; qq < 4; qq++) {
        const uint dk = dk0 + m0 + 8u * qq, tok = n0 + 16u * hh;
        for (int e = 0; e < 4; e++) wb[hh * 16 + qq * 4 + e] = K_s[tok + e][dk];
      }
    DANKATTN_FRAGMENT_RUN(op, xa_w, wb, c_kk, l);
    for (int i = 0; i < 16; i++) {
      const uint rr = sg_row0 + m0 + 8u * ((i >> 2) & 1);
      const uint dk = dk0 + n0 + (i & 3) + 16u * (i >> 3);
      g_w[hc_base + rr * D + dk] = bfloat(c_kk[i]);
    }
    // U tile [16, 32]: wb[n=dv, k=tok] = Q_s[tok][dv] (holding V)
    for (int i = 0; i < 16; i++) c_qk[i] = 0.0f;
    for (int hh = 0; hh < 2; hh++)
      for (int qq = 0; qq < 4; qq++) {
        const uint dk = dk0 + m0 + 8u * qq, tok = n0 + 16u * hh;
        for (int e = 0; e < 4; e++) wb[hh * 16 + qq * 4 + e] = Q_s[tok + e][dk];
      }
    DANKATTN_FRAGMENT_RUN(op, xa_u, wb, c_qk, l);
    for (int i = 0; i < 16; i++) {
      const uint rr = sg_row0 + m0 + 8u * ((i >> 2) & 1);
      const uint dk = dk0 + n0 + (i & 3) + 16u * (i >> 3);
      g_u[hc_base + rr * D + dk] = bfloat(c_qk[i]);
    }
  }
}

// Pass 2: Grid (nv, dv/32, 1), TG (64, 1, 1) = 2 simdgroups.
// Keeps S_tg[32][128] (float, 16 KB) in threadgroup memory across all chunks.
// Uses vectorized bfloat4 loads + NAX matmul2d(16, 32, 32, false, true).
kernel void gdn_chunk_recur(device const float* y [[buffer(0)]],
                            device float* convh [[buffer(1)]],
                            device float* S [[buffer(2)]],
                            device const bfloat* g_w [[buffer(3)]],
                            device const bfloat* g_u [[buffer(4)]],
                            device const bfloat* g_ks [[buffer(5)]],
                            device const bfloat* g_qs [[buffer(6)]],
                            device const bfloat* g_p [[buffer(7)]],
                            device const float* g_gc [[buffer(8)]],
                            device float* oraw [[buffer(9)]],
                            constant GdnArgs& a [[buffer(10)]],
                            uint2 g [[threadgroup_position_in_grid]],
                            ushort t [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort l [[thread_index_in_simdgroup]]) {
  constexpr uint C = 32u, D = 128u;
  const uint hv = g.x, c0 = g.y * 32u;
  const uint nchunks = (a.M + C - 1u) / C;

  threadgroup float S_tg[32][128];   // 16 KB: [col 0..31][dk 0..127]
  threadgroup bfloat U_tg[32][32];   // 2 KB: [col 0..31][tok 0..31] (transposed for trans_b=true!)

  device float* Sh = S + size_t(hv) * a.dk * a.dv;
  for (uint idx = t; idx < 32u * 32u; idx += 64u) {
    const uint col = idx >> 5, k4 = idx & 31u;
    const float4 v = *(device const float4*)(Sh + size_t(c0 + col) * D + k4 * 4u);
    *(threadgroup float4*)(&S_tg[col][k4 * 4u]) = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto xa = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  // Step 1's bf16 S_tg fragments, kept in registers and reused by step 2. Step 3 overwrites S_tg (each
  // simdgroup its own 16 columns) while the other simdgroup may still be in step 2, so step 2 must not read
  // S_tg. Until 2026-12-04 it did: a threadgroup-memory race that made prefill nondeterministic. Reusing
  // the fragments also halves the S_tg reads (prefill +1.8% on the M5 Ultra); arithmetic is unchanged.
  auto wb0 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb1 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb2 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto wb3 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();

  for (uint ch = 0u; ch < nchunks; ch++) {
    const uint r0 = ch * C;
    const uint L = min(C, a.M - r0);
    const size_t hc_base = (size_t(hv) * nchunks + ch) * C * D;
    const size_t p_base = (size_t(hv) * nchunks + ch) * C * C;
    const uint sg_row0 = sg * 16u;

    // 1. U_tilde[sg_row0..+16][0..31] = U - W @ S_tg^T
    for (int i = 0; i < 16; i++) acc[i] = 0.0f;
    {
      const uint dk0 = 0u * 32u;
      for (int h = 0; h < 2; h++)
        for (int r = 0; r < 2; r++) {
          const uint rr = sg_row0 + m0 + 8u * r, kk = dk0 + n0 + 16u * h;
          const bfloat4 v4 = as_type<bfloat4>(*(device const uint2*)(g_w + hc_base + rr * D + kk));
          xa[h * 8 + r * 4 + 0] = v4.x; xa[h * 8 + r * 4 + 1] = v4.y;
          xa[h * 8 + r * 4 + 2] = v4.z; xa[h * 8 + r * 4 + 3] = v4.w;
        }
      for (int hh = 0; hh < 2; hh++)
        for (int qq = 0; qq < 4; qq++) {
          const uint col = m0 + 8u * qq, kk = dk0 + n0 + 16u * hh;
          const float4 sv = *(threadgroup const float4*)(&S_tg[col][kk]);
          wb0[hh * 16 + qq * 4 + 0] = bfloat(sv.x); wb0[hh * 16 + qq * 4 + 1] = bfloat(sv.y);
          wb0[hh * 16 + qq * 4 + 2] = bfloat(sv.z); wb0[hh * 16 + qq * 4 + 3] = bfloat(sv.w);
        }
      DANKATTN_FRAGMENT_RUN(op, xa, wb0, acc, l);
    }
    {
      const uint dk0 = 1u * 32u;
      for (int h = 0; h < 2; h++)
        for (int r = 0; r < 2; r++) {
          const uint rr = sg_row0 + m0 + 8u * r, kk = dk0 + n0 + 16u * h;
          const bfloat4 v4 = as_type<bfloat4>(*(device const uint2*)(g_w + hc_base + rr * D + kk));
          xa[h * 8 + r * 4 + 0] = v4.x; xa[h * 8 + r * 4 + 1] = v4.y;
          xa[h * 8 + r * 4 + 2] = v4.z; xa[h * 8 + r * 4 + 3] = v4.w;
        }
      for (int hh = 0; hh < 2; hh++)
        for (int qq = 0; qq < 4; qq++) {
          const uint col = m0 + 8u * qq, kk = dk0 + n0 + 16u * hh;
          const float4 sv = *(threadgroup const float4*)(&S_tg[col][kk]);
          wb1[hh * 16 + qq * 4 + 0] = bfloat(sv.x); wb1[hh * 16 + qq * 4 + 1] = bfloat(sv.y);
          wb1[hh * 16 + qq * 4 + 2] = bfloat(sv.z); wb1[hh * 16 + qq * 4 + 3] = bfloat(sv.w);
        }
      DANKATTN_FRAGMENT_RUN(op, xa, wb1, acc, l);
    }
    {
      const uint dk0 = 2u * 32u;
      for (int h = 0; h < 2; h++)
        for (int r = 0; r < 2; r++) {
          const uint rr = sg_row0 + m0 + 8u * r, kk = dk0 + n0 + 16u * h;
          const bfloat4 v4 = as_type<bfloat4>(*(device const uint2*)(g_w + hc_base + rr * D + kk));
          xa[h * 8 + r * 4 + 0] = v4.x; xa[h * 8 + r * 4 + 1] = v4.y;
          xa[h * 8 + r * 4 + 2] = v4.z; xa[h * 8 + r * 4 + 3] = v4.w;
        }
      for (int hh = 0; hh < 2; hh++)
        for (int qq = 0; qq < 4; qq++) {
          const uint col = m0 + 8u * qq, kk = dk0 + n0 + 16u * hh;
          const float4 sv = *(threadgroup const float4*)(&S_tg[col][kk]);
          wb2[hh * 16 + qq * 4 + 0] = bfloat(sv.x); wb2[hh * 16 + qq * 4 + 1] = bfloat(sv.y);
          wb2[hh * 16 + qq * 4 + 2] = bfloat(sv.z); wb2[hh * 16 + qq * 4 + 3] = bfloat(sv.w);
        }
      DANKATTN_FRAGMENT_RUN(op, xa, wb2, acc, l);
    }
    {
      const uint dk0 = 3u * 32u;
      for (int h = 0; h < 2; h++)
        for (int r = 0; r < 2; r++) {
          const uint rr = sg_row0 + m0 + 8u * r, kk = dk0 + n0 + 16u * h;
          const bfloat4 v4 = as_type<bfloat4>(*(device const uint2*)(g_w + hc_base + rr * D + kk));
          xa[h * 8 + r * 4 + 0] = v4.x; xa[h * 8 + r * 4 + 1] = v4.y;
          xa[h * 8 + r * 4 + 2] = v4.z; xa[h * 8 + r * 4 + 3] = v4.w;
        }
      for (int hh = 0; hh < 2; hh++)
        for (int qq = 0; qq < 4; qq++) {
          const uint col = m0 + 8u * qq, kk = dk0 + n0 + 16u * hh;
          const float4 sv = *(threadgroup const float4*)(&S_tg[col][kk]);
          wb3[hh * 16 + qq * 4 + 0] = bfloat(sv.x); wb3[hh * 16 + qq * 4 + 1] = bfloat(sv.y);
          wb3[hh * 16 + qq * 4 + 2] = bfloat(sv.z); wb3[hh * 16 + qq * 4 + 3] = bfloat(sv.w);
        }
      DANKATTN_FRAGMENT_RUN(op, xa, wb3, acc, l);
    }

    for (int h = 0; h < 2; h++)
      for (int r = 0; r < 2; r++) {
        const uint rr = sg_row0 + m0 + 8u * r, col0 = n0 + 16u * h;
        const bfloat4 uv4 = (rr < L) ? as_type<bfloat4>(*(device const uint2*)(g_u + hc_base + rr * D + c0 + col0)) : as_type<bfloat4>(uint2(0u));
        U_tg[col0 + 0u][rr] = (rr < L) ? bfloat(float(uv4.x) - acc[h * 8 + r * 4 + 0]) : bfloat(0.0f);
        U_tg[col0 + 1u][rr] = (rr < L) ? bfloat(float(uv4.y) - acc[h * 8 + r * 4 + 1]) : bfloat(0.0f);
        U_tg[col0 + 2u][rr] = (rr < L) ? bfloat(float(uv4.z) - acc[h * 8 + r * 4 + 2]) : bfloat(0.0f);
        U_tg[col0 + 3u][rr] = (rr < L) ? bfloat(float(uv4.w) - acc[h * 8 + r * 4 + 3]) : bfloat(0.0f);
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. O[sg_row0..+16][0..31] = Q_scaled @ S_tg^T + P_intra @ U_tilde
    if (a.mode != 2u) {
      for (int i = 0; i < 16; i++) acc[i] = 0.0f;
        {
          const uint dk0 = 0u * 32u;
          for (int h = 0; h < 2; h++)
            for (int r = 0; r < 2; r++) {
              const uint rr = sg_row0 + m0 + 8u * r, kk = dk0 + n0 + 16u * h;
              const bfloat4 v4 = as_type<bfloat4>(*(device const uint2*)(g_qs + hc_base + rr * D + kk));
              xa[h * 8 + r * 4 + 0] = v4.x; xa[h * 8 + r * 4 + 1] = v4.y;
              xa[h * 8 + r * 4 + 2] = v4.z; xa[h * 8 + r * 4 + 3] = v4.w;
            }
          DANKATTN_FRAGMENT_RUN(op, xa, wb0, acc, l);
        }
        {
          const uint dk0 = 1u * 32u;
          for (int h = 0; h < 2; h++)
            for (int r = 0; r < 2; r++) {
              const uint rr = sg_row0 + m0 + 8u * r, kk = dk0 + n0 + 16u * h;
              const bfloat4 v4 = as_type<bfloat4>(*(device const uint2*)(g_qs + hc_base + rr * D + kk));
              xa[h * 8 + r * 4 + 0] = v4.x; xa[h * 8 + r * 4 + 1] = v4.y;
              xa[h * 8 + r * 4 + 2] = v4.z; xa[h * 8 + r * 4 + 3] = v4.w;
            }
          DANKATTN_FRAGMENT_RUN(op, xa, wb1, acc, l);
        }
        {
          const uint dk0 = 2u * 32u;
          for (int h = 0; h < 2; h++)
            for (int r = 0; r < 2; r++) {
              const uint rr = sg_row0 + m0 + 8u * r, kk = dk0 + n0 + 16u * h;
              const bfloat4 v4 = as_type<bfloat4>(*(device const uint2*)(g_qs + hc_base + rr * D + kk));
              xa[h * 8 + r * 4 + 0] = v4.x; xa[h * 8 + r * 4 + 1] = v4.y;
              xa[h * 8 + r * 4 + 2] = v4.z; xa[h * 8 + r * 4 + 3] = v4.w;
            }
          DANKATTN_FRAGMENT_RUN(op, xa, wb2, acc, l);
        }
        {
          const uint dk0 = 3u * 32u;
          for (int h = 0; h < 2; h++)
            for (int r = 0; r < 2; r++) {
              const uint rr = sg_row0 + m0 + 8u * r, kk = dk0 + n0 + 16u * h;
              const bfloat4 v4 = as_type<bfloat4>(*(device const uint2*)(g_qs + hc_base + rr * D + kk));
              xa[h * 8 + r * 4 + 0] = v4.x; xa[h * 8 + r * 4 + 1] = v4.y;
              xa[h * 8 + r * 4 + 2] = v4.z; xa[h * 8 + r * 4 + 3] = v4.w;
            }
          DANKATTN_FRAGMENT_RUN(op, xa, wb3, acc, l);
        }

      for (int h = 0; h < 2; h++)
        for (int r = 0; r < 2; r++) {
          const uint rr = sg_row0 + m0 + 8u * r, kk = n0 + 16u * h;
          const bfloat4 v4 = as_type<bfloat4>(*(device const uint2*)(g_p + p_base + rr * C + kk));
          xa[h * 8 + r * 4 + 0] = v4.x; xa[h * 8 + r * 4 + 1] = v4.y;
          xa[h * 8 + r * 4 + 2] = v4.z; xa[h * 8 + r * 4 + 3] = v4.w;
        }
      for (int hh = 0; hh < 2; hh++)
        for (int qq = 0; qq < 4; qq++) {
          const uint col = m0 + 8u * qq, kk = n0 + 16u * hh;
          const bfloat4 uv = *(threadgroup const bfloat4*)(&U_tg[col][kk]);
          wb[hh * 16 + qq * 4 + 0] = uv.x; wb[hh * 16 + qq * 4 + 1] = uv.y;
          wb[hh * 16 + qq * 4 + 2] = uv.z; wb[hh * 16 + qq * 4 + 3] = uv.w;
        }
      DANKATTN_FRAGMENT_RUN(op, xa, wb, acc, l);
      for (int h = 0; h < 2; h++)
        for (int r = 0; r < 2; r++) {
          const uint rr = sg_row0 + m0 + 8u * r, col0 = n0 + 16u * h;
          if (rr < L) {
            *(device float4*)(oraw + (size_t(r0 + rr) * a.nv + hv) * D + c0 + col0) = float4(
                acc[h * 8 + r * 4 + 0], acc[h * 8 + r * 4 + 1], acc[h * 8 + r * 4 + 2], acc[h * 8 + r * 4 + 3]);
          }
        }
    }

    // 3. State update: S_tg = exp(G_{L-1}) * S_tg + U_tg @ K_scaled^T
    const float g_dec = g_gc[size_t(hv) * nchunks + ch];
    for (int h = 0; h < 2; h++)
      for (int r = 0; r < 2; r++) {
        const uint col = sg_row0 + m0 + 8u * r, kk = n0 + 16u * h;
        const bfloat4 uv = *(threadgroup const bfloat4*)(&U_tg[col][kk]);
        xa[h * 8 + r * 4 + 0] = uv.x; xa[h * 8 + r * 4 + 1] = uv.y;
        xa[h * 8 + r * 4 + 2] = uv.z; xa[h * 8 + r * 4 + 3] = uv.w;
      }
    for (uint kb = 0u; kb < 4u; kb++) {
      const uint dk0 = kb * 32u;
      for (int i = 0; i < 16; i++) acc[i] = 0.0f;
      for (int hh = 0; hh < 2; hh++)
        for (int qq = 0; qq < 4; qq++) {
          const uint dk = dk0 + m0 + 8u * qq, tok = n0 + 16u * hh;
          const bfloat4 kv4 = as_type<bfloat4>(*(device const uint2*)(g_ks + hc_base + dk * C + tok));
          wb[hh * 16 + qq * 4 + 0] = kv4.x; wb[hh * 16 + qq * 4 + 1] = kv4.y;
          wb[hh * 16 + qq * 4 + 2] = kv4.z; wb[hh * 16 + qq * 4 + 3] = kv4.w;
        }
      DANKATTN_FRAGMENT_RUN(op, xa, wb, acc, l);
      for (int h = 0; h < 2; h++)
        for (int r = 0; r < 2; r++) {
          const uint col = sg_row0 + m0 + 8u * r, dk = dk0 + n0 + 16u * h;
          float4 sv = *(threadgroup const float4*)(&S_tg[col][dk]);
          sv = fma(sv, float4(g_dec), float4(acc[h * 8 + r * 4 + 0], acc[h * 8 + r * 4 + 1], acc[h * 8 + r * 4 + 2], acc[h * 8 + r * 4 + 3]));
          *(threadgroup float4*)(&S_tg[col][dk]) = sv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (a.mode == 1u) return;
  for (uint idx = t; idx < 32u * 32u; idx += 64u) {
    const uint col = idx >> 5, k4 = idx & 31u;
    *(device float4*)(Sh + size_t(c0 + col) * D + k4 * 4u) = *(threadgroup const float4*)(&S_tg[col][k4 * 4u]);
  }
  if (g.y == 0u) {
    const uint CC = 2u * a.nk * a.dk + a.nv * a.dv;
    const uint hk = hv / (a.nv / a.nk);
    const uint chq = hk * a.dk, chk = a.nk * a.dk + hk * a.dk, chv = 2u * a.nk * a.dk + hv * a.dv;
    device const float* hin = convh + a.conv_par * 3u * CC;
    device float* hout = convh + (1u - a.conv_par) * 3u * CC;
    for (uint d = t; d < D; d += 64u) {
      for (uint which = 0u; which < 3u; which++) {
        const uint ch_i = which == 0u ? chq + d : which == 1u ? chk + d : chv + d;
        if (which == 2u || hv % (a.nv / a.nk) == 0u) {
          for (int j = 0; j < 3; j++) {
            const int src = int(a.M) - 3 + j;
            hout[j * CC + ch_i] = src < 0 ? hin[(3 + src) * CC + ch_i] : psum(y, a.split, a.M, a.N, uint(src), ch_i);
          }
        }
      }
    }
  }
}
