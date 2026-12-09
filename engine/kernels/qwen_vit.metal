// qwen_vit: Qwen4 / Qwen3-VL vision tower kernels. Shares hy4_vit's frag packing, LayerNorm,
// bias+residual, erf GELU and bidirectional attention (hd 72); adds what Qwen does differently:
// patch rows in merge-window order, a 48x48 align_corners position grid, 2D axial RoPE on q/k,
// tanh GELU in the block MLP, and a LayerNorm merger over 4 consecutive rows.
#include "hy4_vit.metal"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#include "fragment_matmul.metal"

// Merge-window row -> patch coordinates. Rows run (frame, hm, wm, 2, 2).
static inline uint2 qvit_yx(uint loc, uint w) {
  const uint b = loc >> 2, sub = loc & 3u, wm = w >> 1;
  return uint2((b / wm) * 2u + (sub >> 1), (b % wm) * 2u + (sub & 1u));
}

// Still-frame 768-wide patches [M][3 * 256] (c, y, x) -> bf16 frag [Mp][768 * tps] (c, t, y, x),
// duplicating every channel across tps temporal slices on GPU (avoids a 2x CPU copy + upload).
struct QStillFragArgs { uint M, Mp, tps; };
kernel void qvit_to_frag_still(device const bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]],
                               constant QStillFragArgs& a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const uint k = g.x, m = g.y;
  const uint K = 768u * a.tps;
  if (k >= K || m >= a.Mp) return;
  if (m >= a.M) {
    dst[frag_off(m, k, K)] = bfloat(0.0f);
    return;
  }
  const uint c = (k >> 8) / a.tps;
  const uint px = k & 255u;
  dst[frag_off(m, k, K)] = src[size_t(m) * 768u + c * 256u + px];
}

// x[row, c] += patch bias + bilinear(align_corners) interpolation of the side x side learned grid.
struct QPatchPosArgs { uint T, h, w, H, side; };
kernel void qvit_patch_pos(device float* x [[buffer(0)]], device const float* bias [[buffer(1)]],
                           device const bfloat* pos [[buffer(2)]], constant QPatchPosArgs& a [[buffer(3)]],
                           uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, row = g.y;
  const uint N = a.h * a.w;
  if (c >= a.H || row >= a.T * N) return;
  const uint2 yx = qvit_yx(row % N, a.w);
  const float last = float(a.side - 1u);
  // torch.linspace(0, side-1, n): start + i * (end - start) / (n - 1)
  const float sy = a.h > 1 ? float(yx.x) * (last / float(a.h - 1u)) : 0.0f;
  const float sx = a.w > 1 ? float(yx.y) * (last / float(a.w - 1u)) : 0.0f;
  const uint y0 = uint(sy), x0 = uint(sx);
  const uint y1 = min(y0 + 1u, a.side - 1u), x1 = min(x0 + 1u, a.side - 1u);
  const float dy = sy - float(y0), dx = sx - float(x0);
  const float p00 = float(pos[(size_t(y0) * a.side + x0) * a.H + c]);
  const float p01 = float(pos[(size_t(y0) * a.side + x1) * a.H + c]);
  const float p10 = float(pos[(size_t(y1) * a.side + x0) * a.H + c]);
  const float p11 = float(pos[(size_t(y1) * a.side + x1) * a.H + c]);
  const float pe = p00 * ((1.0f - dy) * (1.0f - dx)) + p01 * ((1.0f - dy) * dx) + p10 * (dy * (1.0f - dx)) + p11 * (dy * dx);
  x[size_t(row) * a.H + c] += bias[c] + pe;
}

// qkv[M][3H] (+ bias) -> q, k roped in place with 2D axial RoPE; v gets its bias. After this the
// attention kernel runs with a zero bias. Rotary layout per head (hd = 72, half = 36):
// angle[j] = (j < 18 ? row : col) * theta^(-2 (j mod 18) / 36), dims j and j + 36 share it.
// pk (optional, the tensor-op attention's input): bf16 [3][nh][M][QVIT_HDP], dims hd..QVIT_HDP-1 zero.
constant constexpr uint QVIT_HDP = 96;
struct QRopeArgs { uint M, h, w, H, nh, hd; float theta; uint pack; };
kernel void qvit_qkv_rope(device float* y [[buffer(0)]], device const float* b [[buffer(1)]],
                          constant QRopeArgs& a [[buffer(2)]], device bfloat* pk [[buffer(3)]],
                          uint2 g [[thread_position_in_grid]]) {
  const uint x = g.x, row = g.y;
  const uint half_ = a.hd / 2u, npair = a.nh * half_;
  if (row >= a.M || x >= 2u * npair + a.H) return;
  device float* yr = y + size_t(row) * 3u * a.H;
  auto P = [&](uint which, uint head, uint d) -> device bfloat& {
    return pk[((size_t(which) * a.nh + head) * a.M + row) * QVIT_HDP + d];
  };
  if (x >= 2u * npair) {
    const uint c = x - 2u * npair;
    yr[2u * a.H + c] += b[2u * a.H + c];
    if (a.pack) {
      const uint head = c / a.hd, d = c % a.hd;
      P(2, head, d) = bfloat(yr[2u * a.H + c]);
      if (d < QVIT_HDP - a.hd) P(2, head, a.hd + d) = bfloat(0.0f);
    }
    return;
  }
  const uint which = x / npair, r = x % npair;
  const uint head = r / half_, j = r % half_;
  const uint i0 = which * a.H + head * a.hd + j, i1 = i0 + half_;
  const float v0 = yr[i0] + b[i0], v1 = yr[i1] + b[i1];
  const uint quarter = half_ / 2u;
  const uint2 yx = qvit_yx(row % (a.h * a.w), a.w);
  const float p = float(j < quarter ? yx.x : yx.y);
  const float inv = precise::pow(a.theta, -float(2u * (j % quarter)) / float(half_));
  const float ang = p * inv;
  const float cs = precise::cos(ang), sn = precise::sin(ang);
  yr[i0] = v0 * cs - v1 * sn;
  yr[i1] = v1 * cs + v0 * sn;
  if (a.pack) {
    P(which, head, j) = bfloat(yr[i0]);
    P(which, head, j + half_) = bfloat(yr[i1]);
    if (j < QVIT_HDP - a.hd) P(which, head, a.hd + j) = bfloat(0.0f);
  }
}

// Bidirectional FlashAttention on the M5 tensor units (matmul2d 16x32x32, bf16 operands, f32 softmax
// and accumulators; HF runs this tower's SDPA in bf16). One simdgroup per 16-query tile of one head and
// frame, 4 tiles per threadgroup; head dim 72 zero-padded to 96 (3 k-chunks for Q.K^T, 3 n-chunks for
// P.V). P stays in registers: S's destination layout is P.V's left-operand layout.
struct QAttnArgs { uint T, N, M, H, nh, hd; float scale; };
kernel void qvit_attn_mma(device const bfloat* pk [[buffer(0)]], device bfloat* out_frag [[buffer(1)]],
                          constant QAttnArgs& a [[buffer(2)]], uint3 g [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort l [[thread_index_in_simdgroup]]) {
  const uint frame = g.z, head = g.y, q0 = (g.x * 4u + sg) * 16u;
  if (q0 >= a.N) return;
  const uint base = frame * a.N;
  device const bfloat* Qh = pk + (size_t(0) * a.nh + head) * a.M * QVIT_HDP;
  device const bfloat* Kh = pk + (size_t(1) * a.nh + head) * a.M * QVIT_HDP;
  device const bfloat* Vh = pk + (size_t(2) * a.nh + head) * a.M * QVIT_HDP;
  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
#define LEFT op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>()
  auto qa0 = LEFT; auto qa1 = LEFT; auto qa2 = LEFT; auto xa = LEFT;
#undef LEFT
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
#define DEST op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>()
  auto cs = DEST; auto o0 = DEST; auto o1 = DEST; auto o2 = DEST;
#undef DEST
  for (int i = 0; i < 16; i++) {
    const uint r = q0 + m0 + 8 * ((i >> 2) & 1);
    const uint d = n0 + (i & 3) + 16 * (i >> 3);
    device const bfloat* qr = Qh + size_t(base + min(r, a.N - 1)) * QVIT_HDP;
    const bool ok = r < a.N;
    qa0[i] = ok ? qr[d] : bfloat(0.0f);
    qa1[i] = ok ? qr[32 + d] : bfloat(0.0f);
    qa2[i] = ok ? qr[64 + d] : bfloat(0.0f);
    o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f;
  }
  float m[2] = {-INFINITY, -INFINITY}, lsum[2] = {0.0f, 0.0f};
  for (uint j0 = 0; j0 < a.N; j0 += 32) {
    for (int i = 0; i < 16; i++) cs[i] = 0.0f;
    for (int c = 0; c < 3; c++) {  // right operand: (n = key m0 + 8 qq, k = dim n0 + 16 hh + e)
      for (int qq = 0; qq < 4; qq++) {
        const uint jj = j0 + m0 + 8 * qq;
        device const bfloat* kr = Kh + size_t(base + min(jj, a.N - 1)) * QVIT_HDP + c * 32 + n0;
        for (int hh = 0; hh < 2; hh++) {
          const uint2 w = jj < a.N ? *(device const uint2*)(kr + 16 * hh) : uint2(0);
          const bfloat4 b4 = as_type<bfloat4>(w);
          for (int e = 0; e < 4; e++) wb[hh * 16 + qq * 4 + e] = b4[e];
        }
      }
      if (c == 0) DANKATTN_FRAGMENT_RUN(op, qa0, wb, cs, l); else if (c == 1) DANKATTN_FRAGMENT_RUN(op, qa1, wb, cs, l); else DANKATTN_FRAGMENT_RUN(op, qa2, wb, cs, l);
    }
    float s[16];
    for (int i = 0; i < 16; i++) {
      const uint j = j0 + n0 + (i & 3) + 16 * (i >> 3);
      s[i] = j < a.N ? cs[i] * a.scale : -INFINITY;
    }
    float c[2];
    for (int r = 0; r < 2; r++) {
      float mb = -INFINITY;
      for (int i = 0; i < 16; i++) if (((i >> 2) & 1) == r) mb = max(mb, s[i]);
      mb = max(mb, simd_shuffle_xor(mb, 1));
      mb = max(mb, simd_shuffle_xor(mb, 8));
      const float mn = max(m[r], mb);
      c[r] = m[r] == -INFINITY ? 0.0f : exp(m[r] - mn);
      float bs = 0.0f;
      for (int i = 0; i < 16; i++)
        if (((i >> 2) & 1) == r) { s[i] = (s[i] == -INFINITY) ? 0.0f : exp(s[i] - mn); bs += s[i]; }
      bs += simd_shuffle_xor(bs, 1);
      bs += simd_shuffle_xor(bs, 8);
      lsum[r] = lsum[r] * c[r] + bs;
      m[r] = mn;
    }
    for (int i = 0; i < 16; i++) {
      const float cc = c[(i >> 2) & 1];
      o0[i] *= cc; o1[i] *= cc; o2[i] *= cc;
      xa[i] = bfloat(s[i]);
    }
    for (int nc = 0; nc < 3; nc++) {  // right operand: (n = dim m0 + 8 qq, k = key n0 + 16 hh + e)
      for (int hh = 0; hh < 2; hh++)
        for (int e = 0; e < 4; e++) {
          const uint jj = j0 + n0 + 16 * hh + e;
          device const bfloat* vr = Vh + size_t(base + min(jj, a.N - 1)) * QVIT_HDP + nc * 32 + m0;
          for (int qq = 0; qq < 4; qq++) wb[hh * 16 + qq * 4 + e] = jj < a.N ? vr[8 * qq] : bfloat(0.0f);
        }
      if (nc == 0) DANKATTN_FRAGMENT_RUN(op, xa, wb, o0, l); else if (nc == 1) DANKATTN_FRAGMENT_RUN(op, xa, wb, o1, l); else DANKATTN_FRAGMENT_RUN(op, xa, wb, o2, l);
    }
  }
  const float invL[2] = {1.0f / lsum[0], 1.0f / lsum[1]};
  const uint Mp = (a.M + 15u) / 16u * 16u;
  for (int i = 0; i < 16; i++) {
    const uint r = (i >> 2) & 1, row = q0 + m0 + 8 * r;
    const uint dn = n0 + (i & 3) + 16 * (i >> 3);
    const uint grow = base + row;
    if (row >= a.N) {
      if (frame == a.T - 1u && grow < Mp) {
        out_frag[frag_off(grow, head * a.hd + dn, a.H)] = bfloat(0.0f);
        out_frag[frag_off(grow, head * a.hd + 32 + dn, a.H)] = bfloat(0.0f);
        if (64 + dn < a.hd) out_frag[frag_off(grow, head * a.hd + 64 + dn, a.H)] = bfloat(0.0f);
      }
      continue;
    }
    out_frag[frag_off(grow, head * a.hd + dn, a.H)] = bfloat(o0[i] * invL[r]);
    out_frag[frag_off(grow, head * a.hd + 32 + dn, a.H)] = bfloat(o1[i] * invL[r]);
    if (64 + dn < a.hd) out_frag[frag_off(grow, head * a.hd + 64 + dn, a.H)] = bfloat(o2[i] * invL[r]);
  }
}

// Bias + tanh GELU (gelu_pytorch_tanh) to bf16 frag [Mp][Npad], zeroing c >= Nreal and m >= M.
kernel void qvit_bias_gelu_tanh_frag(device const float* y [[buffer(0)]], device const float* b [[buffer(1)]],
                                     device bfloat* dst [[buffer(2)]], constant GeluFragArgs& a [[buffer(3)]],
                                     uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, m = g.y;
  if (c >= a.Npad || m >= a.Mp) return;
  if (m >= a.M || c >= a.Nreal) {
    dst[frag_off(m, c, a.Npad)] = bfloat(0.0f);
    return;
  }
  const float v = y[size_t(m) * a.Npad + c] + b[c];
  const float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  dst[frag_off(m, c, a.Npad)] = bfloat(0.5f * v * (1.0f + precise::tanh(u)));
}

// Merger LayerNorm: patch row m -> merged row m / 4, channels (m % 4) * H + c, bf16 frag [Mp_merge][4H].
// Threadgroups past M zero the merged tail rows.
struct QMergeLnArgs { uint M, Mp_merge, H; float eps; };
kernel void qvit_merge_ln_frag(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                               device const float* bb [[buffer(2)]], device bfloat* dst [[buffer(3)]],
                               constant QMergeLnArgs& a [[buffer(4)]], uint m [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
  const uint K4 = 4u * a.H;
  if (m >= a.M) {
    const uint mo = a.M / 4u + (m - a.M);
    if (mo < a.Mp_merge)
      for (uint k = tid; k < K4; k += ntg) dst[frag_off(mo, k, K4)] = bfloat(0.0f);
    return;
  }
  threadgroup float sh[32];
  device const float* xr = x + size_t(m) * a.H;
  float s = 0.0f;
  for (uint c = tid; c < a.H; c += ntg) s += xr[c];
  const float mean = tg_sum(s, sh, tid, ntg) / float(a.H);
  float var = 0.0f;
  for (uint c = tid; c < a.H; c += ntg) {
    const float d = xr[c] - mean;
    var = fma(d, d, var);
  }
  const float inv = rsqrt(tg_sum(var, sh, tid, ntg) / float(a.H) + a.eps);
  const uint mo = m >> 2, k0 = (m & 3u) * a.H;
  for (uint c = tid; c < a.H; c += ntg) dst[frag_off(mo, k0 + c, K4)] = bfloat((xr[c] - mean) * inv * w[c] + bb[c]);
}

// out[m, c] = y[m, c] + b[c]
struct QBiasOutArgs { uint M, N; };
kernel void qvit_bias_out(device const float* y [[buffer(0)]], device const float* b [[buffer(1)]],
                          device float* out [[buffer(2)]], constant QBiasOutArgs& a [[buffer(3)]],
                          uint2 g [[thread_position_in_grid]]) {
  const uint c = g.x, m = g.y;
  if (c >= a.N || m >= a.M) return;
  out[size_t(m) * a.N + c] = y[size_t(m) * a.N + c] + b[c];
}
