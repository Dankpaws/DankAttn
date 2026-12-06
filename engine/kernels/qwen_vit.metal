// qwen_vit: Qwen4 / Qwen3-VL vision tower kernels. Shares hy4_vit's frag packing, LayerNorm,
// bias+residual, erf GELU and bidirectional attention (hd 72); adds what Qwen does differently:
// patch rows in merge-window order, a 48x48 align_corners position grid, 2D axial RoPE on q/k,
// tanh GELU in the block MLP, and a LayerNorm merger over 4 consecutive rows.
#include "hy4_vit.metal"

// Merge-window row -> patch coordinates. Rows run (frame, hm, wm, 2, 2).
static inline uint2 qvit_yx(uint loc, uint w) {
  const uint b = loc >> 2, sub = loc & 3u, wm = w >> 1;
  return uint2((b / wm) * 2u + (sub >> 1), (b % wm) * 2u + (sub & 1u));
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
struct QRopeArgs { uint M, h, w, H, nh, hd; float theta; };
kernel void qvit_qkv_rope(device float* y [[buffer(0)]], device const float* b [[buffer(1)]],
                          constant QRopeArgs& a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const uint x = g.x, row = g.y;
  const uint half_ = a.hd / 2u, npair = a.nh * half_;
  if (row >= a.M || x >= 2u * npair + a.H) return;
  device float* yr = y + size_t(row) * 3u * a.H;
  if (x >= 2u * npair) {
    const uint c = 2u * a.H + (x - 2u * npair);
    yr[c] += b[c];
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
