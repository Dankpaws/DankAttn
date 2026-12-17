// 448 = 1.75 * 2^8. Compare the significand directly to avoid log2
// rounding a value just above an exact block boundary down to that boundary.
static inline float nc_scale(float amax) {
  if (amax == 0.0f) return 1.0f;
  const uint bits = as_type<uint>(amax);
  const int e = int(bits >> 23) - 127 - 8 + int((bits & 0x7fffffu) > 0x600000u);
  return as_type<float>(uint(clamp(e, -24, 15) + 127) << 23);
}

// Round the significand in units of its FP8 ULP. The subnormal bin and
// first normal bin share a 2^-9 step. A rounded 16 carries into the exponent.
static inline uchar nc_e4m3(float x, thread float& rounded) {
  const float a = min(abs(x), 448.0f);
  const int bin = max(int(as_type<uint>(a) >> 23) - 127 + 6, 0);
  const float step = as_type<float>(uint(127 - 9 + bin) << 23);
  const float inv_step = as_type<float>(uint(127 + 9 - bin) << 23);
  const float units = rint(a * inv_step);
  rounded = copysign(units * step, x);
  return uchar((bin * 8 + int(units)) | int((as_type<uint>(x) >> 24) & 128u));
}

static inline bfloat nc_quant_scaled(float v, float scale, thread uchar& code) {
  const float inv_scale = as_type<float>((254u << 23) - as_type<uint>(scale));
  float rounded;
  code = nc_e4m3(v * inv_scale, rounded);
  return bfloat(rounded * scale);
}

static inline bfloat nc_quant_value(float v, thread float& scale, thread uchar& code) {
  scale = nc_scale(simd_max(abs(v)));
  return nc_quant_scaled(v, scale, code);
}
