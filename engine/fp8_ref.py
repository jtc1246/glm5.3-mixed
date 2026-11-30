# e4m3 (fp8) 的 numpy 参考实现: 与 CUDA __nv_cvt_float_to_fp8(SATFINITE)/cvt_fp8_to_half 语义一致
# 编码 = RNE (code 空间最近偶数, 等价于尾数 LSB ties-even), 溢出/inf 饱和到 ±448, 支持次正规
import numpy as np

def _lut():
    v = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 0xF, b & 7
        if e == 15 and m == 7: val = np.nan
        elif e == 0: val = m / 8 * 2.0 ** -6
        else: val = (1 + m / 8) * 2.0 ** (e - 7)
        v[b] = -val if s else val
    return v

LUT = _lut()
POS = LUT[:127]  # code 0..126 单调递增 (127 是 NaN)

def decode(b):  # uint8 数组 -> f32
    return LUT[np.asarray(b, dtype=np.uint8)]

def encode(x):  # f32 数组 -> uint8 (RNE + satfinite)
    x = np.asarray(x, dtype=np.float32)
    a = np.abs(x)
    idx = np.searchsorted(POS, a)  # POS[idx-1] < a <= POS[idx]
    idx = np.clip(idx, 0, 126)
    lo = np.clip(idx - 1, 0, 126)
    dl, dh = a - POS[lo], POS[idx] - a
    pick_hi = (dh < dl) | ((dh == dl) & (idx % 2 == 0)) | (a > POS[126])
    code = np.where(pick_hi, idx, lo).astype(np.uint8)
    code = np.where(a > 448.0, 126, code).astype(np.uint8)  # satfinite
    code = np.where(a == 0, 0, code).astype(np.uint8)
    return (code | (np.signbit(x).astype(np.uint8) << 7)).astype(np.uint8)

def roundtrip(x):  # f32 -> e4m3 -> f32
    return decode(encode(x))
