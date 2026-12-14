//! IEEE-754 f16 conversion and ggml tensor block decoding / matvec (F32, F16, Q4_0, Q8_0).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            other => Err(format!("unsupported ggml tensor type id {other}")),
        }
    }

    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q4_0 | Self::Q8_0 => 32,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q4_0 => "q4_0",
            Self::Q8_0 => "q8_0",
        }
    }

    pub fn row_bytes(self, cols: usize) -> Result<usize, String> {
        let be = self.block_elems();
        if !cols.is_multiple_of(be) {
            return Err(format!(
                "tensor row length {cols} is not divisible by {} block size {be}",
                self.name()
            ));
        }
        (cols / be)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| format!("row byte size overflow for cols={cols}"))
    }
}

/// Exact IEEE-754 binary16 -> binary32 conversion.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: normalize mantissa
        let shift = mant.leading_zeros() - 21; // mant fits in 10 bits -> leading_zeros in 22..=31
        let m = (mant << shift) & 0x03FF;
        let e = 127 - 15 + 1 - shift;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 0x1F {
        // Inf or NaN
        let nan_mant = if mant != 0 {
            0x0040_0000 | (mant << 13)
        } else {
            0
        };
        return f32::from_bits(sign | 0x7F80_0000 | nan_mant);
    }

    let e32 = ((exp as u32) + (127 - 15)) << 23;
    f32::from_bits(sign | e32 | (mant << 13))
}

/// IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even, for tests).
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant != 0 {
            return sign | 0x7E00 | ((mant >> 13) as u16 & 0x01FF);
        }
        return sign | 0x7C00;
    }

    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1F {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - half_exp);
        return sign | (m as u16);
    }
    let rounded = mant + 0x0000_1000;
    if rounded >= 0x0080_0000 {
        let new_exp = half_exp + 1;
        if new_exp >= 0x1F {
            return sign | 0x7C00;
        }
        return sign | ((new_exp as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | ((rounded >> 13) as u16)
}

pub fn read_row_f32(
    gtype: GgmlType,
    data: &[u8],
    row: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if out.len() != cols {
        return Err(format!(
            "read_row_f32 output slice length {} != cols {cols}",
            out.len()
        ));
    }
    let rbytes = gtype.row_bytes(cols)?;
    let start = row
        .checked_mul(rbytes)
        .ok_or_else(|| "row byte offset overflow".to_string())?;
    let end = start
        .checked_add(rbytes)
        .ok_or_else(|| "row byte end overflow".to_string())?;
    let src = data.get(start..end).ok_or_else(|| {
        format!(
            "row {row} slice [{start}..{end}] out of bounds ({})",
            data.len()
        )
    })?;

    dequantize_row_slice(gtype, src, out);
    Ok(())
}

#[inline]
pub fn dequantize_row_slice(gtype: GgmlType, src: &[u8], out: &mut [f32]) {
    match gtype {
        GgmlType::F32 => {
            for (dst, chunk) in out.iter_mut().zip(src.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*chunk);
            }
        }
        GgmlType::F16 => {
            for (dst, chunk) in out.iter_mut().zip(src.as_chunks::<2>().0) {
                *dst = f16_to_f32(u16::from_le_bytes(*chunk));
            }
        }
        GgmlType::Q8_0 => {
            let (out_blks, _) = out.as_chunks_mut::<32>();
            let (src_blks, _) = src.as_chunks::<34>();
            for (dst_blk, blk) in out_blks.iter_mut().zip(src_blks.iter()) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..34];
                for (dst, &q) in dst_blk.iter_mut().zip(qs.iter()) {
                    *dst = (q as i8 as f32) * d;
                }
            }
        }
        GgmlType::Q4_0 => {
            let (out_blks, _) = out.as_chunks_mut::<32>();
            let (src_blks, _) = src.as_chunks::<18>();
            for (dst_blk, blk) in out_blks.iter_mut().zip(src_blks.iter()) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                for (j, &b) in qs.iter().enumerate() {
                    dst_blk[j] = (((b & 0x0F) as i32) - 8) as f32 * d;
                    dst_blk[j + 16] = (((b >> 4) as i32) - 8) as f32 * d;
                }
            }
        }
    }
}

#[inline]
pub fn dot_row_scalar(gtype: GgmlType, row_bytes: &[u8], x: &[f32]) -> f32 {
    match gtype {
        GgmlType::F32 => {
            let mut s0 = 0.0_f32;
            let mut s1 = 0.0_f32;
            let mut s2 = 0.0_f32;
            let mut s3 = 0.0_f32;
            let (c_chunks, c_rem) = row_bytes.as_chunks::<16>();
            let (x_chunks, x_rem) = x.as_chunks::<4>();
            for (wc, xc) in c_chunks.iter().zip(x_chunks.iter()) {
                s0 += f32::from_le_bytes([wc[0], wc[1], wc[2], wc[3]]) * xc[0];
                s1 += f32::from_le_bytes([wc[4], wc[5], wc[6], wc[7]]) * xc[1];
                s2 += f32::from_le_bytes([wc[8], wc[9], wc[10], wc[11]]) * xc[2];
                s3 += f32::from_le_bytes([wc[12], wc[13], wc[14], wc[15]]) * xc[3];
            }
            let mut sum = (s0 + s1) + (s2 + s3);
            for (wc, &xv) in c_rem.as_chunks::<4>().0.iter().zip(x_rem.iter()) {
                sum += f32::from_le_bytes(*wc) * xv;
            }
            sum
        }
        GgmlType::F16 => {
            let mut s0 = 0.0_f32;
            let mut s1 = 0.0_f32;
            let mut s2 = 0.0_f32;
            let mut s3 = 0.0_f32;
            let (c_chunks, c_rem) = row_bytes.as_chunks::<8>();
            let (x_chunks, x_rem) = x.as_chunks::<4>();
            for (wc, xc) in c_chunks.iter().zip(x_chunks.iter()) {
                s0 += f16_to_f32(u16::from_le_bytes([wc[0], wc[1]])) * xc[0];
                s1 += f16_to_f32(u16::from_le_bytes([wc[2], wc[3]])) * xc[1];
                s2 += f16_to_f32(u16::from_le_bytes([wc[4], wc[5]])) * xc[2];
                s3 += f16_to_f32(u16::from_le_bytes([wc[6], wc[7]])) * xc[3];
            }
            let mut sum = (s0 + s1) + (s2 + s3);
            for (wc, &xv) in c_rem.as_chunks::<2>().0.iter().zip(x_rem.iter()) {
                sum += f16_to_f32(u16::from_le_bytes(*wc)) * xv;
            }
            sum
        }
        GgmlType::Q8_0 => {
            let mut sum = 0.0_f32;
            let (w_blks, _) = row_bytes.as_chunks::<34>();
            let (x_blks, _) = x.as_chunks::<32>();
            for (blk, x_blk) in w_blks.iter().zip(x_blks.iter()) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..34];
                let mut bsum = 0.0_f32;
                for j in 0..32 {
                    bsum += (qs[j] as i8 as f32) * x_blk[j];
                }
                sum += d * bsum;
            }
            sum
        }
        GgmlType::Q4_0 => {
            let mut sum = 0.0_f32;
            let (w_blks, _) = row_bytes.as_chunks::<18>();
            let (x_blks, _) = x.as_chunks::<32>();
            for (blk, x_blk) in w_blks.iter().zip(x_blks.iter()) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                let mut bsum = 0.0_f32;
                for (j, &b) in qs.iter().enumerate() {
                    let v0 = (((b & 0x0F) as i32) - 8) as f32;
                    let v1 = (((b >> 4) as i32) - 8) as f32;
                    bsum += v0 * x_blk[j] + v1 * x_blk[j + 16];
                }
                sum += d * bsum;
            }
            sum
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod simd_x86 {
    use super::f16_to_f32;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_bytes(row_bytes: &[u8], x: &[f32]) -> f32 {
        let n = x.len().min(row_bytes.len() / 4);
        let mut acc = _mm256_setzero_ps();
        let mut i = 0_usize;
        let w_ptr = row_bytes.as_ptr();
        let x_ptr = x.as_ptr();
        while i + 8 <= n {
            let wv = _mm256_loadu_ps(w_ptr.add(i * 4).cast::<f32>());
            let xv = _mm256_loadu_ps(x_ptr.add(i));
            acc = _mm256_fmadd_ps(wv, xv, acc);
            i += 8;
        }
        let mut sum = hsum256_ps(acc);
        while i < n {
            let b = row_bytes.as_ptr().add(i * 4);
            let wv = f32::from_le_bytes([*b, *b.add(1), *b.add(2), *b.add(3)]);
            sum += wv * *x_ptr.add(i);
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_slice(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut acc = _mm256_setzero_ps();
        let mut i = 0_usize;
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        while i + 8 <= n {
            let av = _mm256_loadu_ps(ap.add(i));
            let bv = _mm256_loadu_ps(bp.add(i));
            acc = _mm256_fmadd_ps(av, bv, acc);
            i += 8;
        }
        let mut sum = hsum256_ps(acc);
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy_f32_slice(dst: &mut [f32], src: &[f32], scale: f32) {
        let n = dst.len().min(src.len());
        let sv = _mm256_set1_ps(scale);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let mut i = 0_usize;
        while i + 8 <= n {
            let dv = _mm256_loadu_ps(dp.add(i));
            let xv = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(sv, xv, dv));
            i += 8;
        }
        while i < n {
            *dp.add(i) += scale * *sp.add(i);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q8_0(row_bytes: &[u8], x: &[f32]) -> f32 {
        let (w_blks, _) = row_bytes.as_chunks::<34>();
        let (x_blks, _) = x.as_chunks::<32>();
        let mut total = _mm256_setzero_ps();
        for (blk, x_blk) in w_blks.iter().zip(x_blks.iter()) {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = blk.as_ptr().add(2);
            let xp = x_blk.as_ptr();

            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs.cast())));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs.add(8).cast())));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs.add(16).cast())));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs.add(24).cast())));

            let mut bacc = _mm256_mul_ps(q0, _mm256_loadu_ps(xp));
            bacc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xp.add(8)), bacc);
            bacc = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xp.add(16)), bacc);
            bacc = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xp.add(24)), bacc);

            total = _mm256_fmadd_ps(_mm256_set1_ps(d), bacc, total);
        }
        hsum256_ps(total)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f16_bytes(row_bytes: &[u8], x: &[f32]) -> f32 {
        let n = x.len().min(row_bytes.len() / 2);
        let mut acc = _mm256_setzero_ps();
        let mut i = 0_usize;
        let wp = row_bytes.as_ptr();
        let xp = x.as_ptr();
        while i + 8 <= n {
            let h8 = _mm_loadu_si128(wp.add(i * 2).cast::<__m128i>());
            let wv = _mm256_cvtph_ps(h8);
            let xv = _mm256_loadu_ps(xp.add(i));
            acc = _mm256_fmadd_ps(wv, xv, acc);
            i += 8;
        }
        let mut sum = hsum256_ps(acc);
        while i < n {
            let b = wp.add(i * 2);
            let wv = f16_to_f32(u16::from_le_bytes([*b, *b.add(1)]));
            sum += wv * *xp.add(i);
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q4_0(row_bytes: &[u8], x: &[f32]) -> f32 {
        let (w_blks, _) = row_bytes.as_chunks::<18>();
        let (x_blks, _) = x.as_chunks::<32>();
        let mask = _mm_set1_epi8(0x0F);
        let eight = _mm_set1_epi8(8);
        let mut total = _mm256_setzero_ps();

        for (blk, x_blk) in w_blks.iter().zip(x_blks.iter()) {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let raw = _mm_loadu_si128(blk.as_ptr().add(2).cast::<__m128i>());
            let lo16 = _mm_sub_epi8(_mm_and_si128(raw, mask), eight);
            let hi16 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask), eight);

            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo16)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi16)));

            let xp = x_blk.as_ptr();
            let mut bacc = _mm256_mul_ps(q0, _mm256_loadu_ps(xp));
            bacc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xp.add(8)), bacc);
            bacc = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xp.add(16)), bacc);
            bacc = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xp.add(24)), bacc);

            total = _mm256_fmadd_ps(_mm256_set1_ps(d), bacc, total);
        }
        hsum256_ps(total)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matvec_f32_rows(data: &[u8], rbytes: usize, x: &[f32], out: &mut [f32]) {
        let rows = out.len();
        let n = x.len();
        let xp = x.as_ptr();
        let mut r = 0_usize;
        while r + 2 <= rows {
            let w0 = data.as_ptr().add(r * rbytes);
            let w1 = data.as_ptr().add((r + 1) * rbytes);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut i = 0_usize;
            while i + 8 <= n {
                let xv = _mm256_loadu_ps(xp.add(i));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0.add(i * 4).cast::<f32>()), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1.add(i * 4).cast::<f32>()), xv, a1);
                i += 8;
            }
            let mut s0 = hsum256_ps(a0);
            let mut s1 = hsum256_ps(a1);
            while i < n {
                let xv = *xp.add(i);
                let b0 = w0.add(i * 4);
                let b1 = w1.add(i * 4);
                s0 += f32::from_le_bytes([*b0, *b0.add(1), *b0.add(2), *b0.add(3)]) * xv;
                s1 += f32::from_le_bytes([*b1, *b1.add(1), *b1.add(2), *b1.add(3)]) * xv;
                i += 1;
            }
            out[r] = s0;
            out[r + 1] = s1;
            r += 2;
        }
        if r < rows {
            out[r] = dot_f32_bytes(&data[r * rbytes..(r + 1) * rbytes], x);
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn matvec_f16_rows(data: &[u8], rbytes: usize, x: &[f32], out: &mut [f32]) {
        let rows = out.len();
        let n = x.len();
        let xp = x.as_ptr();
        let mut r = 0_usize;
        while r + 2 <= rows {
            let w0 = data.as_ptr().add(r * rbytes);
            let w1 = data.as_ptr().add((r + 1) * rbytes);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut i = 0_usize;
            while i + 8 <= n {
                let xv = _mm256_loadu_ps(xp.add(i));
                let v0 = _mm256_cvtph_ps(_mm_loadu_si128(w0.add(i * 2).cast::<__m128i>()));
                let v1 = _mm256_cvtph_ps(_mm_loadu_si128(w1.add(i * 2).cast::<__m128i>()));
                a0 = _mm256_fmadd_ps(v0, xv, a0);
                a1 = _mm256_fmadd_ps(v1, xv, a1);
                i += 8;
            }
            let mut s0 = hsum256_ps(a0);
            let mut s1 = hsum256_ps(a1);
            while i < n {
                let xv = *xp.add(i);
                let b0 = w0.add(i * 2);
                let b1 = w1.add(i * 2);
                s0 += f16_to_f32(u16::from_le_bytes([*b0, *b0.add(1)])) * xv;
                s1 += f16_to_f32(u16::from_le_bytes([*b1, *b1.add(1)])) * xv;
                i += 1;
            }
            out[r] = s0;
            out[r + 1] = s1;
            r += 2;
        }
        if r < rows {
            out[r] = dot_f16_bytes(&data[r * rbytes..(r + 1) * rbytes], x);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matvec_q8_0_rows(data: &[u8], rbytes: usize, x: &[f32], out: &mut [f32]) {
        let rows = out.len();
        let (x_blks, _) = x.as_chunks::<32>();
        let mut r = 0_usize;
        while r + 2 <= rows {
            let (w0_blks, _) = data[r * rbytes..(r + 1) * rbytes].as_chunks::<34>();
            let (w1_blks, _) = data[(r + 1) * rbytes..(r + 2) * rbytes].as_chunks::<34>();
            let mut t0 = _mm256_setzero_ps();
            let mut t1 = _mm256_setzero_ps();
            for ((b0, b1), x_blk) in w0_blks.iter().zip(w1_blks.iter()).zip(x_blks.iter()) {
                let xp = x_blk.as_ptr();
                let x0 = _mm256_loadu_ps(xp);
                let x1 = _mm256_loadu_ps(xp.add(8));
                let x2 = _mm256_loadu_ps(xp.add(16));
                let x3 = _mm256_loadu_ps(xp.add(24));

                let d0 = f16_to_f32(u16::from_le_bytes([b0[0], b0[1]]));
                let qs0 = b0.as_ptr().add(2);
                let mut acc0 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs0.cast()))),
                    x0,
                );
                acc0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs0.add(8).cast()))),
                    x1,
                    acc0,
                );
                acc0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs0.add(16).cast()))),
                    x2,
                    acc0,
                );
                acc0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs0.add(24).cast()))),
                    x3,
                    acc0,
                );
                t0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), acc0, t0);

                let d1 = f16_to_f32(u16::from_le_bytes([b1[0], b1[1]]));
                let qs1 = b1.as_ptr().add(2);
                let mut acc1 = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs1.cast()))),
                    x0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs1.add(8).cast()))),
                    x1,
                    acc1,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs1.add(16).cast()))),
                    x2,
                    acc1,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs1.add(24).cast()))),
                    x3,
                    acc1,
                );
                t1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), acc1, t1);
            }
            out[r] = hsum256_ps(t0);
            out[r + 1] = hsum256_ps(t1);
            r += 2;
        }
        if r < rows {
            out[r] = dot_q8_0(&data[r * rbytes..(r + 1) * rbytes], x);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn matvec_q4_0_rows(data: &[u8], rbytes: usize, x: &[f32], out: &mut [f32]) {
        let rows = out.len();
        let (x_blks, _) = x.as_chunks::<32>();
        let mask = _mm_set1_epi8(0x0F);
        let eight = _mm_set1_epi8(8);
        let mut r = 0_usize;
        while r + 2 <= rows {
            let (w0_blks, _) = data[r * rbytes..(r + 1) * rbytes].as_chunks::<18>();
            let (w1_blks, _) = data[(r + 1) * rbytes..(r + 2) * rbytes].as_chunks::<18>();
            let mut t0 = _mm256_setzero_ps();
            let mut t1 = _mm256_setzero_ps();
            for ((b0, b1), x_blk) in w0_blks.iter().zip(w1_blks.iter()).zip(x_blks.iter()) {
                let xp = x_blk.as_ptr();
                let x0 = _mm256_loadu_ps(xp);
                let x1 = _mm256_loadu_ps(xp.add(8));
                let x2 = _mm256_loadu_ps(xp.add(16));
                let x3 = _mm256_loadu_ps(xp.add(24));

                let d0 = f16_to_f32(u16::from_le_bytes([b0[0], b0[1]]));
                let raw0 = _mm_loadu_si128(b0.as_ptr().add(2).cast::<__m128i>());
                let lo0 = _mm_sub_epi8(_mm_and_si128(raw0, mask), eight);
                let hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw0), mask), eight);
                let mut acc0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), x0);
                acc0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo0))),
                    x1,
                    acc0,
                );
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), x2, acc0);
                acc0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi0))),
                    x3,
                    acc0,
                );
                t0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), acc0, t0);

                let d1 = f16_to_f32(u16::from_le_bytes([b1[0], b1[1]]));
                let raw1 = _mm_loadu_si128(b1.as_ptr().add(2).cast::<__m128i>());
                let lo1 = _mm_sub_epi8(_mm_and_si128(raw1, mask), eight);
                let hi1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw1), mask), eight);
                let mut acc1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)), x0);
                acc1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo1))),
                    x1,
                    acc1,
                );
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)), x2, acc1);
                acc1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi1))),
                    x3,
                    acc1,
                );
                t1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), acc1, t1);
            }
            out[r] = hsum256_ps(t0);
            out[r + 1] = hsum256_ps(t1);
            r += 2;
        }
        if r < rows {
            out[r] = dot_q4_0(&data[r * rbytes..(r + 1) * rbytes], x);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod simd_neon {
    use super::f16_to_f32;
    use std::arch::aarch64::*;

    #[inline]
    unsafe fn fma_i8x16(q: int8x16_t, xp: *const f32, mut acc: float32x4_t) -> float32x4_t {
        let lo16 = vmovl_s8(vget_low_s8(q));
        let hi16 = vmovl_s8(vget_high_s8(q));
        let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
        let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
        let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
        let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
        acc = vfmaq_f32(acc, f0, vld1q_f32(xp));
        acc = vfmaq_f32(acc, f1, vld1q_f32(xp.add(4)));
        acc = vfmaq_f32(acc, f2, vld1q_f32(xp.add(8)));
        vfmaq_f32(acc, f3, vld1q_f32(xp.add(12)))
    }

    #[inline]
    unsafe fn fma_i8x16_regs(
        q: int8x16_t,
        x0: float32x4_t,
        x1: float32x4_t,
        x2: float32x4_t,
        x3: float32x4_t,
        mut acc: float32x4_t,
    ) -> float32x4_t {
        let lo16 = vmovl_s8(vget_low_s8(q));
        let hi16 = vmovl_s8(vget_high_s8(q));
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), x0);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), x1);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), x2);
        vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), x3)
    }

    pub unsafe fn axpy_f32_slice(dst: &mut [f32], src: &[f32], scale: f32) {
        let n = dst.len().min(src.len());
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let mut i = 0_usize;
        while i + 4 <= n {
            let dv = vld1q_f32(dp.add(i));
            let xv = vld1q_f32(sp.add(i));
            vst1q_f32(dp.add(i), vfmaq_n_f32(dv, xv, scale));
            i += 4;
        }
        while i < n {
            *dp.add(i) += scale * *sp.add(i);
            i += 1;
        }
    }

    pub unsafe fn dot_f32_bytes(row_bytes: &[u8], x: &[f32]) -> f32 {
        let n = x.len().min(row_bytes.len() / 4);
        let mut acc = vdupq_n_f32(0.0);
        let mut i = 0_usize;
        let wp = row_bytes.as_ptr();
        let xp = x.as_ptr();
        while i + 4 <= n {
            let wv = vld1q_f32(wp.add(i * 4).cast::<f32>());
            let xv = vld1q_f32(xp.add(i));
            acc = vfmaq_f32(acc, wv, xv);
            i += 4;
        }
        let mut sum = vaddvq_f32(acc);
        while i < n {
            let b = wp.add(i * 4);
            let wv = f32::from_le_bytes([*b, *b.add(1), *b.add(2), *b.add(3)]);
            sum += wv * *xp.add(i);
            i += 1;
        }
        sum
    }

    pub unsafe fn dot_f32_slice(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut acc = vdupq_n_f32(0.0);
        let mut i = 0_usize;
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        while i + 4 <= n {
            acc = vfmaq_f32(acc, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(acc);
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }

    pub unsafe fn dot_q8_0(row_bytes: &[u8], x: &[f32]) -> f32 {
        let (w_blks, _) = row_bytes.as_chunks::<34>();
        let (x_blks, _) = x.as_chunks::<32>();
        let mut total = vdupq_n_f32(0.0);
        for (blk, x_blk) in w_blks.iter().zip(x_blks.iter()) {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = blk.as_ptr().add(2).cast::<i8>();
            let xp = x_blk.as_ptr();
            let b0 = fma_i8x16(vld1q_s8(qs), xp, vdupq_n_f32(0.0));
            let b1 = fma_i8x16(vld1q_s8(qs.add(16)), xp.add(16), b0);
            total = vfmaq_f32(total, vdupq_n_f32(d), b1);
        }
        vaddvq_f32(total)
    }

    pub unsafe fn dot_q4_0(row_bytes: &[u8], x: &[f32]) -> f32 {
        let (w_blks, _) = row_bytes.as_chunks::<18>();
        let (x_blks, _) = x.as_chunks::<32>();
        let mask = vdupq_n_u8(0x0F);
        let eight = vdupq_n_s8(8);
        let mut total = vdupq_n_f32(0.0);
        for (blk, x_blk) in w_blks.iter().zip(x_blks.iter()) {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let raw = vld1q_u8(blk.as_ptr().add(2));
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), eight);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);
            let xp = x_blk.as_ptr();
            let b0 = fma_i8x16(lo, xp, vdupq_n_f32(0.0));
            let b1 = fma_i8x16(hi, xp.add(16), b0);
            total = vfmaq_f32(total, vdupq_n_f32(d), b1);
        }
        vaddvq_f32(total)
    }

    pub unsafe fn matvec_f32_rows(data: &[u8], rbytes: usize, x: &[f32], out: &mut [f32]) {
        let rows = out.len();
        let n = x.len();
        let xp = x.as_ptr();
        let mut r = 0_usize;
        while r + 2 <= rows {
            let w0 = data.as_ptr().add(r * rbytes);
            let w1 = data.as_ptr().add((r + 1) * rbytes);
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut i = 0_usize;
            while i + 4 <= n {
                let xv = vld1q_f32(xp.add(i));
                a0 = vfmaq_f32(a0, vld1q_f32(w0.add(i * 4).cast::<f32>()), xv);
                a1 = vfmaq_f32(a1, vld1q_f32(w1.add(i * 4).cast::<f32>()), xv);
                i += 4;
            }
            let mut s0 = vaddvq_f32(a0);
            let mut s1 = vaddvq_f32(a1);
            while i < n {
                let xv = *xp.add(i);
                let b0 = w0.add(i * 4);
                let b1 = w1.add(i * 4);
                s0 += f32::from_le_bytes([*b0, *b0.add(1), *b0.add(2), *b0.add(3)]) * xv;
                s1 += f32::from_le_bytes([*b1, *b1.add(1), *b1.add(2), *b1.add(3)]) * xv;
                i += 1;
            }
            out[r] = s0;
            out[r + 1] = s1;
            r += 2;
        }
        if r < rows {
            out[r] = dot_f32_bytes(&data[r * rbytes..(r + 1) * rbytes], x);
        }
    }

    pub unsafe fn matvec_q8_0_rows(data: &[u8], rbytes: usize, x: &[f32], out: &mut [f32]) {
        let rows = out.len();
        let (x_blks, _) = x.as_chunks::<32>();
        let mut r = 0_usize;
        while r + 2 <= rows {
            let (w0_blks, _) = data[r * rbytes..(r + 1) * rbytes].as_chunks::<34>();
            let (w1_blks, _) = data[(r + 1) * rbytes..(r + 2) * rbytes].as_chunks::<34>();
            let mut t0 = vdupq_n_f32(0.0);
            let mut t1 = vdupq_n_f32(0.0);
            for ((b0, b1), x_blk) in w0_blks.iter().zip(w1_blks.iter()).zip(x_blks.iter()) {
                let xp = x_blk.as_ptr();
                let x0 = vld1q_f32(xp);
                let x1 = vld1q_f32(xp.add(4));
                let x2 = vld1q_f32(xp.add(8));
                let x3 = vld1q_f32(xp.add(12));
                let x4 = vld1q_f32(xp.add(16));
                let x5 = vld1q_f32(xp.add(20));
                let x6 = vld1q_f32(xp.add(24));
                let x7 = vld1q_f32(xp.add(28));

                let d0 = f16_to_f32(u16::from_le_bytes([b0[0], b0[1]]));
                let qs0 = b0.as_ptr().add(2).cast::<i8>();
                let a0 = fma_i8x16_regs(vld1q_s8(qs0), x0, x1, x2, x3, vdupq_n_f32(0.0));
                let a0 = fma_i8x16_regs(vld1q_s8(qs0.add(16)), x4, x5, x6, x7, a0);
                t0 = vfmaq_n_f32(t0, a0, d0);

                let d1 = f16_to_f32(u16::from_le_bytes([b1[0], b1[1]]));
                let qs1 = b1.as_ptr().add(2).cast::<i8>();
                let a1 = fma_i8x16_regs(vld1q_s8(qs1), x0, x1, x2, x3, vdupq_n_f32(0.0));
                let a1 = fma_i8x16_regs(vld1q_s8(qs1.add(16)), x4, x5, x6, x7, a1);
                t1 = vfmaq_n_f32(t1, a1, d1);
            }
            out[r] = vaddvq_f32(t0);
            out[r + 1] = vaddvq_f32(t1);
            r += 2;
        }
        if r < rows {
            out[r] = dot_q8_0(&data[r * rbytes..(r + 1) * rbytes], x);
        }
    }

    pub unsafe fn matvec_q4_0_rows(data: &[u8], rbytes: usize, x: &[f32], out: &mut [f32]) {
        let rows = out.len();
        let (x_blks, _) = x.as_chunks::<32>();
        let mask = vdupq_n_u8(0x0F);
        let eight = vdupq_n_s8(8);
        let mut r = 0_usize;
        while r + 2 <= rows {
            let (w0_blks, _) = data[r * rbytes..(r + 1) * rbytes].as_chunks::<18>();
            let (w1_blks, _) = data[(r + 1) * rbytes..(r + 2) * rbytes].as_chunks::<18>();
            let mut t0 = vdupq_n_f32(0.0);
            let mut t1 = vdupq_n_f32(0.0);
            for ((b0, b1), x_blk) in w0_blks.iter().zip(w1_blks.iter()).zip(x_blks.iter()) {
                let xp = x_blk.as_ptr();
                let x0 = vld1q_f32(xp);
                let x1 = vld1q_f32(xp.add(4));
                let x2 = vld1q_f32(xp.add(8));
                let x3 = vld1q_f32(xp.add(12));
                let x4 = vld1q_f32(xp.add(16));
                let x5 = vld1q_f32(xp.add(20));
                let x6 = vld1q_f32(xp.add(24));
                let x7 = vld1q_f32(xp.add(28));

                let d0 = f16_to_f32(u16::from_le_bytes([b0[0], b0[1]]));
                let raw0 = vld1q_u8(b0.as_ptr().add(2));
                let lo0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw0, mask)), eight);
                let hi0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw0)), eight);
                let a0 = fma_i8x16_regs(lo0, x0, x1, x2, x3, vdupq_n_f32(0.0));
                let a0 = fma_i8x16_regs(hi0, x4, x5, x6, x7, a0);
                t0 = vfmaq_n_f32(t0, a0, d0);

                let d1 = f16_to_f32(u16::from_le_bytes([b1[0], b1[1]]));
                let raw1 = vld1q_u8(b1.as_ptr().add(2));
                let lo1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw1, mask)), eight);
                let hi1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw1)), eight);
                let a1 = fma_i8x16_regs(lo1, x0, x1, x2, x3, vdupq_n_f32(0.0));
                let a1 = fma_i8x16_regs(hi1, x4, x5, x6, x7, a1);
                t1 = vfmaq_n_f32(t1, a1, d1);
            }
            out[r] = vaddvq_f32(t0);
            out[r + 1] = vaddvq_f32(t1);
            r += 2;
        }
        if r < rows {
            out[r] = dot_q4_0(&data[r * rbytes..(r + 1) * rbytes], x);
        }
    }
}

pub fn simd_backend_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            if std::arch::is_x86_feature_detected!("f16c") {
                return "avx2+fma+f16c";
            }
            return "avx2+fma";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return "neon";
    }
    #[allow(unreachable_code)]
    "scalar"
}

#[inline]
pub fn axpy_f32_slice(dst: &mut [f32], src: &[f32], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU feature check above guarantees AVX2 + FMA support.
            unsafe { simd_x86::axpy_f32_slice(dst, src, scale) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 targets.
        unsafe { simd_neon::axpy_f32_slice(dst, src, scale) };
        return;
    }
    #[allow(unreachable_code)]
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += scale * s;
    }
}

#[inline]
pub fn dot_f32_slice(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU feature check above guarantees AVX2 + FMA support.
            return unsafe { simd_x86::dot_f32_slice(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 targets.
        return unsafe { simd_neon::dot_f32_slice(a, b) };
    }
    #[allow(unreachable_code)]
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
pub fn dot_row(gtype: GgmlType, row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU feature checks guarantee AVX2 + FMA (+ F16C for F16) support.
            return match gtype {
                GgmlType::F32 => unsafe { simd_x86::dot_f32_bytes(row_bytes, x) },
                GgmlType::F16 if std::arch::is_x86_feature_detected!("f16c") => unsafe {
                    simd_x86::dot_f16_bytes(row_bytes, x)
                },
                GgmlType::Q8_0 => unsafe { simd_x86::dot_q8_0(row_bytes, x) },
                GgmlType::Q4_0 => unsafe { simd_x86::dot_q4_0(row_bytes, x) },
                GgmlType::F16 => dot_row_scalar(gtype, row_bytes, x),
            };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 targets.
        return match gtype {
            GgmlType::F32 => unsafe { simd_neon::dot_f32_bytes(row_bytes, x) },
            GgmlType::Q8_0 => unsafe { simd_neon::dot_q8_0(row_bytes, x) },
            GgmlType::Q4_0 => unsafe { simd_neon::dot_q4_0(row_bytes, x) },
            GgmlType::F16 => dot_row_scalar(gtype, row_bytes, x),
        };
    }
    #[allow(unreachable_code)]
    dot_row_scalar(gtype, row_bytes, x)
}

#[inline]
fn matvec_rows(gtype: GgmlType, data: &[u8], rbytes: usize, x: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            match gtype {
                GgmlType::F32 => unsafe { simd_x86::matvec_f32_rows(data, rbytes, x, out) },
                GgmlType::F16 if std::arch::is_x86_feature_detected!("f16c") => unsafe {
                    simd_x86::matvec_f16_rows(data, rbytes, x, out);
                },
                GgmlType::Q8_0 => unsafe { simd_x86::matvec_q8_0_rows(data, rbytes, x, out) },
                GgmlType::Q4_0 => unsafe { simd_x86::matvec_q4_0_rows(data, rbytes, x, out) },
                GgmlType::F16 => {
                    for (r, dst) in out.iter_mut().enumerate() {
                        *dst = dot_row_scalar(gtype, &data[r * rbytes..(r + 1) * rbytes], x);
                    }
                }
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        match gtype {
            GgmlType::F32 => unsafe { simd_neon::matvec_f32_rows(data, rbytes, x, out) },
            GgmlType::Q8_0 => unsafe { simd_neon::matvec_q8_0_rows(data, rbytes, x, out) },
            GgmlType::Q4_0 => unsafe { simd_neon::matvec_q4_0_rows(data, rbytes, x, out) },
            GgmlType::F16 => {
                for (r, dst) in out.iter_mut().enumerate() {
                    *dst = dot_row_scalar(gtype, &data[r * rbytes..(r + 1) * rbytes], x);
                }
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for (r, dst) in out.iter_mut().enumerate() {
        *dst = dot_row_scalar(gtype, &data[r * rbytes..(r + 1) * rbytes], x);
    }
}

const PARALLEL_MIN_ELEMS: usize = 524_288;

mod pool {
    use super::{matvec_rows, GgmlType};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    #[derive(Clone, Copy)]
    struct Job {
        gtype: GgmlType,
        data_ptr: usize,
        rbytes: usize,
        x_ptr: usize,
        x_len: usize,
        out_ptr: usize,
        rows: usize,
        active_workers: usize,
    }

    struct Shared {
        state: Mutex<(u64, Option<Job>)>,
        wake: Condvar,
        done_count: AtomicUsize,
        done_lock: Mutex<()>,
        done_cv: Condvar,
    }

    pub struct MatvecPool {
        run_lock: Mutex<()>,
        shared: Arc<Shared>,
        num_helpers: usize,
    }

    impl MatvecPool {
        fn new() -> Self {
            let total = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            Self::with_helpers(total.saturating_sub(1), |_| true)
        }

        /// Spawns up to `requested` helper threads. `may_spawn(idx)` returning false simulates a
        /// spawn failure (tests only; production always passes `|_| true`).
        ///
        /// Helper ids must stay contiguous (1..=num_helpers): `run` hands worker ids
        /// `1..active_workers` to helpers and waits for each of them, so a missing id would make
        /// `run` wait forever. On the first failed spawn we therefore stop and cap the pool at the
        /// helpers that actually started.
        fn with_helpers(requested: usize, mut may_spawn: impl FnMut(usize) -> bool) -> Self {
            let mut num_helpers = 0;
            let shared = Arc::new(Shared {
                state: Mutex::new((0, None)),
                wake: Condvar::new(),
                done_count: AtomicUsize::new(0),
                done_lock: Mutex::new(()),
                done_cv: Condvar::new(),
            });
            for helper_idx in 0..requested {
                if !may_spawn(helper_idx) {
                    break;
                }
                let sh = Arc::clone(&shared);
                let spawned = std::thread::Builder::new()
                    .name(format!("mb-matvec-{helper_idx}"))
                    .spawn(move || {
                        let mut seen_gen = 0_u64;
                        loop {
                            let job = {
                                let mut guard = sh.state.lock().unwrap();
                                while guard.0 == seen_gen {
                                    guard = sh.wake.wait(guard).unwrap();
                                }
                                seen_gen = guard.0;
                                guard.1
                            };
                            if let Some(j) = job {
                                let worker_id = helper_idx + 1;
                                if worker_id < j.active_workers {
                                    execute_chunk(&j, worker_id);
                                    let finished = sh.done_count.fetch_add(1, Ordering::AcqRel) + 1;
                                    if finished == j.active_workers - 1 {
                                        let _g = sh.done_lock.lock().unwrap();
                                        sh.done_cv.notify_one();
                                    }
                                }
                            }
                        }
                    });
                if spawned.is_err() {
                    break;
                }
                num_helpers += 1;
            }
            Self {
                run_lock: Mutex::new(()),
                shared,
                num_helpers,
            }
        }

        pub fn run(
            &self,
            gtype: GgmlType,
            data: &[u8],
            rbytes: usize,
            x: &[f32],
            out: &mut [f32],
            threads: usize,
        ) {
            let max_workers = (self.num_helpers + 1)
                .min(threads.max(1))
                .min(out.len().max(1));
            if max_workers <= 1 {
                matvec_rows(gtype, data, rbytes, x, out);
                return;
            }
            let Ok(_run_guard) = self.run_lock.try_lock() else {
                // Another thread is already using the pool (e.g. parallel orchestrator): run inline.
                matvec_rows(gtype, data, rbytes, x, out);
                return;
            };
            let job = Job {
                gtype,
                data_ptr: data.as_ptr() as usize,
                rbytes,
                x_ptr: x.as_ptr() as usize,
                x_len: x.len(),
                out_ptr: out.as_mut_ptr() as usize,
                rows: out.len(),
                active_workers: max_workers,
            };
            self.shared.done_count.store(0, Ordering::Release);
            {
                let mut guard = self.shared.state.lock().unwrap();
                guard.0 = guard.0.wrapping_add(1);
                guard.1 = Some(job);
                self.shared.wake.notify_all();
            }
            // Main thread computes chunk 0 immediately while helpers compute chunks 1..max_workers.
            execute_chunk(&job, 0);
            let need = max_workers - 1;
            if self.shared.done_count.load(Ordering::Acquire) < need {
                let mut g = self.shared.done_lock.lock().unwrap();
                while self.shared.done_count.load(Ordering::Acquire) < need {
                    g = self.shared.done_cv.wait(g).unwrap();
                }
            }
        }
    }

    #[inline]
    fn execute_chunk(job: &Job, worker_id: usize) {
        let chunk_rows = job.rows.div_ceil(job.active_workers);
        let row_start = worker_id * chunk_rows;
        if row_start >= job.rows {
            return;
        }
        let row_count = (job.rows - row_start).min(chunk_rows);
        // SAFETY: `MatvecPool::run` holds live borrows of `data`, `x`, and `out` for the full
        // duration until all workers finish, and each `worker_id` writes a strictly disjoint
        // `[row_start..row_start + row_count)` slice of `out`.
        unsafe {
            let data_slice = std::slice::from_raw_parts(
                (job.data_ptr as *const u8).add(row_start * job.rbytes),
                row_count * job.rbytes,
            );
            let x_slice = std::slice::from_raw_parts(job.x_ptr as *const f32, job.x_len);
            let out_slice =
                std::slice::from_raw_parts_mut((job.out_ptr as *mut f32).add(row_start), row_count);
            matvec_rows(job.gtype, data_slice, job.rbytes, x_slice, out_slice);
        }
    }

    static GLOBAL_POOL: OnceLock<MatvecPool> = OnceLock::new();

    pub fn global() -> &'static MatvecPool {
        GLOBAL_POOL.get_or_init(MatvecPool::new)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::sync::mpsc;
        use std::time::Duration;

        #[test]
        fn pool_caps_at_helpers_that_actually_spawned() {
            // Ask for 7 helpers but let only the first 2 start (simulated spawn failure).
            let pool = Arc::new(MatvecPool::with_helpers(7, |idx| idx < 2));
            assert_eq!(pool.num_helpers, 2);

            let rows = 256;
            let cols = 64;
            let data: Vec<u8> = (0..rows * cols)
                .map(|i| (((i * 13) % 71) as f32 - 35.0) * 0.01)
                .flat_map(f32::to_le_bytes)
                .collect();
            let x: Vec<f32> = (0..cols).map(|i| (i as f32 - 30.0) * 0.02).collect();
            let mut expected = vec![0.0_f32; rows];
            matvec_rows(GgmlType::F32, &data, cols * 4, &x, &mut expected);

            // Before the fix, requesting 8 threads here waited forever on helpers 3..7.
            let (tx, rx) = mpsc::channel();
            let p = Arc::clone(&pool);
            std::thread::spawn(move || {
                let mut out = vec![0.0_f32; rows];
                p.run(GgmlType::F32, &data, cols * 4, &x, &mut out, 8);
                let _ = tx.send(out);
            });
            let out = rx
                .recv_timeout(Duration::from_secs(10))
                .expect("MatvecPool::run hung after a helper failed to spawn");
            for (a, b) in expected.iter().zip(out.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }

        #[test]
        fn pool_with_no_helpers_runs_inline() {
            let pool = MatvecPool::with_helpers(4, |_| false);
            assert_eq!(pool.num_helpers, 0);
            let data: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let mut out = [0.0_f32; 2];
            pool.run(GgmlType::F32, &data, 8, &[1.0, 1.0], &mut out, 4);
            assert_eq!(out, [3.0, 7.0]);
        }
    }
}

fn matvec_impl(
    gtype: GgmlType,
    data: &[u8],
    shape: (usize, usize),
    x: &[f32],
    out: &mut [f32],
    threads: usize,
    min_parallel_elems: usize,
) -> Result<(), String> {
    let (rows, cols) = shape;
    if x.len() != cols {
        return Err(format!("matvec input len {} != cols {cols}", x.len()));
    }
    if out.len() != rows {
        return Err(format!("matvec output len {} != rows {rows}", out.len()));
    }
    let rbytes = gtype.row_bytes(cols)?;
    let expected = rows
        .checked_mul(rbytes)
        .ok_or_else(|| "matvec byte size overflow".to_string())?;
    if data.len() < expected {
        return Err(format!(
            "matvec tensor bytes {} < expected {expected} ({rows}x{cols} {})",
            data.len(),
            gtype.name()
        ));
    }

    let n_workers = threads.max(1).min(rows.max(1));
    let elems = rows.saturating_mul(cols);
    if n_workers <= 1 || rows < 64 || elems < min_parallel_elems {
        matvec_rows(gtype, data, rbytes, x, out);
        return Ok(());
    }

    pool::global().run(gtype, data, rbytes, x, out, n_workers);
    Ok(())
}

pub fn matvec(
    gtype: GgmlType,
    data: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    threads: usize,
) -> Result<(), String> {
    matvec_impl(
        gtype,
        data,
        (rows, cols),
        x,
        out,
        threads,
        PARALLEL_MIN_ELEMS,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_edge_cases() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0_f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0_f32).to_bits());
        assert!((f16_to_f32(0x3C00) - 1.0).abs() < 1e-7);
        assert!((f16_to_f32(0xC000) + 2.0).abs() < 1e-7);
        // Smallest positive subnormal: 2^-24
        let sub = f16_to_f32(0x0001);
        assert!((sub - 2.0_f32.powi(-24)).abs() < 1e-12);
        // Largest subnormal: 1023 * 2^-24
        let sub_max = f16_to_f32(0x03FF);
        assert!((sub_max - 1023.0 * 2.0_f32.powi(-24)).abs() < 1e-10);
        // +Inf / -Inf / NaN
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
        assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00).is_sign_negative());
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn f32_f16_roundtrip_grid() {
        for v in [-12.5_f32, -1.0, -0.0625, 0.0, 0.0625, 0.3333, 1.0, 65504.0] {
            let bits = f32_to_f16(v);
            let back = f16_to_f32(bits);
            assert!((back - v).abs() <= v.abs() * 1e-3 + 1e-6);
        }
    }

    #[test]
    fn q8_0_and_q4_0_decode_and_dot() {
        // Build 1 Q8_0 block (scale 0.5, values -16..15)
        let mut q8_blk = Vec::with_capacity(34);
        q8_blk.extend_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for i in 0..32_i32 {
            q8_blk.push(((i - 16) as i8) as u8);
        }
        let mut out = vec![0.0_f32; 32];
        dequantize_row_slice(GgmlType::Q8_0, &q8_blk, &mut out);
        for (i, &val) in out.iter().enumerate() {
            let want = ((i as i32 - 16) as f32) * 0.5;
            assert!((val - want).abs() < 1e-6);
        }
        let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1 - 1.5).collect();
        let dot_want: f32 = out.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let dot_got = dot_row(GgmlType::Q8_0, &q8_blk, &x);
        assert!((dot_got - dot_want).abs() < 1e-4);

        // Build 1 Q4_0 block (scale 0.25, low nibble j -> j%16, high nibble -> (15-j)%16)
        let mut q4_blk = Vec::with_capacity(18);
        q4_blk.extend_from_slice(&f32_to_f16(0.25).to_le_bytes());
        for j in 0..16_u8 {
            let lo = j & 0x0F;
            let hi = (15 - j) & 0x0F;
            q4_blk.push(lo | (hi << 4));
        }
        let mut out4 = vec![0.0_f32; 32];
        dequantize_row_slice(GgmlType::Q4_0, &q4_blk, &mut out4);
        for j in 0..16 {
            assert!((out4[j] - ((j as i32 - 8) as f32) * 0.25).abs() < 1e-6);
            assert!((out4[j + 16] - (((15 - j) as i32 - 8) as f32) * 0.25).abs() < 1e-6);
        }
        let dot4_want: f32 = out4.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let dot4_got = dot_row(GgmlType::Q4_0, &q4_blk, &x);
        assert!((dot4_got - dot4_want).abs() < 1e-5);
    }

    #[test]
    fn matvec_multithread_matches_singlethread() {
        let rows = 137;
        let cols = 64;
        let data: Vec<u8> = (0..rows * cols)
            .map(|i| (((i * 37) % 97) as f32 - 48.0) * 0.03)
            .flat_map(f32::to_le_bytes)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) - 31.0) * 0.05).collect();
        let mut y1 = vec![0.0_f32; rows];
        let mut y4 = vec![0.0_f32; rows];
        matvec_impl(GgmlType::F32, &data, (rows, cols), &x, &mut y1, 1, 1).unwrap();
        matvec_impl(GgmlType::F32, &data, (rows, cols), &x, &mut y4, 4, 1).unwrap();
        for (a, b) in y1.iter().zip(y4.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Verify public `matvec` parallel threshold (>= 524_288 elements) stays bit-identical.
        let big_rows = 1024;
        let big_cols = 512;
        let big_data: Vec<u8> = (0..big_rows * big_cols)
            .map(|i| (((i * 19) % 89) as f32 - 44.0) * 0.02)
            .flat_map(f32::to_le_bytes)
            .collect();
        let big_x: Vec<f32> = (0..big_cols).map(|i| ((i as f32) - 250.0) * 0.01).collect();
        let mut by1 = vec![0.0_f32; big_rows];
        let mut by2 = vec![0.0_f32; big_rows];
        matvec(
            GgmlType::F32,
            &big_data,
            big_rows,
            big_cols,
            &big_x,
            &mut by1,
            1,
        )
        .unwrap();
        matvec(
            GgmlType::F32,
            &big_data,
            big_rows,
            big_cols,
            &big_x,
            &mut by2,
            2,
        )
        .unwrap();
        for (a, b) in by1.iter().zip(by2.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn simd_matches_scalar_all_types() {
        // Test non-multiple-of-8 F32 tail + multi-block Q8_0 / Q4_0 rows
        let odd_n = 197_usize;
        let a: Vec<f32> = (0..odd_n)
            .map(|i| (((i * 29) % 83) as f32 - 41.0) * 0.03)
            .collect();
        let b: Vec<f32> = (0..odd_n)
            .map(|i| (((i * 43) % 79) as f32 - 39.0) * 0.02)
            .collect();
        let a_bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
        let a_f16_bytes: Vec<u8> = a
            .iter()
            .flat_map(|v| f32_to_f16(*v).to_le_bytes())
            .collect();
        let want_f32 = dot_row_scalar(GgmlType::F32, &a_bytes, &b);
        let got_f32 = dot_row(GgmlType::F32, &a_bytes, &b);
        let got_slice = dot_f32_slice(&a, &b);
        assert!((got_f32 - want_f32).abs() < 1e-4, "{got_f32} vs {want_f32}");
        assert!(
            (got_slice - want_f32).abs() < 1e-4,
            "{got_slice} vs {want_f32}"
        );
        let want_f16 = dot_row_scalar(GgmlType::F16, &a_f16_bytes, &b);
        let got_f16 = dot_row(GgmlType::F16, &a_f16_bytes, &b);
        assert!((got_f16 - want_f16).abs() < 1e-4, "{got_f16} vs {want_f16}");

        let cols = 256_usize; // 8 blocks of 32
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 17) % 97) as f32 - 48.0) * 0.04)
            .collect();

        let mut q8 = Vec::with_capacity((cols / 32) * 34);
        let mut q4 = Vec::with_capacity((cols / 32) * 18);
        for blk in 0..(cols / 32) {
            let scale = 0.05 + (blk as f32) * 0.03;
            let d = f32_to_f16(scale).to_le_bytes();
            q8.extend_from_slice(&d);
            for j in 0..32_i32 {
                let q = (((blk as i32 * 13 + j * 7) % 251) - 125) as i8;
                q8.push(q as u8);
            }
            q4.extend_from_slice(&d);
            for j in 0..16_u8 {
                let lo = ((blk as u8).wrapping_mul(3).wrapping_add(j)) & 0x0F;
                let hi = ((blk as u8).wrapping_mul(5).wrapping_add(15 - j)) & 0x0F;
                q4.push(lo | (hi << 4));
            }
        }

        let want_q8 = dot_row_scalar(GgmlType::Q8_0, &q8, &x);
        let got_q8 = dot_row(GgmlType::Q8_0, &q8, &x);
        assert!((got_q8 - want_q8).abs() < 1e-3, "{got_q8} vs {want_q8}");

        let want_q4 = dot_row_scalar(GgmlType::Q4_0, &q4, &x);
        let got_q4 = dot_row(GgmlType::Q4_0, &q4, &x);
        assert!((got_q4 - want_q4).abs() < 1e-3, "{got_q4} vs {want_q4}");
    }

    #[test]
    fn axpy_and_unrolled_matvec_match_scalar() {
        let mut dst = vec![1.0_f32; 37];
        let src: Vec<f32> = (0..37).map(|i| (i as f32) * 0.25 - 4.0).collect();
        let expected: Vec<f32> = dst
            .iter()
            .zip(src.iter())
            .map(|(&d, &s)| d + 0.375 * s)
            .collect();
        axpy_f32_slice(&mut dst, &src, 0.375);
        for (g, w) in dst.iter().zip(expected.iter()) {
            assert!((g - w).abs() < 1e-5, "{g} vs {w}");
        }

        // Test odd row count (5 rows -> 2 pairs + 1 tail) for Q4_0 and Q8_0
        let rows = 5_usize;
        let cols = 64_usize;
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 23) % 71) as f32 - 35.0) * 0.03)
            .collect();
        let mut q4_mat = Vec::new();
        let mut q8_mat = Vec::new();
        for r in 0..rows {
            for blk in 0..(cols / 32) {
                let d = f32_to_f16(0.1 + 0.02 * (r + blk) as f32).to_le_bytes();
                q4_mat.extend_from_slice(&d);
                for j in 0..16_u8 {
                    q4_mat.push(((j + r as u8) & 0x0F) | ((((15 - j) + blk as u8) & 0x0F) << 4));
                }
                q8_mat.extend_from_slice(&d);
                for j in 0..32_i32 {
                    q8_mat.push((((j * 5 + r as i32 * 11) % 200) - 100) as i8 as u8);
                }
            }
        }
        let mut out4 = vec![0.0_f32; rows];
        let mut out8 = vec![0.0_f32; rows];
        matvec(GgmlType::Q4_0, &q4_mat, rows, cols, &x, &mut out4, 1).unwrap();
        matvec(GgmlType::Q8_0, &q8_mat, rows, cols, &x, &mut out8, 1).unwrap();
        for r in 0..rows {
            let r4 = GgmlType::Q4_0.row_bytes(cols).unwrap();
            let r8 = GgmlType::Q8_0.row_bytes(cols).unwrap();
            let w4 = dot_row_scalar(GgmlType::Q4_0, &q4_mat[r * r4..(r + 1) * r4], &x);
            let w8 = dot_row_scalar(GgmlType::Q8_0, &q8_mat[r * r8..(r + 1) * r8], &x);
            assert!(
                (out4[r] - w4).abs() < 1e-3,
                "q4 row {r}: {} vs {w4}",
                out4[r]
            );
            assert!(
                (out8[r] - w8).abs() < 1e-3,
                "q8 row {r}: {} vs {w8}",
                out8[r]
            );
        }
    }
}
