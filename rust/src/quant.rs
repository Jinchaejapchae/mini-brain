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
pub fn dot_row(gtype: GgmlType, row_bytes: &[u8], x: &[f32]) -> f32 {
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

const PARALLEL_MIN_ELEMS: usize = 524_288;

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
        for (r, dst) in out.iter_mut().enumerate() {
            let start = r * rbytes;
            *dst = dot_row(gtype, &data[start..start + rbytes], x);
        }
        return Ok(());
    }

    let chunk_rows = rows.div_ceil(n_workers);
    std::thread::scope(|s| {
        for (chunk_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
            let row_start = chunk_idx * chunk_rows;
            let row_count = out_chunk.len();
            let data_slice = &data[row_start * rbytes..(row_start + row_count) * rbytes];
            s.spawn(move || {
                for (local_r, dst) in out_chunk.iter_mut().enumerate() {
                    let off = local_r * rbytes;
                    *dst = dot_row(gtype, &data_slice[off..off + rbytes], x);
                }
            });
        }
    });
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
}
