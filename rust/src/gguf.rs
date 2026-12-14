//! Standalone GGUF v3 binary parser with full bounds and alignment validation.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::quant::{f16_to_f32, GgmlType};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION: u32 = 3;
const DEFAULT_ALIGNMENT: usize = 32;

#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<GgufValue>),
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub ne: Vec<usize>,
    pub gtype: GgmlType,
    pub rel_offset: usize,
    pub abs_start: usize,
    pub byte_len: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub name: &'a str,
    pub ne: &'a [usize],
    pub gtype: GgmlType,
    pub bytes: &'a [u8],
}

#[derive(Debug, Clone, Copy)]
pub struct TensorSpan {
    pub gtype: GgmlType,
    pub abs_start: usize,
    pub byte_len: usize,
}

impl<'a> TensorView<'a> {
    pub fn cols(&self) -> Result<usize, String> {
        self.ne
            .first()
            .copied()
            .ok_or_else(|| format!("tensor '{}' has 0 dimensions", self.name))
    }

    pub fn rows(&self) -> Result<usize, String> {
        match self.ne.len() {
            1 => Ok(1),
            2 => Ok(self.ne[1]),
            other => Err(format!(
                "tensor '{}' expected 1D or 2D shape, got {other}D ({:?})",
                self.name, self.ne
            )),
        }
    }

    pub fn as_f32_vec(&self) -> Result<Vec<f32>, String> {
        let n: usize = self.ne.iter().product();
        let mut out = vec![0.0_f32; n];
        match self.gtype {
            GgmlType::F32 => {
                for (dst, chunk) in out.iter_mut().zip(self.bytes.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(*chunk);
                }
                Ok(out)
            }
            GgmlType::F16 => {
                for (dst, chunk) in out.iter_mut().zip(self.bytes.as_chunks::<2>().0) {
                    *dst = f16_to_f32(u16::from_le_bytes(*chunk));
                }
                Ok(out)
            }
            other => Err(format!(
                "1D tensor '{}' must be f32 or f16, got {}",
                self.name,
                other.name()
            )),
        }
    }
}

pub struct GgufFile {
    data: Vec<u8>,
    pub kvs: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
    pub data_offset: usize,
    pub alignment: usize,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "cursor overflow".to_string())?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| format!("unexpected EOF reading {n} bytes at offset {}", self.pos))?;
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn i8(&mut self) -> Result<i8, String> {
        Ok(self.u8()? as i8)
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn i16(&mut self) -> Result<i16, String> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32(&mut self) -> Result<f32, String> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn i64(&mut self) -> Result<i64, String> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f64(&mut self) -> Result<f64, String> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn string(&mut self) -> Result<String, String> {
        let n = usize::try_from(self.u64()?).map_err(|_| "string length overflow".to_string())?;
        let raw = self.take(n)?;
        String::from_utf8(raw.to_vec())
            .map_err(|e| format!("invalid UTF-8 string in GGUF header: {e}"))
    }

    fn value(&mut self, vtype: u32) -> Result<GgufValue, String> {
        match vtype {
            0 => Ok(GgufValue::U8(self.u8()?)),
            1 => Ok(GgufValue::I8(self.i8()?)),
            2 => Ok(GgufValue::U16(self.u16()?)),
            3 => Ok(GgufValue::I16(self.i16()?)),
            4 => Ok(GgufValue::U32(self.u32()?)),
            5 => Ok(GgufValue::I32(self.i32()?)),
            6 => Ok(GgufValue::F32(self.f32()?)),
            7 => Ok(GgufValue::Bool(self.u8()? != 0)),
            8 => Ok(GgufValue::Str(self.string()?)),
            9 => {
                let elem_type = self.u32()?;
                let n = usize::try_from(self.u64()?)
                    .map_err(|_| "array length overflow".to_string())?;
                if n > self.buf.len().saturating_sub(self.pos) {
                    return Err(format!("GGUF array count {n} exceeds remaining bytes"));
                }
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(self.value(elem_type)?);
                }
                Ok(GgufValue::Array(items))
            }
            10 => Ok(GgufValue::U64(self.u64()?)),
            11 => Ok(GgufValue::I64(self.i64()?)),
            12 => Ok(GgufValue::F64(self.f64()?)),
            other => Err(format!("unknown GGUF value type id {other}")),
        }
    }
}

fn align_up(offset: usize, alignment: usize) -> Result<usize, String> {
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or_else(|| "alignment offset overflow".to_string())
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let data =
            fs::read(path).map_err(|e| format!("failed to read GGUF '{}': {e}", path.display()))?;
        Self::from_bytes(data)
    }

    pub fn from_bytes(data: Vec<u8>) -> Result<Self, String> {
        let (kvs, raw_tensors, tensor_order, data_offset, alignment) = {
            let mut cur = Cursor::new(&data);
            let magic = cur.take(4)?;
            if magic != GGUF_MAGIC {
                return Err(format!("not a GGUF file (bad magic {magic:?})"));
            }
            let version = cur.u32()?;
            if version != GGUF_VERSION {
                return Err(format!(
                    "unsupported GGUF version {version} (expected {GGUF_VERSION})"
                ));
            }
            let n_tensors =
                usize::try_from(cur.u64()?).map_err(|_| "tensor count overflow".to_string())?;
            let n_kv = usize::try_from(cur.u64()?).map_err(|_| "kv count overflow".to_string())?;

            let mut kvs = HashMap::with_capacity(n_kv.min(4096));
            for _ in 0..n_kv {
                let key = cur.string()?;
                let vtype = cur.u32()?;
                let val = cur.value(vtype)?;
                kvs.insert(key, val);
            }

            let alignment = match kvs.get("general.alignment") {
                Some(GgufValue::U32(a)) => *a as usize,
                Some(GgufValue::I32(a)) if *a > 0 => *a as usize,
                Some(GgufValue::U64(a)) => {
                    usize::try_from(*a).map_err(|_| "invalid general.alignment".to_string())?
                }
                None => DEFAULT_ALIGNMENT,
                _ => return Err("invalid general.alignment type".to_string()),
            };
            if alignment == 0 || !alignment.is_power_of_two() {
                return Err(format!(
                    "general.alignment must be a positive power of two, got {alignment}"
                ));
            }

            let mut headers = Vec::with_capacity(n_tensors.min(4096));
            let mut order = Vec::with_capacity(n_tensors.min(4096));
            for _ in 0..n_tensors {
                let name = cur.string()?;
                let n_dims = cur.u32()? as usize;
                if n_dims == 0 || n_dims > 4 {
                    return Err(format!("tensor '{name}' invalid n_dims={n_dims}"));
                }
                let mut ne = Vec::with_capacity(n_dims);
                for _ in 0..n_dims {
                    let dim = usize::try_from(cur.u64()?)
                        .map_err(|_| format!("tensor '{name}' dimension overflow"))?;
                    if dim == 0 {
                        return Err(format!("tensor '{name}' has zero dimension"));
                    }
                    ne.push(dim);
                }
                let gtype = GgmlType::from_u32(cur.u32()?)?;
                let rel_offset = usize::try_from(cur.u64()?)
                    .map_err(|_| format!("tensor '{name}' offset overflow"))?;
                order.push(name.clone());
                headers.push((name, ne, gtype, rel_offset));
            }

            let data_offset = align_up(cur.pos, alignment)?;
            (kvs, headers, order, data_offset, alignment)
        };

        let mut tensors = HashMap::with_capacity(raw_tensors.len());
        for (name, ne, gtype, rel_offset) in raw_tensors {
            let cols = ne[0];
            let rows = ne[1..]
                .iter()
                .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| format!("tensor '{name}' element count overflow"))?;
            let rbytes = gtype.row_bytes(cols)?;
            let byte_len = rows
                .checked_mul(rbytes)
                .ok_or_else(|| format!("tensor '{name}' byte length overflow"))?;
            let abs_start = data_offset
                .checked_add(rel_offset)
                .ok_or_else(|| format!("tensor '{name}' start offset overflow"))?;
            let abs_end = abs_start
                .checked_add(byte_len)
                .ok_or_else(|| format!("tensor '{name}' end offset overflow"))?;
            if abs_end > data.len() {
                return Err(format!(
                    "tensor '{name}' [{abs_start}..{abs_end}] exceeds file length {}",
                    data.len()
                ));
            }
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    ne,
                    gtype,
                    rel_offset,
                    abs_start,
                    byte_len,
                },
            );
        }

        Ok(Self {
            data,
            kvs,
            tensors,
            tensor_order,
            data_offset,
            alignment,
        })
    }

    pub fn file_bytes(&self) -> usize {
        self.data.len()
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>, String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        Ok(TensorView {
            name: &info.name,
            ne: &info.ne,
            gtype: info.gtype,
            bytes: &self.data[info.abs_start..info.abs_start + info.byte_len],
        })
    }

    pub fn tensor_span(&self, name: &str) -> Result<TensorSpan, String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        Ok(TensorSpan {
            gtype: info.gtype,
            abs_start: info.abs_start,
            byte_len: info.byte_len,
        })
    }

    #[inline]
    pub fn span_bytes(&self, span: TensorSpan) -> &[u8] {
        &self.data[span.abs_start..span.abs_start + span.byte_len]
    }

    pub fn get_str(&self, key: &str) -> Result<&str, String> {
        match self.kvs.get(key) {
            Some(GgufValue::Str(s)) => Ok(s.as_str()),
            Some(_) => Err(format!("KV '{key}' is not a string")),
            None => Err(format!("missing GGUF KV '{key}'")),
        }
    }

    pub fn get_u32(&self, key: &str) -> Result<u32, String> {
        match self.kvs.get(key) {
            Some(GgufValue::U32(v)) => Ok(*v),
            Some(GgufValue::I32(v)) if *v >= 0 => Ok(*v as u32),
            Some(GgufValue::U64(v)) => {
                u32::try_from(*v).map_err(|_| format!("KV '{key}' overflows u32"))
            }
            Some(_) => Err(format!("KV '{key}' is not an unsigned integer")),
            None => Err(format!("missing GGUF KV '{key}'")),
        }
    }

    pub fn get_f32(&self, key: &str) -> Result<f32, String> {
        match self.kvs.get(key) {
            Some(GgufValue::F32(v)) => Ok(*v),
            Some(GgufValue::F64(v)) => Ok(*v as f32),
            Some(_) => Err(format!("KV '{key}' is not a float")),
            None => Err(format!("missing GGUF KV '{key}'")),
        }
    }

    pub fn get_bool(&self, key: &str) -> Result<bool, String> {
        match self.kvs.get(key) {
            Some(GgufValue::Bool(v)) => Ok(*v),
            Some(_) => Err(format!("KV '{key}' is not a bool")),
            None => Err(format!("missing GGUF KV '{key}'")),
        }
    }

    pub fn get_str_array(&self, key: &str) -> Result<Vec<&str>, String> {
        match self.kvs.get(key) {
            Some(GgufValue::Array(items)) => items
                .iter()
                .map(|v| match v {
                    GgufValue::Str(s) => Ok(s.as_str()),
                    _ => Err(format!("KV '{key}' element is not a string")),
                })
                .collect(),
            Some(_) => Err(format!("KV '{key}' is not an array")),
            None => Err(format!("missing GGUF KV '{key}'")),
        }
    }

    pub fn get_i32_array(&self, key: &str) -> Result<Vec<i32>, String> {
        match self.kvs.get(key) {
            Some(GgufValue::Array(items)) => items
                .iter()
                .map(|v| match v {
                    GgufValue::I32(x) => Ok(*x),
                    GgufValue::U32(x) => {
                        i32::try_from(*x).map_err(|_| format!("KV '{key}' element overflows i32"))
                    }
                    _ => Err(format!("KV '{key}' element is not an integer")),
                })
                .collect(),
            Some(_) => Err(format!("KV '{key}' is not an array")),
            None => Err(format!("missing GGUF KV '{key}'")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_minimal_gguf(tensor_bytes: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(&1_u64.to_le_bytes());
        out.extend_from_slice(&2_u64.to_le_bytes());

        // KV 1: general.architecture = "llama"
        push_str(&mut out, "general.architecture");
        out.extend_from_slice(&8_u32.to_le_bytes());
        push_str(&mut out, "llama");

        // KV 2: test.vals = [1, 2]
        push_str(&mut out, "test.vals");
        out.extend_from_slice(&9_u32.to_le_bytes());
        out.extend_from_slice(&5_u32.to_le_bytes());
        out.extend_from_slice(&2_u64.to_le_bytes());
        out.extend_from_slice(&1_i32.to_le_bytes());
        out.extend_from_slice(&2_i32.to_le_bytes());

        // Tensor 0: "w", shape [2, 2], f32, offset 0
        push_str(&mut out, "w");
        out.extend_from_slice(&2_u32.to_le_bytes());
        out.extend_from_slice(&2_u64.to_le_bytes());
        out.extend_from_slice(&2_u64.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&0_u64.to_le_bytes());

        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(tensor_bytes);
        out
    }

    #[test]
    fn parse_valid_gguf_and_tensor() {
        let vals: [f32; 4] = [1.0, 2.0, -3.5, 4.25];
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bytes = build_minimal_gguf(&raw);
        let gf = GgufFile::from_bytes(bytes).unwrap();
        assert_eq!(gf.get_str("general.architecture").unwrap(), "llama");
        assert_eq!(gf.get_i32_array("test.vals").unwrap(), vec![1, 2]);
        let tv = gf.tensor("w").unwrap();
        assert_eq!(tv.ne, &[2, 2]);
        assert_eq!(tv.as_f32_vec().unwrap(), vals);
    }

    #[test]
    fn reject_bad_magic_version_and_oob_tensor() {
        let mut bad_magic = build_minimal_gguf(&[0; 16]);
        bad_magic[0] = b'X';
        assert!(GgufFile::from_bytes(bad_magic).is_err());

        let mut bad_ver = build_minimal_gguf(&[0; 16]);
        bad_ver[4..8].copy_from_slice(&2_u32.to_le_bytes());
        assert!(GgufFile::from_bytes(bad_ver).is_err());

        let truncated = build_minimal_gguf(&[0; 8]);
        assert!(GgufFile::from_bytes(truncated).is_err());
    }
}
