//! 4-way 16-bit-renormalization rANS entropy codec (`#![no_std]` + `alloc`, zero `unsafe`).

use alloc::vec;
use alloc::vec::Vec;

use crate::error::Error;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS;
const PROB_MASK: u32 = PROB_SCALE - 1;
const RANS_L: u32 = 1 << 16;

/// Maximum decompressed byte length accepted by [`decode_rans4`] (64 MiB).
pub const MAX_RANS_LEN: usize = 64 * 1024 * 1024;

/// Precomputed exact 44-bit reciprocals `ceil(2^44 / w)` for `w in 1..=4096`.
static RECIP_U64: [u64; 4097] = {
    let mut lut = [0u64; 4097];
    let mut w = 1usize;
    while w <= 4096 {
        lut[w] = (1u64 << 44).div_ceil(w as u64);
        w += 1;
    }
    lut
};

#[inline(always)]
fn rans_div(x: u32, width: u32) -> u32 {
    ((u64::from(x) * RECIP_U64[(width & 0x0FFF) as usize]) >> 44) as u32
}

fn normalize_counts(counts: &[u64; 256]) -> [u32; 256] {
    let mut freq = [0u32; 256];
    let mut used = 0u32;
    let mut total = 0u64;
    for &c in counts {
        if c != 0 {
            used += 1;
            total += c;
        }
    }
    if total == 0 {
        freq[0] = PROB_SCALE;
        return freq;
    }
    let mut end = 0u32;
    let mut cur = total / 2;
    let rem = u64::from(PROB_SCALE - used);
    for (i, &c) in counts.iter().enumerate() {
        if c != 0 {
            cur += c * rem;
            let next = (cur / total) as u32;
            freq[i] = 1 + next - end;
            end = next;
        }
    }
    freq
}

/// Encode a byte slice using 4-way 16-bit-renorm rANS.
pub fn encode_rans4(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }

    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let freq = normalize_counts(&counts);

    let mut mask = [0u8; 32];
    let mut single_sym = None;
    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            mask[s >> 3] |= 1u8 << (s & 7);
            if f == PROB_SCALE {
                single_sym = Some(s as u8);
            }
        }
    }

    let mut out = Vec::with_capacity(if single_sym.is_some() {
        34
    } else {
        128 + data.len()
    });
    out.extend_from_slice(&mask);
    for &f in &freq {
        if f != 0 {
            if f < 128 {
                out.push(f as u8);
            } else {
                out.push(((f & 0x7F) | 0x80) as u8);
                out.push((f >> 7) as u8);
            }
        }
    }

    if single_sym.is_some() {
        return out;
    }

    let mut cum = [0u32; 256];
    let mut acc = 0u32;
    for (c, &f) in cum.iter_mut().zip(freq.iter()) {
        *c = acc;
        acc += f;
    }

    let mut state = [RANS_L; 4];
    let mut words_rev: Vec<u16> = Vec::with_capacity(data.len() / 2 + 16);
    for (i, &sym_u8) in data.iter().enumerate().rev() {
        let sym = sym_u8 as usize;
        let w = freq[sym];
        let x = &mut state[i & 3];
        if (*x >> (32 - PROB_BITS)) >= w {
            words_rev.push(*x as u16);
            *x >>= 16;
        }
        let q = rans_div(*x, w);
        *x = *x + q * (PROB_SCALE - w) + cum[sym];
    }

    for s in state {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out.reserve(words_rev.len() * 2);
    for &w in words_rev.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[inline(always)]
fn refill_scalar(stream: &[u8], bpos: &mut usize, s: &mut u32) -> Result<(), Error> {
    if *s < RANS_L {
        let end = bpos
            .checked_add(2)
            .ok_or(Error::CorruptCompressedStream("rans eof"))?;
        if end > stream.len() {
            return Err(Error::CorruptCompressedStream("rans eof"));
        }
        let w = u16::from_le_bytes([stream[*bpos], stream[*bpos + 1]]);
        *s = (*s << 16) | u32::from(w);
        *bpos = end;
    }
    Ok(())
}

/// Decode a 4-way 16-bit-renorm rANS stream of exact expected length `out_len`.
pub fn decode_rans4(input: &[u8], out_len: usize) -> Result<Vec<u8>, Error> {
    if out_len > MAX_RANS_LEN {
        return Err(Error::AllocationLimitExceeded);
    }
    if out_len == 0 {
        if !input.is_empty() {
            return Err(Error::CorruptCompressedStream("rans trailing"));
        }
        return Ok(Vec::new());
    }
    if input.len() < 32 {
        return Err(Error::CorruptCompressedStream("rans header truncated"));
    }

    let mut freq = [0u32; 256];
    let mut pos = 32usize;
    let mut sum = 0u32;
    let mut single_sym = None;

    for (byte_idx, &m) in input[..32].iter().enumerate() {
        if m == 0 {
            continue;
        }
        for bit in 0..8usize {
            if (m & (1u8 << bit)) != 0 {
                if pos >= input.len() {
                    return Err(Error::CorruptCompressedStream("rans header truncated"));
                }
                let b0 = input[pos];
                pos += 1;
                let f = if (b0 & 0x80) == 0 {
                    u32::from(b0)
                } else {
                    if pos >= input.len() {
                        return Err(Error::CorruptCompressedStream("rans header truncated"));
                    }
                    let b1 = input[pos];
                    pos += 1;
                    let v = u32::from(b0 & 0x7F) | (u32::from(b1) << 7);
                    if v < 128 {
                        return Err(Error::CorruptCompressedStream("rans varint non-canonical"));
                    }
                    v
                };
                if f == 0 || f > PROB_SCALE || sum + f > PROB_SCALE {
                    return Err(Error::CorruptCompressedStream("rans freq invalid"));
                }
                let sym = (byte_idx << 3) | bit;
                freq[sym] = f;
                sum += f;
                if f == PROB_SCALE {
                    single_sym = Some(sym as u8);
                }
            }
        }
    }

    if sum != PROB_SCALE {
        return Err(Error::CorruptCompressedStream("rans freq sum"));
    }

    if let Some(sym) = single_sym {
        if pos != input.len() {
            return Err(Error::CorruptCompressedStream("rans trailing"));
        }
        return Ok(vec![sym; out_len]);
    }

    let states_end = pos
        .checked_add(16)
        .ok_or(Error::CorruptCompressedStream("rans state overflow"))?;
    if states_end > input.len() {
        return Err(Error::CorruptCompressedStream("rans state truncated"));
    }
    let mut s0 = u32::from_le_bytes(input[pos..pos + 4].try_into().unwrap());
    let mut s1 = u32::from_le_bytes(input[pos + 4..pos + 8].try_into().unwrap());
    let mut s2 = u32::from_le_bytes(input[pos + 8..pos + 12].try_into().unwrap());
    let mut s3 = u32::from_le_bytes(input[pos + 12..pos + 16].try_into().unwrap());
    if s0 < RANS_L || s1 < RANS_L || s2 < RANS_L || s3 < RANS_L {
        return Err(Error::CorruptCompressedStream("rans initial state"));
    }

    let stream = &input[states_end..];
    if (stream.len() & 1) != 0 {
        return Err(Error::CorruptCompressedStream("rans stream alignment"));
    }

    let mut lut = [0u32; PROB_SCALE as usize];
    let mut cum = 0u32;
    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            let entry = ((f - 1) << 20) | (cum << 8) | (s as u32);
            let start = cum as usize;
            let end = (cum + f) as usize;
            lut[start..end].fill(entry);
            cum += f;
        }
    }

    const CHUNK_CAP: usize = 1 << 20;
    let mut out = Vec::with_capacity(out_len.min(CHUNK_CAP));
    let mut bpos = 0usize;
    let mut done = 0usize;

    while done < out_len {
        let next_end = out_len.min(done + CHUNK_CAP);
        out.resize(next_end, 0);
        let slice = &mut out[done..next_end];
        let mut chunks = slice.chunks_exact_mut(4);
        for chunk in chunks.by_ref() {
            let r0 = s0 & PROB_MASK;
            let r1 = s1 & PROB_MASK;
            let r2 = s2 & PROB_MASK;
            let r3 = s3 & PROB_MASK;
            let e0 = lut[r0 as usize];
            let e1 = lut[r1 as usize];
            let e2 = lut[r2 as usize];
            let e3 = lut[r3 as usize];
            chunk[0] = e0 as u8;
            chunk[1] = e1 as u8;
            chunk[2] = e2 as u8;
            chunk[3] = e3 as u8;
            s0 = ((e0 >> 20) + 1) * (s0 >> PROB_BITS) + (r0 - ((e0 >> 8) & PROB_MASK));
            s1 = ((e1 >> 20) + 1) * (s1 >> PROB_BITS) + (r1 - ((e1 >> 8) & PROB_MASK));
            s2 = ((e2 >> 20) + 1) * (s2 >> PROB_BITS) + (r2 - ((e2 >> 8) & PROB_MASK));
            s3 = ((e3 >> 20) + 1) * (s3 >> PROB_BITS) + (r3 - ((e3 >> 8) & PROB_MASK));

            if bpos + 8 <= stream.len() {
                let word = u64::from_le_bytes(stream[bpos..bpos + 8].try_into().unwrap());
                let f0 = s0 < RANS_L;
                let f1 = s1 < RANS_L;
                let f2 = s2 < RANS_L;
                let f3 = s3 < RANS_L;
                let c1 = u32::from(f0);
                let c2 = c1 + u32::from(f1);
                let c3 = c2 + u32::from(f2);
                let w0 = (word as u32) & 0xFFFF;
                let w1 = ((word >> (16 * c1)) as u32) & 0xFFFF;
                let w2 = ((word >> (16 * c2)) as u32) & 0xFFFF;
                let w3 = ((word >> (16 * c3)) as u32) & 0xFFFF;
                s0 = if f0 { (s0 << 16) | w0 } else { s0 };
                s1 = if f1 { (s1 << 16) | w1 } else { s1 };
                s2 = if f2 { (s2 << 16) | w2 } else { s2 };
                s3 = if f3 { (s3 << 16) | w3 } else { s3 };
                bpos += 2 * (c3 + u32::from(f3)) as usize;
            } else {
                refill_scalar(stream, &mut bpos, &mut s0)?;
                refill_scalar(stream, &mut bpos, &mut s1)?;
                refill_scalar(stream, &mut bpos, &mut s2)?;
                refill_scalar(stream, &mut bpos, &mut s3)?;
            }
        }

        let rem = chunks.into_remainder();
        if !rem.is_empty() {
            let mut states = [s0, s1, s2, s3];
            for (lane, dst) in rem.iter_mut().enumerate() {
                let st = &mut states[lane];
                let r = *st & PROB_MASK;
                let e = lut[r as usize];
                *dst = e as u8;
                *st = ((e >> 20) + 1) * (*st >> PROB_BITS) + (r - ((e >> 8) & PROB_MASK));
                refill_scalar(stream, &mut bpos, st)?;
            }
            [s0, s1, s2, s3] = states;
        }
        done = next_end;
    }

    if bpos != stream.len() {
        return Err(Error::CorruptCompressedStream("rans trailing"));
    }
    if s0 != RANS_L || s1 != RANS_L || s2 != RANS_L || s3 != RANS_L {
        return Err(Error::CorruptCompressedStream("rans final state"));
    }
    Ok(out)
}

/// Context-adaptive binary rANS encoder (12-bit probability, 16-bit renormalization).
///
/// Records `(bit, prob)` decisions during a forward probability-model pass, then
/// emits the compact rANS stream in reverse during [`Self::finish`].
pub struct BinaryRansEncoder {
    ops: Vec<u16>,
}

impl BinaryRansEncoder {
    /// Create a new encoder with reserved decision capacity.
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            ops: Vec::with_capacity(cap),
        }
    }

    /// Record a binary decision with `prob_one` in `1..=4095` (`P(bit == 1) = prob_one / 4096`).
    #[inline(always)]
    pub fn push(&mut self, bit: bool, prob_one: u16) {
        debug_assert!(prob_one >= 1 && prob_one < PROB_SCALE as u16);
        let packed = (u16::from(bit) << 12) | (prob_one & 0x0FFF);
        self.ops.push(packed);
    }

    /// Append a batch of pre-packed `(bit << 12) | (prob_one & 0x0FFF)` decisions.
    #[inline(always)]
    pub(crate) fn push_packed_slice(&mut self, packed: &[u16]) {
        self.ops.extend_from_slice(packed);
    }

    /// Finalize and emit `[state: u32 LE][renorm words: u16 LE ...]`.
    pub fn finish(self) -> Vec<u8> {
        let mut x = RANS_L;
        let mut words_rev: Vec<u16> = Vec::with_capacity(self.ops.len() / 16 + 16);
        let mut wbuf = [0u16; 256];
        let mut wlen = 0usize;

        for &op in self.ops.iter().rev() {
            let bit = (op >> 12) != 0;
            let p = u32::from(op & 0x0FFF);
            let inv_p = PROB_SCALE - p;
            let (start, freq, comp) = if bit {
                (inv_p, p, inv_p)
            } else {
                (0, inv_p, p)
            };
            let limit = freq << (32 - PROB_BITS);
            let recip = RECIP_U64[(freq & PROB_MASK) as usize];
            if x >= limit {
                wbuf[wlen] = x as u16;
                wlen += 1;
                if wlen == wbuf.len() {
                    words_rev.extend_from_slice(&wbuf);
                    wlen = 0;
                }
                x >>= 16;
            }
            let q = ((u64::from(x) * recip) >> 44) as u32;
            x = (x + start) + q * comp;
        }
        if wlen > 0 {
            words_rev.extend_from_slice(&wbuf[..wlen]);
        }

        let mut out = Vec::with_capacity(4 + words_rev.len() * 2);
        out.extend_from_slice(&x.to_le_bytes());
        for &w in words_rev.iter().rev() {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Context-adaptive binary rANS decoder matching [`BinaryRansEncoder`].
pub struct BinaryRansDecoder<'a> {
    state: u32,
    rem: &'a [u8],
}

impl<'a> BinaryRansDecoder<'a> {
    /// Initialize a decoder from an encoded binary rANS buffer.
    pub fn new(input: &'a [u8]) -> Result<Self, Error> {
        if input.len() < 4 {
            return Err(Error::CorruptCompressedStream("brans state truncated"));
        }
        let state = u32::from_le_bytes(input[0..4].try_into().unwrap());
        if state < RANS_L {
            return Err(Error::CorruptCompressedStream("brans initial state"));
        }
        let rem = &input[4..];
        if (rem.len() & 1) != 0 {
            return Err(Error::CorruptCompressedStream("brans stream alignment"));
        }
        Ok(Self { state, rem })
    }

    /// Decode the next binary symbol given `prob_one` in `1..=4095`.
    #[inline(always)]
    pub fn decode_bit(&mut self, prob_one: u16) -> Result<bool, Error> {
        let p = u32::from(prob_one);
        let s = self.state;
        let r = s & PROB_MASK;
        let threshold = PROB_SCALE - p;
        let bit = r >= threshold;
        let freq = if bit { p } else { threshold };
        let adj = if bit { threshold } else { 0 };
        let mut next = freq * (s >> PROB_BITS) + r - adj;
        if next < RANS_L {
            let &[b0, b1, ref rest @ ..] = self.rem else {
                return Err(Error::CorruptCompressedStream("brans eof"));
            };
            next = (next << 16) | u32::from(u16::from_le_bytes([b0, b1]));
            self.rem = rest;
        }
        self.state = next;
        Ok(bit)
    }

    /// Borrow a fixed 128-byte refill window for zero-EOF-check decoding of up to 64 bits.
    #[inline(always)]
    pub(crate) fn fast_window128(&self) -> Option<(u32, &[u8; 128])> {
        if self.rem.len() >= 128 {
            let win: &[u8; 128] = self.rem[..128].try_into().unwrap();
            Some((self.state, win))
        } else {
            None
        }
    }

    /// Commit updated state and consumed byte count after a [`Self::fast_window128`] decode.
    #[inline(always)]
    pub(crate) fn commit_fast_window(&mut self, state: u32, consumed: usize) {
        self.state = state;
        self.rem = &self.rem[consumed..];
    }

    /// Decode one bit against a pre-validated 128-byte refill window (at most 64 bits per window).
    #[inline(always)]
    pub(crate) fn decode_bit_window128(
        state: &mut u32,
        win: &[u8; 128],
        pos: &mut usize,
        prob_one: u16,
    ) -> bool {
        let p = u32::from(prob_one);
        let s = *state;
        let r = s & PROB_MASK;
        let threshold = PROB_SCALE - p;
        let bit = r >= threshold;
        let freq = if bit { p } else { threshold };
        let adj = if bit { threshold } else { 0 };
        let mut next = freq * (s >> PROB_BITS) + r - adj;
        if next < RANS_L {
            let idx = *pos & 126;
            let w = u16::from_le_bytes([win[idx], win[idx + 1]]);
            next = (next << 16) | u32::from(w);
            *pos = idx + 2;
        }
        *state = next;
        bit
    }

    /// Verify exact stream consumption and canonical final rANS state.
    pub fn finish(self) -> Result<(), Error> {
        if !self.rem.is_empty() {
            return Err(Error::CorruptCompressedStream("brans trailing"));
        }
        if self.state != RANS_L {
            return Err(Error::CorruptCompressedStream("brans final state"));
        }
        Ok(())
    }
}
