//! 4-way 16-bit-renormalization rANS entropy codec (`#![no_std]` + `alloc`, zero `unsafe`).

use alloc::vec::Vec;

use crate::error::Error;

const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS;
const PROB_MASK: u32 = PROB_SCALE - 1;
pub(crate) const RANS_L: u32 = 1 << 16;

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
        let mut out = Vec::new();
        out.try_reserve_exact(out_len)
            .map_err(|_| Error::AllocationLimitExceeded)?;
        out.resize(out_len, sym);
        return Ok(out);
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
    let mut out = Vec::new();
    out.try_reserve_exact(out_len.min(CHUNK_CAP))
        .map_err(|_| Error::AllocationLimitExceeded)?;
    let mut bpos = 0usize;
    let mut done = 0usize;

    while done < out_len {
        let next_end = out_len.min(done + CHUNK_CAP);
        if next_end > out.capacity() {
            out.try_reserve_exact(next_end - out.len())
                .map_err(|_| Error::AllocationLimitExceeded)?;
        }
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

    /// Create a new encoder with fallibly reserved decision capacity.
    pub fn try_with_capacity(cap: usize) -> Result<Self, Error> {
        let mut ops = Vec::new();
        ops.try_reserve_exact(cap)
            .map_err(|_| Error::AllocationLimitExceeded)?;
        Ok(Self { ops })
    }

    /// Clear recorded decisions while retaining allocated buffer capacity.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.ops.clear();
    }

    /// Record a binary decision with `prob_one` in `1..=4095` (`P(bit == 1) = prob_one / 4096`).
    #[inline(always)]
    pub fn push(&mut self, bit: bool, prob_one: u16) {
        debug_assert!(prob_one >= 1 && prob_one < PROB_SCALE as u16);
        let freq = if bit {
            prob_one
        } else {
            (PROB_SCALE as u16) - prob_one
        };
        let packed = (u16::from(bit) << 12) | (freq & 0x0FFF);
        self.ops.push(packed);
    }

    /// Append a batch of pre-packed `(bit << 12) | (freq & 0x0FFF)` decisions.
    #[inline(always)]
    pub(crate) fn push_packed_slice(&mut self, packed: &[u16]) {
        self.ops.extend_from_slice(packed);
    }

    /// Encode all buffered decisions in reverse order into running `(x, words_rev)` state.
    pub(crate) fn encode_ops_reverse(
        &self,
        x: &mut u32,
        words_rev: &mut Vec<u16>,
    ) -> Result<(), Error> {
        const RECIP_4088: u64 = (1u64 << 44).div_ceil(4088);
        // Max `x` before 8 consecutive `(bit=0, freq=4088)` steps that guarantees `x < (4088 << 20)`
        // at every step: `(4088 << 20) / (4096/4088)^8 ≈ 4_220_077_619`.
        const SAFE_8_4088: u32 = 4_220_000_000;
        // Max `x` before 4 consecutive `(bit=0, freq=4088)` steps:
        // `(4088 << 20) / (4096/4088)^4 ≈ 4_253_186_207`.
        const SAFE_4_4088: u32 = 4_250_000_000;

        let mut state = *x;
        let mut wbuf = [0u16; 64];

        let mut chunks = self.ops.rchunks_exact(64);
        for chunk in chunks.by_ref() {
            let mut wlen = 0usize;
            for sub8 in chunk.rchunks_exact(8) {
                let arr8: &[u16; 8] = sub8.try_into().unwrap();
                if *arr8 == [4088u16; 8] && state < SAFE_8_4088 {
                    let q0 = ((u64::from(state) * RECIP_4088) >> 44) as u32;
                    state += q0 << 3;
                    let q1 = ((u64::from(state) * RECIP_4088) >> 44) as u32;
                    state += q1 << 3;
                    let q2 = ((u64::from(state) * RECIP_4088) >> 44) as u32;
                    state += q2 << 3;
                    let q3 = ((u64::from(state) * RECIP_4088) >> 44) as u32;
                    state += q3 << 3;
                    let q4 = ((u64::from(state) * RECIP_4088) >> 44) as u32;
                    state += q4 << 3;
                    let q5 = ((u64::from(state) * RECIP_4088) >> 44) as u32;
                    state += q5 << 3;
                    let q6 = ((u64::from(state) * RECIP_4088) >> 44) as u32;
                    state += q6 << 3;
                    let q7 = ((u64::from(state) * RECIP_4088) >> 44) as u32;
                    state += q7 << 3;
                    continue;
                }
                for sub in arr8.rchunks_exact(4) {
                    let arr4: &[u16; 4] = sub.try_into().unwrap();
                    if *arr4 == [4088u16; 4] && state < SAFE_4_4088 {
                        let q0 = ((u64::from(state) * RECIP_4088) >> 44) as u32;
                        state += q0 << 3;
                        let q1 = ((u64::from(state) * RECIP_4088) >> 44) as u32;
                        state += q1 << 3;
                        let q2 = ((u64::from(state) * RECIP_4088) >> 44) as u32;
                        state += q2 << 3;
                        let q3 = ((u64::from(state) * RECIP_4088) >> 44) as u32;
                        state += q3 << 3;
                        continue;
                    }
                    for &op in sub.iter().rev() {
                        let freq = u32::from(op & 0x0FFF);
                        let recip = RECIP_U64[freq as usize];
                        let comp = PROB_SCALE - freq;
                        let start = if (op & 0x1000) != 0 { comp } else { 0 };
                        if state >= (freq << (32 - PROB_BITS)) {
                            wbuf[wlen & 63] = state as u16;
                            wlen += 1;
                            state >>= 16;
                        }
                        let q = ((u64::from(state) * recip) >> 44) as u32;
                        state = (state + start) + q * comp;
                    }
                }
            }
            if wlen != 0 {
                words_rev
                    .try_reserve(wlen)
                    .map_err(|_| Error::AllocationLimitExceeded)?;
                words_rev.extend_from_slice(&wbuf[..wlen]);
            }
        }
        {
            let mut wlen = 0usize;
            for &op in chunks.remainder().iter().rev() {
                let freq = u32::from(op & 0x0FFF);
                let recip = RECIP_U64[freq as usize];
                let comp = PROB_SCALE - freq;
                let start = if (op & 0x1000) != 0 { comp } else { 0 };
                if state >= (freq << (32 - PROB_BITS)) {
                    wbuf[wlen & 63] = state as u16;
                    wlen += 1;
                    state >>= 16;
                }
                let q = ((u64::from(state) * recip) >> 44) as u32;
                state = (state + start) + q * comp;
            }
            if wlen != 0 {
                words_rev
                    .try_reserve(wlen)
                    .map_err(|_| Error::AllocationLimitExceeded)?;
                words_rev.extend_from_slice(&wbuf[..wlen]);
            }
        }

        *x = state;
        Ok(())
    }

    /// Emit `[state: u32 LE][renorm words: u16 LE ...]` from a finalized `(x, words_rev)` pair.
    pub(crate) fn finish_words_into(
        x: u32,
        words_rev: &[u16],
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        let need = 4usize
            .checked_add(
                words_rev
                    .len()
                    .checked_mul(2)
                    .ok_or(Error::AllocationLimitExceeded)?,
            )
            .ok_or(Error::AllocationLimitExceeded)?;
        out.try_reserve(need)
            .map_err(|_| Error::AllocationLimitExceeded)?;
        out.extend_from_slice(&x.to_le_bytes());
        for &w in words_rev.iter().rev() {
            out.extend_from_slice(&w.to_le_bytes());
        }
        Ok(())
    }

    /// Finalize and fallibly append `[state: u32 LE][renorm words: u16 LE ...]` directly into `out`.
    pub(crate) fn try_finish_into(self, out: &mut Vec<u8>) -> Result<(), Error> {
        let mut x = RANS_L;
        let mut words_rev: Vec<u16> = Vec::new();
        words_rev
            .try_reserve(self.ops.len() / 16 + 64)
            .map_err(|_| Error::AllocationLimitExceeded)?;
        self.encode_ops_reverse(&mut x, &mut words_rev)?;
        Self::finish_words_into(x, &words_rev, out)
    }

    /// Finalize and emit `[state: u32 LE][renorm words: u16 LE ...]`.
    pub fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        self.try_finish_into(&mut out)
            .expect("BinaryRansEncoder allocation failed");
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

    #[inline(always)]
    pub(crate) fn into_parts(self) -> (u32, &'a [u8]) {
        (self.state, self.rem)
    }

    #[inline(always)]
    pub(crate) fn from_parts(state: u32, rem: &'a [u8]) -> Self {
        Self { state, rem }
    }

    /// Decode the next binary symbol given `prob_one` in `1..=4095`.
    #[inline(always)]
    pub fn decode_bit(&mut self, prob_one: u16) -> Result<bool, Error> {
        let p = u32::from(prob_one);
        let q = self.state >> PROB_BITS;
        let r = self.state & PROB_MASK;
        let rp = r + p;
        let pq = p * q;
        let bit = rp >= PROB_SCALE;
        let state0 = self.state.wrapping_sub(pq);
        let state1 = pq.wrapping_add(rp & PROB_MASK);
        self.state = if bit { state1 } else { state0 };
        if self.state < RANS_L {
            let &[b0, b1, ref rest @ ..] = self.rem else {
                return Err(Error::CorruptCompressedStream("brans eof"));
            };
            self.state = (self.state << 16) | u32::from(u16::from_le_bytes([b0, b1]));
            self.rem = rest;
        }
        Ok(bit)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rans_div_matches_exact_division_for_all_valid_freqs() {
        for freq in 1..=4095u32 {
            let x_max = (freq << 20) - 1;
            let samples = [
                0u32,
                1,
                freq - 1,
                freq,
                freq + 1,
                (freq << 10).saturating_sub(1),
                freq << 10,
                (freq << 19).saturating_sub(1),
                x_max.saturating_sub(freq),
                x_max.saturating_sub(1),
                x_max,
            ];
            for x in samples {
                assert_eq!(
                    rans_div(x, freq),
                    x / freq,
                    "rans_div mismatch for x={x}, freq={freq}"
                );
            }
        }
    }

    #[test]
    fn binary_rans_roundtrip_across_chunk_boundaries_and_extremes() {
        for len in [0usize, 1, 2, 63, 64, 65, 127, 128, 129, 513] {
            let mut enc = BinaryRansEncoder::with_capacity(len);
            let mut decisions = Vec::with_capacity(len);
            let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ (len as u64);
            for i in 0..len {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let prob = match i % 7 {
                    0 => 1u16,
                    1 => 8,
                    2 => 160,
                    3 => 2048,
                    4 => 4088,
                    5 => 4095,
                    _ => 1 + ((rng >> 32) as u16 % 4095),
                };
                let bit = ((rng >> 63) & 1) != 0;
                enc.push(bit, prob);
                decisions.push((bit, prob));
            }
            let stream = enc.finish();
            let mut dec = BinaryRansDecoder::new(&stream).expect("init decoder");
            for (bit, prob) in decisions {
                assert_eq!(dec.decode_bit(prob).expect("decode bit"), bit);
            }
            dec.finish().expect("canonical finish");
        }
    }
}
