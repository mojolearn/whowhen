# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""BLAKE2b (RFC 7693), unkeyed, for the fixed unit groups: Python's
`int.from_bytes(hashlib.blake2b(label, digest_size=8).digest(), "big") % n_groups`."""

def _iv() -> List[UInt64]:
    return [
        0x6A09E667F3BCC908, 0xBB67AE8584CAA73B, 0x3C6EF372FE94F82B, 0xA54FF53A5F1D36F1,
        0x510E527FADE682D1, 0x9B05688C2B3E6C1F, 0x1F83D9ABFB41BD6B, 0x5BE0CD19137E2179,
    ]

def _sigma() -> List[Int]:
    return [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3,
        11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4,
        7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8,
        9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13,
        2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9,
        12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11,
        13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10,
        6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5,
        10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0,
    ]


@always_inline
def _rotr(x: UInt64, n: UInt64) -> UInt64:
    return (x >> n) | (x << (64 - n))


@always_inline
def _g(mut v: List[UInt64], a: Int, b: Int, c: Int, d: Int, x: UInt64, y: UInt64):
    v[a] = v[a] + v[b] + x
    v[d] = _rotr(v[d] ^ v[a], 32)
    v[c] = v[c] + v[d]
    v[b] = _rotr(v[b] ^ v[c], 24)
    v[a] = v[a] + v[b] + y
    v[d] = _rotr(v[d] ^ v[a], 16)
    v[c] = v[c] + v[d]
    v[b] = _rotr(v[b] ^ v[c], 63)


def _compress(mut h: List[UInt64], block: List[UInt8], t: UInt64, last: Bool, iv: List[UInt64], sigma: List[Int]):
    var m = List[UInt64](length=16, fill=0)
    for i in range(16):
        var w: UInt64 = 0
        for k in range(8):
            w |= UInt64(block[i * 8 + k]) << UInt64(8 * k)
        m[i] = w
    var v = List[UInt64](length=16, fill=0)
    for i in range(8):
        v[i] = h[i]
        v[i + 8] = iv[i]
    v[12] ^= t
    if last:
        v[14] = ~v[14]
    for r in range(12):
        var s = (r % 10) * 16
        _g(v, 0, 4, 8, 12, m[sigma[s + 0]], m[sigma[s + 1]])
        _g(v, 1, 5, 9, 13, m[sigma[s + 2]], m[sigma[s + 3]])
        _g(v, 2, 6, 10, 14, m[sigma[s + 4]], m[sigma[s + 5]])
        _g(v, 3, 7, 11, 15, m[sigma[s + 6]], m[sigma[s + 7]])
        _g(v, 0, 5, 10, 15, m[sigma[s + 8]], m[sigma[s + 9]])
        _g(v, 1, 6, 11, 12, m[sigma[s + 10]], m[sigma[s + 11]])
        _g(v, 2, 7, 8, 13, m[sigma[s + 12]], m[sigma[s + 13]])
        _g(v, 3, 4, 9, 14, m[sigma[s + 14]], m[sigma[s + 15]])
    for i in range(8):
        h[i] ^= v[i] ^ v[i + 8]


def blake2b8(data: MutPointer[UInt8, MutUntrackedOrigin], n: Int) -> UInt64:
    """The 8-byte BLAKE2b digest of n bytes, read as a big-endian integer."""
    var h = List[UInt64](length=8, fill=0)
    var iv = _iv()
    var sigma = _sigma()
    for i in range(8):
        h[i] = iv[i]
    h[0] ^= 0x01010000 ^ 8
    var block = List[UInt8](length=128, fill=0)
    var off = 0
    var t: UInt64 = 0
    while n - off > 128:
        for k in range(128):
            block[k] = data[off + k]
        off += 128
        t += 128
        _compress(h, block, t, False, iv, sigma)
    for k in range(128):
        block[k] = data[off + k] if off + k < n else UInt8(0)
    t += UInt64(n - off)
    _compress(h, block, t, True, iv, sigma)
    # the digest's 8 bytes are h[0] little-endian; read big-endian
    var x = h[0]
    var out: UInt64 = 0
    for k in range(8):
        out = (out << 8) | ((x >> UInt64(8 * k)) & 0xFF)
    return out
