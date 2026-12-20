"""Fastest run-length encoder.

The whole line is packed into one big integer, one byte per letter
(little-endian), so Python's C bigint arithmetic processes every
position in parallel, lane by lane.  A lane value stays below 256 in
every intermediate below, so no carry ever crosses a lane boundary.

  a01    lane = 1 where data[i] == data[i+1]   (the run continues)
  start  lane = 1 where a run starts
  Ck     lane = 1 where the remaining run length is > k
  S_m    lane = C1 + C2 + ... + Cm = min(remaining length - 1, m)

S_m is built by doubling (S2 -> S4 -> S8 -> S10) instead of adding
one Ck at a time:  S_{2m}[i] = S_m[i] + (S_m[i+m] if C_m[i] else 0),
which is one shift, one mask and one add on the packed integer.

The answer is assembled as a template with two (or three) slots per
input position -- letter, tens digit, ones digit -- holding zero in
every slot that is not part of the answer, then one C-level
translate(delete=0) compacts it.  Runs of length >= 10 are rare in
most inputs, so when there are few of them the two-slot template is
used and those runs are patched with their true length afterwards;
when there are many, the three-slot template carries the tens digit
directly (extending S to S18 first if many runs reach length 11+).
"""

import os


def _patch(out, special_starts, start01, ge10_starts, n, width):
    """Replace the digit slots of the marked runs with true lengths.

    ``out`` holds ``width`` bytes per run (letter plus digit slots);
    the marked runs are exactly those whose placeholder digits may be
    wrong.  Segments between marked runs are copied once by join.
    """
    start_mask = start01.to_bytes(n, "little")
    special = special_starts.to_bytes(n, "little")
    ge10_mask = ge10_starts.to_bytes(n, "little") if ge10_starts else None
    parts = []
    prev_out = 0
    last = 0
    cum_starts = 0
    cum_ge10 = 0
    p = special.find(b"\x01")
    while p != -1:
        cum_starts += start_mask.count(1, last, p)
        if ge10_mask is not None:
            cum_ge10 += ge10_mask.count(1, last, p)
        last = p
        nxt = start_mask.find(b"\x01", p + 1)
        true_len = (n if nxt == -1 else nxt) - p
        off = 2 * cum_starts + cum_ge10
        parts.append(out[prev_out:off + 1])
        parts.append(str(true_len).encode())
        prev_out = off + width
        p = special.find(b"\x01", p + 1)
    parts.append(out[prev_out:])
    return b"".join(parts)


def encode(data):
    n = len(data)
    if n == 0:
        return b""
    x = int.from_bytes(data, "little")
    ones = int.from_bytes(b"\x01" * n, "little")
    low7 = ones * 127
    # Adjacent-equal mask: v lane is 0 exactly where data[i] == data[i+1].
    # ((v & 0x7f..) + 0x7f..) | v has its high bit set exactly where the
    # v lane is nonzero, with no carry between lanes.
    v = x ^ (x >> 8)
    a01 = ones - (((((v & low7) + low7) | v) >> 7) & ones)
    start01 = ones - (a01 << 8)
    if start01.bit_count() <= 2048:
        # Very few runs: walk the run starts directly.  This is the
        # single-huge-run case, where the packed machinery below would
        # spend its time on templates that are almost entirely zeros.
        start_mask = start01.to_bytes(n, "little")
        parts = []
        p = start_mask.find(b"\x01")
        while p != -1:
            nxt = start_mask.find(b"\x01", p + 1)
            end = n if nxt == -1 else nxt
            parts.append(data[p:p + 1] + str(end - p).encode())
            p = nxt
        return b"".join(parts)
    # Ck masks and S_m sums by doubling, stopping as soon as no run
    # continues that far (the common case for short runs).
    c2 = a01 & (a01 >> 8)
    s2 = a01 + c2
    s = s2
    c8 = 0
    s8 = 0
    ge10 = 0
    long11 = 0
    if c2:
        c4 = c2 & (c2 >> 16)
        s = s2 + ((s2 >> 16) & (c2 * 255))          # S4
        if c4:
            c8 = c4 & (c4 >> 32)
            s8 = s + ((s >> 32) & (c4 * 255))        # S8
            s = s8
            if c8:
                s = s8 + ((s2 >> 64) & (c8 * 255))   # S10
                ge10 = c8 & (a01 >> 64)              # C9: length >= 10
                long11 = c8 & (c2 >> 64)             # C10: length >= 11
    # Lane = '1' + min(remaining length - 1, 10) = '0' + capped length.
    total_ascii = ones * 49 + s
    start_ff = start01 * 255
    letters = (x & start_ff).to_bytes(n, "little")
    ge10_starts = ge10 & start01 if ge10 else 0
    ge10_count = ge10_starts.bit_count() if ge10_starts else 0
    if ge10_count <= 3000:
        digits = (total_ascii & start_ff).to_bytes(n, "little")
        out = bytearray(2 * n)
        out[0::2] = letters
        out[1::2] = digits
        out = out.translate(None, delete=b"\x00")
        if not ge10_count:
            return out
        return _patch(out, ge10_starts, start01, 0, n, 2)
    # Many runs of length >= 10: carry the tens digit in the template.
    long_starts = long11 & start01 if long11 else 0
    if long_starts and long_starts.bit_count() > 3000:
        # Many runs reach 11+ too: extend S to S18 so lengths up to 19
        # encode directly and only runs of 20+ need patching.
        c16 = c8 & (c8 >> 64)
        s16 = s8 + ((s8 >> 64) & (c8 * 255))
        s18 = s16 + ((s2 >> 128) & (c16 * 255))
        total_ascii = ones * 49 + s18
        c3 = c2 & (a01 >> 16)
        long19 = c16 & (c3 >> 128)                   # C19: length >= 20
        long_starts = long19 & start01 if long19 else 0
    digits = ((total_ascii - ge10 * 10) & start_ff).to_bytes(n, "little")
    tens = ((ge10 * 49) & start_ff).to_bytes(n, "little")
    out = bytearray(3 * n)
    out[0::3] = letters
    out[1::3] = tens
    out[2::3] = digits
    out = out.translate(None, delete=b"\x00")
    if not long_starts:
        return out
    return _patch(out, long_starts, start01, ge10_starts, n, 3)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(in_dir + "/" + name, "rb") as f:
        data = f.read()
    if data.endswith(b"\n"):
        data = data[:-1]
    if data.endswith(b"\r"):
        data = data[:-1]
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(out_dir + "/" + out_name, "wb") as f:
        f.write(encode(data))


main()
