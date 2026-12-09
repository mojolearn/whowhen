# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""A forecast horizon as the user writes it, read once for every language.

For a datetime time column: a duration such as "12h", "90min", "45s", "30D", "2W", "1.5h", "1h30min",
"500ms", "10us", "100ns" or "2 hours", read as pandas.Timedelta reads it, to exact nanoseconds
(a fraction finer than a nanosecond is rounded half-even; pandas computes those in floating point,
so it can differ in the last nanosecond). Months and years are refused, in pandas' words: their length
varies. For a numeric time column: a number, as Python's float() reads it.
"""


def _unit_ns(u: String) raises -> Int:
    if u == "M" or u == "Y" or u == "y":
        raise Error("ValueError: Units 'M', 'Y' and 'y' do not represent unambiguous timedelta values and are not "
                    + "supported.")
    var ns: List[String] = ["ns", "nano", "nanos", "nanosecond", "nanoseconds"]
    var us: List[String] = ["us", "µs", "micro", "micros", "microsecond", "microseconds"]
    var ms: List[String] = ["ms", "milli", "millis", "millisecond", "milliseconds"]
    var s: List[String] = ["s", "sec", "second", "seconds"]
    var mi: List[String] = ["m", "min", "minute", "minutes"]
    var h: List[String] = ["h", "H", "hr", "hour", "hours"]
    var d: List[String] = ["D", "d", "day", "days"]
    var w: List[String] = ["W", "w", "week", "weeks"]
    for x in ns:
        if u == x:
            return 1
    for x in us:
        if u == x:
            return 1000
    for x in ms:
        if u == x:
            return 1000000
    for x in s:
        if u == x:
            return 1000000000
    for x in mi:
        if u == x:
            return 60 * 1000000000
    for x in h:
        if u == x:
            return 3600 * 1000000000
    for x in d:
        if u == x:
            return 86400 * 1000000000
    for x in w:
        if u == x:
            return 7 * 86400 * 1000000000
    raise Error("ValueError: invalid unit abbreviation: " + u)


def duration_ns(text: String) raises -> Int:
    """A duration's exact length in nanoseconds."""
    var b = text.as_bytes()
    var n = len(b)
    var i = 0
    var total = 0
    var neg = False
    var any_part = False
    while i < n and b[i] == 32:
        i += 1
    if i < n and (b[i] == 45 or b[i] == 43):
        neg = b[i] == 45
        i += 1
    while i < n:
        while i < n and b[i] == 32:
            i += 1
        if i >= n:
            break
        var ip = 0
        var frac = List[Int]()
        var digits = 0
        while i < n and b[i] >= 48 and b[i] <= 57:
            ip = ip * 10 + Int(b[i] - 48)
            i += 1
            digits += 1
        if i < n and b[i] == 46:
            i += 1
            while i < n and b[i] >= 48 and b[i] <= 57:
                frac.append(Int(b[i] - 48))
                i += 1
                digits += 1
        if digits == 0:
            raise Error("ValueError: unit abbreviation w/o a number")
        while i < n and b[i] == 32:
            i += 1
        var u = String("")
        while i < n and not (b[i] >= 48 and b[i] <= 57) and b[i] != 32 and b[i] != 46:
            u += String(unsafe_from_utf8=b[i : i + 1])
            i += 1
        if u.byte_length() == 0:
            raise Error("ValueError: a duration needs a unit, for example '6h' or '30D'; got '" + text + "'")
        var un = _unit_ns(u)
        var part = ip * un
        # the fraction times the unit, exactly, rounded half-even to a nanosecond
        var num = 0
        var den = 1
        for f in frac:
            num = num * 10 + f
            den *= 10
            if den > 1000000000000000000 // 10:
                break
        var q = (num * un) // den if den > 1 else 0
        if den > 1:
            var r = (num * un) % den
            if 2 * r > den or (2 * r == den and q % 2 == 1):
                q += 1
        total += part + q
        any_part = True
    if not any_part:
        raise Error("ValueError: an empty horizon")
    return -total if neg else total


def number(text: String) raises -> Float64:
    """Python's float(text) for a plain decimal number."""
    var t = String(text.strip())
    var b = t.as_bytes()
    var ok = len(b) > 0
    var seen_digit = False
    for i in range(len(b)):
        var c = b[i]
        if c >= 48 and c <= 57:
            seen_digit = True
        elif c == 46 or c == 101 or c == 69 or ((c == 45 or c == 43) and (i == 0 or b[i - 1] == 101 or b[i - 1] == 69)):
            pass
        else:
            ok = False
    if not ok or not seen_digit:
        raise Error("ValueError: could not convert string to float: '" + text + "'")
    return atof(t)
