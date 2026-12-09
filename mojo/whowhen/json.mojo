# SPDX-FileCopyrightText: 2026 Andrew Hendel
# SPDX-License-Identifier: Apache-2.0
"""JSON for the request an adapter sends and the report the core returns.

The writer writes every float as the string "f64:" + its IEEE-754 bits in 16 hex digits, so each
language reads back the very double the core computed (a decimal text round trip is not exact
in this toolchain, and JSON has no NaN). The parser reads the small request: objects, arrays,
strings, numbers, true, false, null.
"""
from std.collections.string import atof
from whowhen.util import bits_hex


struct Node(Copyable, Movable):
    """A parsed JSON value. kind: 0 null, 1 bool, 2 number, 3 string, 4 array, 5 object; an array's
    or object's members are node indices in `children` (an object's names in `keys`)."""

    var kind: Int
    var b: Bool
    var num: Float64
    var s: String
    var children: List[Int]
    var keys: List[String]

    def __init__(out self, kind: Int):
        self.kind = kind
        self.b = False
        self.num = 0.0
        self.s = String("")
        self.children = List[Int]()
        self.keys = List[String]()


struct Doc(Movable):
    var nodes: List[Node]

    def __init__(out self):
        self.nodes = List[Node]()

    def get(self, i: Int, key: String) -> Int:
        """The member `key` of object node i, or -1."""
        if i < 0 or self.nodes[i].kind != 5:
            return -1
        for q in range(len(self.nodes[i].keys)):
            if self.nodes[i].keys[q] == key:
                return self.nodes[i].children[q]
        return -1

    def missing(self, i: Int) -> Bool:
        return i < 0 or self.nodes[i].kind == 0


struct _Parser:
    var t: List[UInt8]
    var i: Int
    var doc: Doc

    def __init__(out self, text: String):
        self.t = List[UInt8]()
        for c in text.as_bytes():
            self.t.append(c)
        self.i = 0
        self.doc = Doc()

    def ws(mut self):
        while self.i < len(self.t) and (self.t[self.i] == 32 or self.t[self.i] == 9 or self.t[self.i] == 10
                                        or self.t[self.i] == 13):
            self.i += 1

    def expect(mut self, c: UInt8) raises:
        self.ws()
        if self.i >= len(self.t) or self.t[self.i] != c:
            raise Error("whowhen: malformed request JSON at byte " + String(self.i))
        self.i += 1

    def add(mut self, var n: Node) -> Int:
        self.doc.nodes.append(n^)
        return len(self.doc.nodes) - 1

    def value(mut self) raises -> Int:
        self.ws()
        if self.i >= len(self.t):
            raise Error("whowhen: malformed request JSON (ended early)")
        var c = self.t[self.i]
        if c == 123:  # {
            self.i += 1
            var me = self.add(Node(5))
            self.ws()
            if self.t[self.i] == 125:
                self.i += 1
                return me
            while True:
                self.ws()
                var k = self.string()
                self.expect(58)
                var v = self.value()
                self.doc.nodes[me].keys.append(k)
                self.doc.nodes[me].children.append(v)
                self.ws()
                if self.t[self.i] == 44:
                    self.i += 1
                    continue
                self.expect(125)
                return me
        if c == 91:  # [
            self.i += 1
            var me = self.add(Node(4))
            self.ws()
            if self.t[self.i] == 93:
                self.i += 1
                return me
            while True:
                var v = self.value()
                self.doc.nodes[me].children.append(v)
                self.ws()
                if self.t[self.i] == 44:
                    self.i += 1
                    continue
                self.expect(93)
                return me
        if c == 34:
            var n = Node(3)
            n.s = self.string()
            return self.add(n^)
        if c == 116:
            self.i += 4
            var n = Node(1)
            n.b = True
            return self.add(n^)
        if c == 102:
            self.i += 5
            return self.add(Node(1))
        if c == 110:
            self.i += 4
            return self.add(Node(0))
        return self.number()

    def number(mut self) raises -> Int:
        var start = self.i
        while self.i < len(self.t):
            var c = self.t[self.i]
            if (c >= 48 and c <= 57) or c == 45 or c == 43 or c == 46 or c == 101 or c == 69:
                self.i += 1
            else:
                break
        var txt = String("")
        for k in range(start, self.i):
            txt += chr(Int(self.t[k]))
        var n = Node(2)
        n.num = atof(txt)
        return self.add(n^)

    def string(mut self) raises -> String:
        self.ws()
        if self.t[self.i] != 34:
            raise Error("whowhen: malformed request JSON: a string expected at byte " + String(self.i))
        self.i += 1
        var out = List[UInt8]()
        while self.t[self.i] != 34:
            var c = self.t[self.i]
            if c == 92:
                self.i += 1
                var e = self.t[self.i]
                if e == 110:
                    out.append(10)
                elif e == 116:
                    out.append(9)
                elif e == 114:
                    out.append(13)
                elif e == 98:
                    out.append(8)
                elif e == 102:
                    out.append(12)
                elif e == 117:
                    var cp = 0
                    for k in range(4):
                        var h = Int(self.t[self.i + 1 + k])
                        cp = cp * 16 + (h - 48 if h <= 57 else (h - 87 if h >= 97 else h - 55))
                    self.i += 4
                    if cp >= 0xD800 and cp <= 0xDBFF and self.t[self.i + 1] == 92:
                        var lo = 0
                        for k in range(4):
                            var h = Int(self.t[self.i + 3 + k])
                            lo = lo * 16 + (h - 48 if h <= 57 else (h - 87 if h >= 97 else h - 55))
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                        self.i += 6
                    _utf8(out, cp)
                else:
                    out.append(e)
                self.i += 1
                continue
            out.append(c)
            self.i += 1
        self.i += 1
        return String(unsafe_from_utf8=Span(out))


def _utf8(mut out: List[UInt8], cp: Int):
    if cp < 0x80:
        out.append(UInt8(cp))
    elif cp < 0x800:
        out.append(UInt8(0xC0 | (cp >> 6)))
        out.append(UInt8(0x80 | (cp & 0x3F)))
    elif cp < 0x10000:
        out.append(UInt8(0xE0 | (cp >> 12)))
        out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        out.append(UInt8(0x80 | (cp & 0x3F)))
    else:
        out.append(UInt8(0xF0 | (cp >> 18)))
        out.append(UInt8(0x80 | ((cp >> 12) & 0x3F)))
        out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        out.append(UInt8(0x80 | (cp & 0x3F)))


def parse(text: String) raises -> Doc:
    """The request as a node list; the root is node 0."""
    var p = _Parser(text)
    _ = p.value()
    var d = Doc()
    d.nodes = p.doc.nodes.copy()
    return d^


# ------------------------------------------------------------------ writer


def jstr(s: String) -> String:
    var out = String("\"")
    for c in s.as_bytes():
        if c == 34:
            out += "\\\""
        elif c == 92:
            out += "\\\\"
        elif c == 10:
            out += "\\n"
        elif c == 13:
            out += "\\r"
        elif c == 9:
            out += "\\t"
        elif c < 32:
            comptime hexd = "0123456789abcdef"
            out += "\\u00"
            out += String(hexd[byte=Int(c >> 4)])
            out += String(hexd[byte=Int(c & 15)])
        else:
            out += String(unsafe_from_utf8=Span([c]))
    out += "\""
    return out^


def jnum(x: Float64) -> String:
    return "\"f64:" + bits_hex(x) + "\""


def jint(x: Int) -> String:
    return String(x)


def jbool(x: Bool) -> String:
    return "true" if x else "false"


struct Obj(Movable):
    """An object being written, members in insertion order."""

    var parts: List[String]

    def __init__(out self):
        self.parts = List[String]()

    def raw(mut self, key: String, value: String):
        self.parts.append(jstr(key) + ":" + value)

    def num(mut self, key: String, x: Float64):
        self.raw(key, jnum(x))

    def int(mut self, key: String, x: Int):
        self.raw(key, jint(x))

    def str(mut self, key: String, x: String):
        self.raw(key, jstr(x))

    def bool(mut self, key: String, x: Bool):
        self.raw(key, jbool(x))

    def null(mut self, key: String):
        self.raw(key, "null")

    def text(self) -> String:
        var out = String("{")
        for i in range(len(self.parts)):
            if i > 0:
                out += ","
            out += self.parts[i]
        out += "}"
        return out^


def jarray(items: List[String]) -> String:
    var out = String("[")
    for i in range(len(items)):
        if i > 0:
            out += ","
        out += items[i]
    out += "]"
    return out^


def jstrs(items: List[String]) -> String:
    var q = List[String]()
    for s in items:
        q.append(jstr(s))
    return jarray(q)
