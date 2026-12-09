// SPDX-FileCopyrightText: 2026 Andrew Hendel
// SPDX-License-Identifier: Apache-2.0
//
// Replays the shared cases in tests/cases through whowhen.hpp and libwhowhen: for each case
// directory, reads table.csv and args.json, calls whowhen::report_json, and compares the report
// with expected.json structurally and exactly (same keys in the same order, equal strings, equal
// numbers; every float is an exact "f64:<hex>" string, so equal strings are equal bits). The
// printed report ("text") is part of the report, and whowhen::report_text must read it back.
//
//   WHOWHEN_LIB=.../libwhowhen.dylib MOJOLEARN_CORE_LIB=.../libmojolearn_core.dylib \
//     run_cases /path/to/whowhen/tests/cases
//
// The CSV is read as pandas.read_csv reads it for these cases: a column whose non-missing cells
// are all integers (and none missing) is integer, one whose non-missing cells all parse fully as
// numbers is numeric (missing -> NaN), the columns args.json lists in "datetime_columns" are ISO
// "YYYY-MM-DD[THH:MM:SS[.fffffffff]]" times read as UTC, and every other column is text. Cells
// pandas reads as missing by default ("", "NA", "NaN", "nan", "null", ...) are missing.
// Numbers are parsed with strtod (correctly rounded); pandas' default float parser is not
// guaranteed correctly rounded, so a one-ulp difference there would show as a mismatch.

#include <whowhen.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ------------------------------------------------------------------------------------------------
// A minimal JSON reader: objects (keys kept in order), arrays, strings, numbers, true/false/null.

struct J {
  enum Type { Null, Bool, Num, Str, Arr, Obj } t = Null;
  bool b = false;
  double n = 0;
  std::string s;                 // Str: the text; Num: the number as written
  std::vector<J> a;              // Arr: the items; Obj: the values
  std::vector<std::string> k;    // Obj: the keys

  const J* get(const std::string& key) const {
    for (size_t i = 0; i < k.size(); ++i) {
      if (k[i] == key) return &a[i];
    }
    return nullptr;
  }
};

class Reader {
 public:
  explicit Reader(const std::string& text) : x_(text) {}

  J parse() {
    J v = value();
    ws();
    if (i_ != x_.size()) error("text after the JSON value");
    return v;
  }

 private:
  [[noreturn]] void error(const std::string& what) {
    throw std::runtime_error("JSON: " + what + " at byte " + std::to_string(i_));
  }
  void ws() {
    while (i_ < x_.size() && (x_[i_] == ' ' || x_[i_] == '\n' || x_[i_] == '\r' || x_[i_] == '\t')) ++i_;
  }
  bool lit(const char* w) {
    size_t n = std::strlen(w);
    if (x_.compare(i_, n, w) == 0) {
      i_ += n;
      return true;
    }
    return false;
  }
  J value() {
    ws();
    if (i_ >= x_.size()) error("unexpected end");
    J v;
    char c = x_[i_];
    if (c == '{') {
      v.t = J::Obj;
      ++i_;
      ws();
      if (i_ < x_.size() && x_[i_] == '}') { ++i_; return v; }
      for (;;) {
        ws();
        if (i_ >= x_.size() || x_[i_] != '"') error("expected a key");
        v.k.push_back(str());
        ws();
        if (i_ >= x_.size() || x_[i_] != ':') error("expected ':'");
        ++i_;
        v.a.push_back(value());
        ws();
        if (i_ < x_.size() && x_[i_] == ',') { ++i_; continue; }
        if (i_ < x_.size() && x_[i_] == '}') { ++i_; return v; }
        error("expected ',' or '}'");
      }
    }
    if (c == '[') {
      v.t = J::Arr;
      ++i_;
      ws();
      if (i_ < x_.size() && x_[i_] == ']') { ++i_; return v; }
      for (;;) {
        v.a.push_back(value());
        ws();
        if (i_ < x_.size() && x_[i_] == ',') { ++i_; continue; }
        if (i_ < x_.size() && x_[i_] == ']') { ++i_; return v; }
        error("expected ',' or ']'");
      }
    }
    if (c == '"') { v.t = J::Str; v.s = str(); return v; }
    if (lit("true")) { v.t = J::Bool; v.b = true; return v; }
    if (lit("false")) { v.t = J::Bool; return v; }
    if (lit("null")) return v;
    if (lit("NaN")) { v.t = J::Num; v.s = "NaN"; v.n = std::nan(""); return v; }
    if (lit("Infinity")) { v.t = J::Num; v.s = "Infinity"; v.n = HUGE_VAL; return v; }
    if (lit("-Infinity")) { v.t = J::Num; v.s = "-Infinity"; v.n = -HUGE_VAL; return v; }
    size_t b = i_;
    while (i_ < x_.size() && std::strchr("+-0123456789.eE", x_[i_]) && x_[i_] != '\0') ++i_;
    if (i_ == b) error("unexpected character");
    v.t = J::Num;
    v.s = x_.substr(b, i_ - b);
    char* end = nullptr;
    v.n = std::strtod(v.s.c_str(), &end);
    if (*end != '\0') error("bad number " + v.s);
    return v;
  }
  unsigned hex4() {
    if (i_ + 4 > x_.size()) error("short \\u escape");
    unsigned u = 0;
    for (int j = 0; j < 4; ++j) {
      char c = x_[i_++];
      u <<= 4;
      if (c >= '0' && c <= '9') u |= static_cast<unsigned>(c - '0');
      else if (c >= 'a' && c <= 'f') u |= static_cast<unsigned>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') u |= static_cast<unsigned>(c - 'A' + 10);
      else error("bad \\u escape");
    }
    return u;
  }
  static void utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) {
      out += static_cast<char>(cp);
    } else if (cp < 0x800) {
      out += static_cast<char>(0xC0 | (cp >> 6));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      out += static_cast<char>(0xE0 | (cp >> 12));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (cp >> 18));
      out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (cp & 0x3F));
    }
  }
  std::string str() {
    ++i_;  // opening quote
    std::string out;
    for (;;) {
      if (i_ >= x_.size()) error("unterminated string");
      char c = x_[i_++];
      if (c == '"') return out;
      if (c != '\\') { out += c; continue; }
      if (i_ >= x_.size()) error("unterminated escape");
      char e = x_[i_++];
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          unsigned u = hex4();
          if (u >= 0xD800 && u <= 0xDBFF && x_.compare(i_, 2, "\\u") == 0) {
            i_ += 2;
            unsigned lo = hex4();
            if (lo < 0xDC00 || lo > 0xDFFF) error("bad surrogate pair");
            u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
          }
          utf8(out, u);
          break;
        }
        default: error("bad escape");
      }
    }
  }

  const std::string& x_;
  size_t i_ = 0;
};

// Structural, exact comparison; on a difference, `why` names the path.
static bool same(const J& a, const J& b, const std::string& path, std::string& why) {
  auto differ = [&](const std::string& what) {
    why = (path.empty() ? "/" : path) + ": " + what;
    return false;
  };
  if (a.t != b.t) return differ("types differ");
  switch (a.t) {
    case J::Null: return true;
    case J::Bool: return a.b == b.b ? true : differ("booleans differ");
    case J::Num:
      if ((std::isnan(a.n) && std::isnan(b.n)) ||
          (a.n == b.n && std::signbit(a.n) == std::signbit(b.n))) {
        return true;
      }
      return differ("numbers differ: " + a.s + " vs " + b.s);
    case J::Str: return a.s == b.s ? true : differ("strings differ: \"" + a.s + "\" vs \"" + b.s + "\"");
    case J::Arr:
      if (a.a.size() != b.a.size()) {
        return differ("array lengths differ: " + std::to_string(a.a.size()) + " vs " + std::to_string(b.a.size()));
      }
      for (size_t i = 0; i < a.a.size(); ++i) {
        if (!same(a.a[i], b.a[i], path + "/" + std::to_string(i), why)) return false;
      }
      return true;
    case J::Obj:
      if (a.k != b.k) {
        std::string ka, kb;
        for (const auto& s : a.k) ka += s + " ";
        for (const auto& s : b.k) kb += s + " ";
        return differ("keys differ: [" + ka + "] vs [" + kb + "]");
      }
      for (size_t i = 0; i < a.a.size(); ++i) {
        if (!same(a.a[i], b.a[i], path + "/" + a.k[i], why)) return false;
      }
      return true;
  }
  return true;
}

// Every "f64:" string decodes, and encodes back to the same text; returns how many there were.
static size_t check_f64(const J& v) {
  size_t n = 0;
  if (v.t == J::Str && v.s.size() == 20 && v.s.compare(0, 4, "f64:") == 0) {
    double d = whowhen::decode_f64(v.s);
    if (whowhen::encode_f64(d) != v.s) throw std::runtime_error("f64 round trip failed for " + v.s);
    return 1;
  }
  for (const auto& x : v.a) n += check_f64(x);
  return n;
}

// ------------------------------------------------------------------------------------------------
// CSV.

static std::vector<std::vector<std::string>> read_csv(const std::string& text) {
  std::vector<std::vector<std::string>> rows;
  std::vector<std::string> row;
  std::string cell;
  bool quoted = false, any = false;
  for (size_t i = 0; i < text.size(); ++i) {
    char c = text[i];
    if (quoted) {
      if (c == '"') {
        if (i + 1 < text.size() && text[i + 1] == '"') { cell += '"'; ++i; }
        else quoted = false;
      } else {
        cell += c;
      }
      continue;
    }
    if (c == '"') { quoted = true; any = true; }
    else if (c == ',') { row.push_back(cell); cell.clear(); any = true; }
    else if (c == '\r') { }
    else if (c == '\n') {
      if (any || !cell.empty()) { row.push_back(cell); rows.push_back(row); }
      row.clear(); cell.clear(); any = false;
    } else { cell += c; any = true; }
  }
  if (any || !cell.empty()) { row.push_back(cell); rows.push_back(row); }
  return rows;
}

static bool is_missing(const std::string& s) {
  static const char* na[] = {"", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
                             "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None",
                             "n/a", "nan", "null"};
  for (const char* m : na) {
    if (s == m) return true;
  }
  return false;
}

static bool parse_int(const std::string& s, int64_t& out) {
  size_t i = (s[0] == '+' || s[0] == '-') ? 1 : 0;
  if (i >= s.size()) return false;
  for (size_t k = i; k < s.size(); ++k) {
    if (!std::isdigit(static_cast<unsigned char>(s[k]))) return false;
  }
  errno = 0;
  char* end = nullptr;
  long long v = std::strtoll(s.c_str(), &end, 10);
  if (errno == ERANGE || *end != '\0') return false;
  out = v;
  return true;
}

static bool parse_num(const std::string& s, double& out) {
  char* end = nullptr;
  out = std::strtod(s.c_str(), &end);
  return end != s.c_str() && *end == '\0';
}

static int64_t days_from_civil(int64_t y, int m, int d) {
  y -= m <= 2;
  const int64_t era = (y >= 0 ? y : y - 399) / 400;
  const int64_t yoe = y - era * 400;
  const int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  const int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097 + doe - 719468;
}

// "YYYY-MM-DD[(T| )HH:MM[:SS[.fffffffff]]][Z]" as UTC -> exact nanoseconds since 1970-01-01.
static int64_t parse_iso_ns(const std::string& s) {
  auto bad = [&]() -> int64_t { throw std::runtime_error("not an ISO 8601 time: '" + s + "'"); };
  auto num = [&](size_t at, size_t len) -> int64_t {
    if (at + len > s.size()) bad();
    int64_t v = 0;
    for (size_t k = at; k < at + len; ++k) {
      if (!std::isdigit(static_cast<unsigned char>(s[k]))) bad();
      v = v * 10 + (s[k] - '0');
    }
    return v;
  };
  if (s.size() < 10 || s[4] != '-' || s[7] != '-') bad();
  int64_t y = num(0, 4), mo = num(5, 2), d = num(8, 2), h = 0, mi = 0, sec = 0, frac = 0;
  size_t i = 10;
  if (i < s.size() && (s[i] == 'T' || s[i] == ' ')) {
    h = num(i + 1, 2);
    if (i + 3 >= s.size() || s[i + 3] != ':') bad();
    mi = num(i + 4, 2);
    i += 6;
    if (i < s.size() && s[i] == ':') {
      sec = num(i + 1, 2);
      i += 3;
      if (i < s.size() && s[i] == '.') {
        size_t b = ++i;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
        size_t len = i - b;
        if (len == 0 || len > 9) bad();
        frac = num(b, len);
        for (size_t k = len; k < 9; ++k) frac *= 10;
      }
    }
  }
  if (i < s.size() && s[i] == 'Z') ++i;
  if (i != s.size()) bad();
  static const int mdays[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  bool leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
  if (mo < 1 || mo > 12 || d < 1 || d > mdays[mo - 1] + (mo == 2 && leap) || h > 23 || mi > 59 || sec > 59) bad();
  const int64_t days = days_from_civil(y, static_cast<int>(mo), static_cast<int>(d));
  const int64_t secs = days * 86400 + h * 3600 + mi * 60 + sec;
  // pandas' datetime64[ns] range is about 1677-09-21 .. 2262-04-11.
  if (secs <= -9223372036LL || secs >= 9223372036LL) {
    throw std::runtime_error("time out of the nanosecond range: '" + s + "'");
  }
  return secs * 1000000000LL + frac;
}

static whowhen::Table table_from_csv(const std::string& text, const std::vector<std::string>& dt_cols) {
  auto rows = read_csv(text);
  if (rows.empty()) throw std::runtime_error("table.csv is empty");
  const auto& head = rows[0];
  const size_t nr = rows.size() - 1;
  whowhen::Table t;
  for (size_t c = 0; c < head.size(); ++c) {
    std::vector<std::string> cells(nr);
    for (size_t r = 0; r < nr; ++r) {
      if (rows[r + 1].size() != head.size()) {
        throw std::runtime_error("table.csv row " + std::to_string(r + 2) + " has " +
                                 std::to_string(rows[r + 1].size()) + " cells");
      }
      cells[r] = rows[r + 1][c];
    }
    const std::string& name = head[c];
    if (std::find(dt_cols.begin(), dt_cols.end(), name) != dt_cols.end()) {
      std::vector<int64_t> v(nr);
      for (size_t r = 0; r < nr; ++r) v[r] = is_missing(cells[r]) ? whowhen::kNaT : parse_iso_ns(cells[r]);
      t.add_datetime_ns(name, std::move(v));
      continue;
    }
    bool all_int = true, all_num = true, any_missing = false;
    std::vector<int64_t> iv(nr);
    std::vector<double> dv(nr);
    for (size_t r = 0; r < nr; ++r) {
      if (is_missing(cells[r])) {
        any_missing = true;
        dv[r] = std::nan("");
        continue;
      }
      if (all_int && !parse_int(cells[r], iv[r])) all_int = false;
      if (!parse_num(cells[r], dv[r])) { all_num = false; break; }
    }
    if (all_num && all_int && !any_missing && nr > 0) {
      t.add_integer(name, std::move(iv));
    } else if (all_num) {
      t.add_numeric(name, std::move(dv));
    } else {
      std::vector<std::optional<std::string>> tv(nr);
      for (size_t r = 0; r < nr; ++r) {
        if (!is_missing(cells[r])) tv[r] = cells[r];
      }
      t.add_text(name, std::move(tv));
    }
  }
  return t;
}

// ------------------------------------------------------------------------------------------------

static std::string slurp(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p.string());
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static std::vector<std::string> strings(const J& v, const std::string& what) {
  if (v.t != J::Arr) throw std::runtime_error(what + " is not a list");
  std::vector<std::string> out;
  for (const auto& x : v.a) {
    if (x.t != J::Str) throw std::runtime_error(what + " holds a non-string");
    out.push_back(x.s);
  }
  return out;
}

static bool run_case(const fs::path& dir, std::string& why) {
  const J args = Reader(slurp(dir / "args.json")).parse();
  const J expected = Reader(slurp(dir / "expected.json")).parse();
  std::vector<std::string> dt_cols;
  if (const J* d = args.get("datetime_columns")) dt_cols = strings(*d, "datetime_columns");
  whowhen::Table t = table_from_csv(slurp(dir / "table.csv"), dt_cols);
  auto name_of = [&](const char* key) -> std::string {
    const J* v = args.get(key);
    return (v && v->t == J::Str) ? v->s : std::string();
  };
  t.set_unit(name_of("unit")).set_time(name_of("time")).set_event(name_of("event"));

  whowhen::Options o;
  if (const J* f = args.get("features")) {
    if (f->t == J::Arr) {
      o.features = strings(*f, "features");
    } else if (f->t == J::Obj) {
      for (size_t i = 0; i < f->k.size(); ++i) o.feature_sets.emplace_back(f->k[i], strings(f->a[i], "features." + f->k[i]));
    }
  }
  if (const J* h = args.get("horizon")) {
    if (h->t == J::Str) o.horizon_string = h->s;   // the core reads it ("12h", or a number)
    else if (h->t == J::Num) o.horizon = h->n;
  }
  if (const J* v = args.get("repeats")) o.repeats = static_cast<int>(v->n);
  if (const J* v = args.get("n_pairs")) o.n_pairs = static_cast<int>(v->n);
  if (const J* v = args.get("random")) o.random = v->b;
  if (const J* v = args.get("seed")) o.seed = static_cast<uint64_t>(std::strtoull(v->s.c_str(), nullptr, 10));

  const std::string text = whowhen::report_json(t, o);
  const J got = Reader(text).parse();
  check_f64(got);
  const J* gt = got.get("text");
  if (gt && gt->t == J::Str && whowhen::report_text(text) != gt->s) {
    why = "report_text differs from the \"text\" member";
    return false;
  }
  if (!same(got, expected, "", why)) {
    const J* mv = args.get("mojolearn_version");
    const J* sc = got.get("scorer");
    const J* pr = sc ? sc->get("params") : nullptr;
    const J* gv = pr ? pr->get("version") : nullptr;
    if (mv && gv && mv->t == J::Str && gv->t == J::Str && mv->s != gv->s) {
      why += " (the cases were made with mojolearn " + mv->s + ", this core reports " + gv->s + ")";
    }
    return false;
  }
  return true;
}

// The helpers that need no library.
static int self_checks() {
  int bad = 0;
  auto expect = [&](bool ok, const std::string& what) {
    if (!ok) { std::printf("FAIL helper: %s\n", what.c_str()); ++bad; }
  };
  expect(whowhen::report_text("{\"a\": [1, {\"b\": \"]}\"}], \"c\": \"f64:3ff0000000000000\", "
                              "\"text\": \"x\\ty\\n\\\"q\\\" \\\\ \\u00e9 \\ud83d\\ude00\", \"d\": null}") ==
             "x\ty\n\"q\" \\ \xc3\xa9 \xf0\x9f\x98\x80",
         "report_text unescapes");
  {
    bool threw = false;
    try { whowhen::report_text("{\"scorer\": {\"text\": \"inner\"}}"); } catch (const std::runtime_error&) { threw = true; }
    expect(threw, "report_text reads only the top-level member");
  }
  expect(whowhen::py_repr(17.0) == "17.0", "repr 17.0");
  expect(whowhen::py_repr(0.1) == "0.1", "repr 0.1");
  expect(whowhen::py_repr(-2.5) == "-2.5", "repr -2.5");
  expect(whowhen::py_repr(1e16) == "1e+16", "repr 1e16");
  expect(whowhen::py_repr(1234567890123456.0) == "1234567890123456.0", "repr 1234567890123456.0");
  expect(whowhen::py_repr(0.0001) == "0.0001", "repr 0.0001");
  expect(whowhen::py_repr(1.5e-05) == "1.5e-05", "repr 1.5e-05");
  expect(whowhen::py_repr(1.0 / 3.0) == "0.3333333333333333", "repr 1/3");
  expect(whowhen::py_repr(123456789012345678.0) == "1.2345678901234568e+17", "repr 1.2345678901234568e+17");
  expect(whowhen::decode_f64("f64:3fa999999999999a") == 0.05, "decode 0.05");
  expect(whowhen::encode_f64(whowhen::decode_f64("f64:42b3a52453c00000")) == "f64:42b3a52453c00000", "f64 round trip");
  const int64_t S = 1000000000LL;
  expect(parse_iso_ns("2024-01-02T12:00:00") == (19724LL * 86400 + 12 * 3600) * S, "ISO 2024-01-02T12:00:00");
  expect(parse_iso_ns("1970-01-01T00:00:00") == 0, "ISO epoch");
  expect(parse_iso_ns("1969-12-31T23:59:59") == -S, "ISO before epoch");
  if (!bad) std::printf("PASS helpers\n");
  return bad;
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <whowhen>/tests/cases\n", argv[0]);
    return 2;
  }
  int failures = self_checks();
  {  // the core's citation: the paper's arXiv DOI and a software entry with the version
    const std::string c = whowhen::cite();
    const bool ok = c.find("doi           = {10.48550/arXiv.2611.34493}") != std::string::npos &&
                    c.find("@software{whowhen_software,") != std::string::npos &&
                    c.find("@VERSION@") == std::string::npos;
    std::printf("%s cite\n", ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
  }
  std::vector<fs::path> dirs;
  for (const auto& e : fs::directory_iterator(argv[1])) {
    if (e.is_directory() && fs::exists(e.path() / "args.json")) dirs.push_back(e.path());
  }
  std::sort(dirs.begin(), dirs.end());
  if (dirs.empty()) {
    std::printf("FAIL no cases under %s\n", argv[1]);
    return 1;
  }
  for (const auto& d : dirs) {
    std::string why;
    bool ok = false;
    try {
      ok = run_case(d, why);
    } catch (const std::exception& e) {
      why = e.what();
    }
    std::printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", d.filename().string().c_str(), ok ? "" : ": ", ok ? "" : why.c_str());
    if (!ok) ++failures;
  }
  return failures ? 1 : 0;
}
