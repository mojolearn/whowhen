// SPDX-License-Identifier: Apache-2.0
//
// whowhen.hpp -- the C++ front end of whowhen: a header-only C++17 wrapper over the compiled core
// libwhowhen (include/whowhen.h), which it loads at run time with dlopen.
//
//   whowhen::Table t;
//   t.add_text("patient_id", ids).add_numeric("hour", hours).add_numeric("hr", hr);
//   t.set_unit("patient_id").set_time("hour");
//   whowhen::Options o;
//   std::string report = whowhen::report_json(t, o);   // the core's report JSON
//
// The libraries are named by WHOWHEN_LIB (libwhowhen) and MOJOLEARN_CORE_LIB (libmojolearn_core),
// or passed explicitly to report_json.
//
// The wrapper builds the core's inputs as the Python adapter (src/whowhen/_native.py with
// src/whowhen/panel.py) and the R adapter (r/whowhen/R/inputs.R) build them, so the report is the
// same bit for bit:
//   - repeated (unit, time) rows are dropped, keeping the first, and the rest are stably sorted
//     by (unit, time) with missing times last; without a time column, stably sorted by unit;
//   - unit codes are numbered in sorted order of the unit values (numbers by value, text by its
//     UTF-8 bytes) and each label is the value as Python's str() writes it;
//   - every other column (not unit, time or event) goes over as float64 in the table's order:
//     numeric and integer columns as their values, text and datetime columns as codes numbered in
//     order of first appearance in the sorted table, a missing value as NaN;
//   - a datetime time column goes over as exact int64 nanoseconds since 1970-01-01 UTC.
//
// PLATFORM: POSIX only (dlopen). Windows is not supported.
// LOCALE: numbers are formatted and parsed with snprintf/strtod, so LC_NUMERIC must be "C" (the
// default of every C++ program that does not call setlocale).
// LIMITS:
//   - A double unit column is labelled with Python's repr (shortest digits that read back to the
//     same double, exponent form at 1e16 and above or below 1e-4). The shortest digits are found
//     as the correctly rounded p-digit form for the smallest p that reads back; in rare cases at a
//     power-of-two boundary Python can pick a different shortest string. Use integer or text unit
//     identifiers to be safe.
//   - Integer columns go over as float64, exact for |value| <= 2^53, as numpy converts them.
//   - Datetime unit columns are refused (Python would label them with Timestamp's str()).
//   - Text time columns are refused: parse them to nanoseconds and use add_datetime_ns.
#ifndef WHOWHEN_HPP
#define WHOWHEN_HPP

#if defined(_WIN32)
#error "whowhen.hpp: Windows is not supported; the wrapper loads libwhowhen with POSIX dlopen"
#endif

#include <dlfcn.h>

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace whowhen {

// The ABI version of include/whowhen.h this wrapper is written against.
inline constexpr int64_t kAbiVersion = 1;

// A missing value in a datetime column (numpy's NaT).
inline constexpr int64_t kNaT = std::numeric_limits<int64_t>::min();

namespace detail {

[[noreturn]] inline void fail(const char* kind, const std::string& msg) {
  throw std::runtime_error(std::string(kind) + ": " + msg);
}

inline std::string env(const char* name) {
  const char* v = std::getenv(name);
  return v ? std::string(v) : std::string();
}

inline std::string quoted(const std::string& s) { return "'" + s + "'"; }

// JSON string as Python's json.dumps writes it (ensure_ascii): non-ASCII as \uXXXX escapes,
// with surrogate pairs above U+FFFF. Text that is not valid UTF-8 is refused.
inline std::string json_str(std::string_view s) {
  std::string out = "\"";
  char buf[16];
  auto put_u = [&](unsigned u) {
    std::snprintf(buf, sizeof buf, "\\u%04x", u);
    out += buf;
  };
  for (size_t i = 0; i < s.size();) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        default:
          if (c < 0x20) put_u(c); else out += static_cast<char>(c);
      }
      ++i;
      continue;
    }
    // n = continuation bytes after the lead byte.
    int n = (c >= 0xC2 && c <= 0xDF) ? 1 : (c >= 0xE0 && c <= 0xEF) ? 2 : (c >= 0xF0 && c <= 0xF4) ? 3 : -1;
    if (n < 0 || i + static_cast<size_t>(n) >= s.size()) {
      fail("ValueError", "text is not valid UTF-8: " + std::string(s));
    }
    unsigned cp = c & (n == 1 ? 0x1F : n == 2 ? 0x0F : 0x07);
    for (int k = 1; k <= n; ++k) {
      unsigned char d = static_cast<unsigned char>(s[i + k]);
      if ((d & 0xC0) != 0x80) fail("ValueError", "text is not valid UTF-8: " + std::string(s));
      cp = (cp << 6) | (d & 0x3F);
    }
    if ((n == 2 && cp < 0x800) || (n == 3 && (cp < 0x10000 || cp > 0x10FFFF)) ||
        (cp >= 0xD800 && cp <= 0xDFFF)) {
      fail("ValueError", "text is not valid UTF-8: " + std::string(s));
    }
    if (cp >= 0x10000) {
      unsigned v = cp - 0x10000;
      put_u(0xD800 + (v >> 10));
      put_u(0xDC00 + (v & 0x3FF));
    } else {
      put_u(cp);
    }
    i += static_cast<size_t>(n) + 1;
  }
  out += "\"";
  return out;
}

using AbiFn = int64_t (*)();
using ReportFn = int64_t (*)(const char*, int64_t, int64_t, const int64_t*, const char*,
                             const int64_t*, int64_t, const void*, const double*,
                             const double* const*, int64_t, char**, int64_t*);
using FreeFn = int64_t (*)(char*);

struct Api {
  ReportFn report = nullptr;
  FreeFn free_text = nullptr;
};

// libwhowhen at `path`, loaded once per path and kept loaded (never dlclose'd).
inline Api load(const std::string& path) {
  static std::mutex mu;
  static std::map<std::string, Api> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(path);
  if (it != cache.end()) return it->second;
  if (path.empty()) {
    fail("OSError", "libwhowhen is not named: set WHOWHEN_LIB or pass its path to report_json");
  }
  void* h = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    const char* e = ::dlerror();
    fail("OSError", "cannot load libwhowhen from " + quoted(path) + ": " + (e ? e : "unknown"));
  }
  auto sym = [&](const char* name) {
    void* p = ::dlsym(h, name);
    if (!p) fail("OSError", path + " has no symbol " + name);
    return p;
  };
  auto abi = reinterpret_cast<AbiFn>(sym("whowhen_abi_version"));
  Api api;
  api.report = reinterpret_cast<ReportFn>(sym("whowhen_report"));
  api.free_text = reinterpret_cast<FreeFn>(sym("whowhen_free"));
  int64_t v = abi();
  if (v != kAbiVersion) {
    fail("RuntimeError", path + " has ABI " + std::to_string(v) + ", this wrapper needs " +
                             std::to_string(kAbiVersion));
  }
  cache.emplace(path, api);
  return api;
}

}  // namespace detail

// ------------------------------------------------------------------------------------------------
// Exact floats: the core writes every float as "f64:" and the 16 hex digits of its IEEE-754 bits.

inline std::string encode_f64(double x) {
  uint64_t bits;
  std::memcpy(&bits, &x, sizeof bits);
  char buf[24];
  std::snprintf(buf, sizeof buf, "f64:%016" PRIx64, bits);
  return buf;
}

inline double decode_f64(std::string_view s) {
  if (s.size() != 20 || s.substr(0, 4) != "f64:") {
    detail::fail("ValueError", "not an exact float (\"f64:\" and 16 hex digits): " + std::string(s));
  }
  uint64_t bits = 0;
  for (size_t i = 4; i < 20; ++i) {
    char c = s[i];
    unsigned d = 0;
    if (c >= '0' && c <= '9') d = static_cast<unsigned>(c - '0');
    else if (c >= 'a' && c <= 'f') d = static_cast<unsigned>(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F') d = static_cast<unsigned>(c - 'A' + 10);
    else detail::fail("ValueError", "not an exact float: " + std::string(s));
    bits = (bits << 4) | d;
  }
  double x;
  std::memcpy(&x, &bits, sizeof x);
  return x;
}

// Python's repr() of a float (what str() writes for a float unit value).
inline std::string py_repr(double v) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
  if (v == 0) return std::signbit(v) ? "-0.0" : "0.0";
  char buf[64];
  for (int p = 0; p <= 16; ++p) {
    std::snprintf(buf, sizeof buf, "%.*e", p, v);
    if (std::strtod(buf, nullptr) == v) break;
  }
  std::string s(buf);
  size_t epos = s.find_first_of("eE");
  std::string digits;
  for (size_t k = 0; k < epos; ++k) {
    if (std::isdigit(static_cast<unsigned char>(s[k]))) digits += s[k];
  }
  while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
  int e = std::atoi(s.c_str() + epos + 1);
  int decpt = e + 1;
  int nd = static_cast<int>(digits.size());
  std::string out = v < 0 ? "-" : "";
  if (decpt <= -4 || decpt > 16) {
    out += digits[0];
    if (nd > 1) out += "." + digits.substr(1);
    char eb[16];
    std::snprintf(eb, sizeof eb, "e%c%02d", e < 0 ? '-' : '+', e < 0 ? -e : e);
    out += eb;
  } else if (decpt <= 0) {
    out += "0." + std::string(static_cast<size_t>(-decpt), '0') + digits;
  } else if (decpt >= nd) {
    out += digits + std::string(static_cast<size_t>(decpt - nd), '0') + ".0";
  } else {
    out += digits.substr(0, static_cast<size_t>(decpt)) + "." +
           digits.substr(static_cast<size_t>(decpt));
  }
  return out;
}

// A duration as pandas.Timedelta reads it -> exact int64 nanoseconds. One or more
// <number><unit> parts with an optional sign ("45s", "90min", "12h", "30D", "2W", "250ms", "3us",
// "7ns", "1h30min", "1.5D"); units W, D, h, min (or m, T), s, ms, us, ns and their long names.
// Months and years are refused because their length varies. A fraction is resolved exactly to
// the nearest nanosecond (ties to even); pandas computes it in doubles, which agrees for any
// fraction that is a whole number of nanoseconds.
inline int64_t horizon_ns(std::string_view h) {
  const std::string orig(h);
  std::string s;
  for (char c : h) {
    if (!std::isspace(static_cast<unsigned char>(c))) s += c;
  }
  auto not_duration = [&]() {
    detail::fail("ValueError", "horizon " + detail::quoted(orig) +
                                   " is not a duration; write a number and a unit, for example "
                                   "'45s', '90min', '12h', '30D' or '2W'");
  };
  auto months = [&]() {
    detail::fail("ValueError", "horizon " + detail::quoted(orig) +
                                   ": months and years are refused because their length varies; "
                                   "give days or weeks, for example '30D'");
  };
  // Longest names first, so "min" is not read as "m" and "ms" is not read as "m" then "s".
  static const std::pair<const char*, int64_t> units[] = {
      {"milliseconds", 1000000},    {"microseconds", 1000},       {"millisecond", 1000000},
      {"microsecond", 1000},        {"nanoseconds", 1},           {"nanosecond", 1},
      {"minutes", 60000000000LL},   {"seconds", 1000000000LL},    {"minute", 60000000000LL},
      {"second", 1000000000LL},     {"millis", 1000000},          {"micros", 1000},
      {"weeks", 604800000000000LL}, {"hours", 3600000000000LL},   {"milli", 1000000},
      {"micro", 1000},              {"nanos", 1},                 {"week", 604800000000000LL},
      {"days", 86400000000000LL},   {"hour", 3600000000000LL},    {"mins", 60000000000LL},
      {"secs", 1000000000LL},       {"nano", 1},                  {"day", 86400000000000LL},
      {"hrs", 3600000000000LL},     {"min", 60000000000LL},       {"sec", 1000000000LL},
      {"hr", 3600000000000LL},      {"ms", 1000000},              {"us", 1000},
      {"ns", 1},                    {"W", 604800000000000LL},     {"w", 604800000000000LL},
      {"D", 86400000000000LL},      {"d", 86400000000000LL},      {"h", 3600000000000LL},
      {"H", 3600000000000LL},       {"T", 60000000000LL},         {"m", 60000000000LL},
      {"s", 1000000000LL},          {"S", 1000000000LL},          {"L", 1000000},
      {"U", 1000},                  {"N", 1},
  };
  size_t i = 0;
  bool neg = false;
  if (i < s.size() && (s[i] == '-' || s[i] == '+')) neg = s[i++] == '-';
  if (i >= s.size()) not_duration();
  __extension__ typedef __int128 i128;
  const i128 max = std::numeric_limits<int64_t>::max();
  i128 total = 0;
  while (i < s.size()) {
    std::string whole, frac;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) whole += s[i++];
    bool dot = i < s.size() && s[i] == '.';
    if (dot) {
      ++i;
      while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) frac += s[i++];
    }
    if (whole.empty() && frac.empty()) not_duration();
    std::string_view rest = std::string_view(s).substr(i);
    if (!rest.empty() && (rest[0] == 'M' || rest[0] == 'Y' || rest[0] == 'y' ||
                          rest.substr(0, 5) == "month" || rest.substr(0, 4) == "year")) {
      months();
    }
    int64_t mult = 0;
    for (const auto& u : units) {
      size_t n = std::strlen(u.first);
      if (rest.substr(0, n) == u.first) {
        mult = u.second;
        i += n;
        break;
      }
    }
    if (mult == 0) not_duration();
    while (whole.size() > 1 && whole[0] == '0') whole.erase(0, 1);
    if (whole.size() > 19) detail::fail("OverflowError", "horizon " + detail::quoted(orig) + " is too long");
    i128 part = 0;
    for (char c : whole) part = part * 10 + (c - '0');
    part *= mult;
    if (frac.size() > 18) frac.resize(18);
    if (!frac.empty()) {
      i128 f = 0, p10 = 1;
      for (char c : frac) {
        f = f * 10 + (c - '0');
        p10 *= 10;
      }
      i128 num = f * mult;
      i128 q = num / p10, r = num % p10;
      if (2 * r > p10 || (2 * r == p10 && (q & 1))) ++q;
      part += q;
    }
    total += part;
    if (total > max) detail::fail("OverflowError", "horizon " + detail::quoted(orig) + " is too long");
  }
  return static_cast<int64_t>(neg ? -total : total);
}

// ------------------------------------------------------------------------------------------------

// The table: columns added by name, then the unit, time and event columns chosen by name.
class Table {
 public:
  enum class Kind { numeric, integer, text, datetime };

  struct Column {
    std::string name;
    Kind kind;
    std::vector<double> num;                          // numeric: NaN = missing
    std::vector<int64_t> i64;                         // integer, or datetime ns (kNaT = missing)
    std::vector<std::optional<std::string>> text;     // text: nullopt = missing
    size_t size() const {
      return kind == Kind::numeric ? num.size() : kind == Kind::text ? text.size() : i64.size();
    }
  };

  // Floating-point values; NaN is missing.
  Table& add_numeric(std::string name, std::vector<double> values) {
    Column c{std::move(name), Kind::numeric, std::move(values), {}, {}};
    return add(std::move(c));
  }
  // Integer values (no missing; use add_numeric with NaN for an integer column with gaps, as
  // pandas does).
  Table& add_integer(std::string name, std::vector<int64_t> values) {
    Column c{std::move(name), Kind::integer, {}, std::move(values), {}};
    return add(std::move(c));
  }
  // UTF-8 text; std::nullopt is missing.
  Table& add_text(std::string name, std::vector<std::optional<std::string>> values) {
    Column c{std::move(name), Kind::text, {}, {}, std::move(values)};
    return add(std::move(c));
  }
  // Nanoseconds since 1970-01-01 UTC; kNaT (INT64_MIN) is missing.
  Table& add_datetime_ns(std::string name, std::vector<int64_t> values) {
    Column c{std::move(name), Kind::datetime, {}, std::move(values), {}};
    return add(std::move(c));
  }

  Table& set_unit(std::string name) { unit_ = std::move(name); return *this; }
  // An empty name means no time column (no event column).
  Table& set_time(std::string name) { time_ = std::move(name); return *this; }
  Table& set_event(std::string name) { event_ = std::move(name); return *this; }

  const std::string& unit() const { return unit_; }
  const std::string& time() const { return time_; }
  const std::string& event() const { return event_; }
  const std::vector<Column>& columns() const { return cols_; }
  size_t n_rows() const { return cols_.empty() ? 0 : cols_[0].size(); }

  const Column* find(const std::string& name) const {
    for (const auto& c : cols_) {
      if (c.name == name) return &c;
    }
    return nullptr;
  }

 private:
  Table& add(Column c) {
    if (find(c.name)) detail::fail("ValueError", "column " + detail::quoted(c.name) + " is added twice");
    if (!cols_.empty() && c.size() != n_rows()) {
      detail::fail("ValueError", "column " + detail::quoted(c.name) + " has " +
                                     std::to_string(c.size()) + " rows, the table has " +
                                     std::to_string(n_rows()));
    }
    cols_.push_back(std::move(c));
    return *this;
  }

  std::vector<Column> cols_;
  std::string unit_, time_, event_;
};

// What to run. feature_sets non-empty: named sets of columns, in that order (features must then
// be unset). features {"whowhenall"}: every column, ranked by importance. horizon: in the time
// column's scale (nanoseconds for a datetime time column); when unset and horizon_text is given,
// horizon_text is read as a duration ("12h", via horizon_ns) for a datetime time column or as a
// number otherwise. horizon_text is shown in the report; when empty it is Python's repr of horizon.
struct Options {
  std::optional<std::vector<std::string>> features;
  std::vector<std::pair<std::string, std::vector<std::string>>> feature_sets;
  std::optional<double> horizon;
  std::string horizon_text;
  int repeats = 3;
  bool random = false;
  uint64_t seed = 0;
  int n_pairs = 20000;
};

namespace detail {

inline const Table::Column& need(const Table& t, const std::string& name) {
  const Table::Column* c = t.find(name);
  if (!c) fail("KeyError", "column " + quoted(name) + " is not in the table");
  return *c;
}

// Unit codes in sorted order of the unit values, and the labels (Python's str()).
inline void unit_codes(const Table::Column& c, std::vector<int64_t>& code,
                       std::vector<std::string>& labels) {
  const size_t n = c.size();
  std::vector<size_t> idx(n);
  std::iota(idx.begin(), idx.end(), size_t{0});
  code.assign(n, 0);
  labels.clear();
  auto missing = [&]() {
    fail("ValueError", "unit column " + quoted(c.name) + " has missing values; every row needs a unit");
  };
  if (c.kind == Table::Kind::text) {
    for (const auto& v : c.text) {
      if (!v) missing();
    }
    // std::string compares as unsigned char: UTF-8 byte order, as Python sorts str.
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return *c.text[a] < *c.text[b]; });
    for (size_t k = 0; k < n; ++k) {
      if (k == 0 || *c.text[idx[k]] != *c.text[idx[k - 1]]) labels.push_back(*c.text[idx[k]]);
      code[idx[k]] = static_cast<int64_t>(labels.size()) - 1;
    }
  } else if (c.kind == Table::Kind::integer) {
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return c.i64[a] < c.i64[b]; });
    for (size_t k = 0; k < n; ++k) {
      if (k == 0 || c.i64[idx[k]] != c.i64[idx[k - 1]]) labels.push_back(std::to_string(c.i64[idx[k]]));
      code[idx[k]] = static_cast<int64_t>(labels.size()) - 1;
    }
  } else if (c.kind == Table::Kind::numeric) {
    for (double v : c.num) {
      if (std::isnan(v)) missing();
    }
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return c.num[a] < c.num[b]; });
    for (size_t k = 0; k < n; ++k) {
      if (k == 0 || c.num[idx[k]] != c.num[idx[k - 1]]) labels.push_back(py_repr(c.num[idx[k]]));
      code[idx[k]] = static_cast<int64_t>(labels.size()) - 1;
    }
  } else {
    fail("TypeError", "unit column " + quoted(c.name) +
                          " is a datetime; give units as integers, numbers or text");
  }
}

// Row order of Panel: drop repeated (unit, time) rows keeping the first, then sort stably by
// (unit, time) with missing times last; by unit alone without a time column. Done as one stable
// sort and dropping each row equal to the one before it, which gives the same rows.
inline std::vector<size_t> panel_rows(const std::vector<int64_t>& code, const Table::Column* time) {
  const size_t n = code.size();
  std::vector<size_t> o(n);
  std::iota(o.begin(), o.end(), size_t{0});
  if (!time) {
    std::stable_sort(o.begin(), o.end(), [&](size_t a, size_t b) { return code[a] < code[b]; });
    return o;
  }
  auto run = [&](auto less, auto same) {
    std::stable_sort(o.begin(), o.end(), [&](size_t a, size_t b) {
      if (code[a] != code[b]) return code[a] < code[b];
      return less(a, b);
    });
    std::vector<size_t> kept;
    kept.reserve(n);
    for (size_t k = 0; k < n; ++k) {
      if (k > 0 && code[o[k]] == code[o[k - 1]] && same(o[k], o[k - 1])) continue;
      kept.push_back(o[k]);
    }
    o.swap(kept);
  };
  if (time->kind == Table::Kind::numeric) {
    const auto& v = time->num;
    run([&](size_t a, size_t b) { return !std::isnan(v[a]) && (std::isnan(v[b]) || v[a] < v[b]); },
        [&](size_t a, size_t b) { return (std::isnan(v[a]) && std::isnan(v[b])) || v[a] == v[b]; });
  } else if (time->kind == Table::Kind::integer) {
    const auto& v = time->i64;
    run([&](size_t a, size_t b) { return v[a] < v[b]; }, [&](size_t a, size_t b) { return v[a] == v[b]; });
  } else if (time->kind == Table::Kind::datetime) {
    const auto& v = time->i64;
    run([&](size_t a, size_t b) { return v[a] != kNaT && (v[b] == kNaT || v[a] < v[b]); },
        [&](size_t a, size_t b) { return v[a] == v[b]; });
  } else {
    fail("TypeError", "time column " + quoted(time->name) +
                          " holds text; parse it to nanoseconds since 1970-01-01 UTC and add it "
                          "with add_datetime_ns");
  }
  return o;
}

// One column in row order `o` as float64: values, or codes in order of first appearance.
inline std::vector<double> column_values(const Table::Column& c, const std::vector<size_t>& o) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> out(o.size());
  switch (c.kind) {
    case Table::Kind::numeric:
      for (size_t k = 0; k < o.size(); ++k) out[k] = c.num[o[k]];
      break;
    case Table::Kind::integer:
      for (size_t k = 0; k < o.size(); ++k) out[k] = static_cast<double>(c.i64[o[k]]);
      break;
    case Table::Kind::text: {
      std::unordered_map<std::string, double> seen;
      for (size_t k = 0; k < o.size(); ++k) {
        const auto& v = c.text[o[k]];
        if (!v) { out[k] = nan; continue; }
        auto it = seen.emplace(*v, static_cast<double>(seen.size())).first;
        out[k] = it->second;
      }
      break;
    }
    case Table::Kind::datetime: {
      std::unordered_map<int64_t, double> seen;
      for (size_t k = 0; k < o.size(); ++k) {
        int64_t v = c.i64[o[k]];
        if (v == kNaT) { out[k] = nan; continue; }
        auto it = seen.emplace(v, static_cast<double>(seen.size())).first;
        out[k] = it->second;
      }
      break;
    }
  }
  return out;
}

inline std::string json_list(const std::vector<std::string>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + json_str(v[i]);
  return s + "]";
}

}  // namespace detail

// Run every check the table supports and return the core's report JSON (every float in it is a
// "f64:<hex>" string; decode with decode_f64). Throws std::runtime_error with the core's words
// ("ValueError: ...", "KeyError: ...") when the core refuses, and with the wrapper's own words in
// the same form when the table or options are refused before the call.
inline std::string report_json(const Table& table, const Options& opt,
                               const std::string& whowhen_lib = detail::env("WHOWHEN_LIB"),
                               const std::string& mojolearn_lib = detail::env("MOJOLEARN_CORE_LIB")) {
  using detail::fail;
  using detail::json_str;
  using detail::quoted;
  if (table.unit().empty()) fail("TypeError", "no unit column was chosen (Table::set_unit)");
  const Table::Column& ucol = detail::need(table, table.unit());
  const Table::Column* tcol = table.time().empty() ? nullptr : &detail::need(table, table.time());
  const Table::Column* ecol = table.event().empty() ? nullptr : &detail::need(table, table.event());
  if (mojolearn_lib.empty()) {
    fail("OSError", "libmojolearn_core is not named: set MOJOLEARN_CORE_LIB or pass its path to report_json");
  }

  // Unit codes and labels, then Panel's row order.
  std::vector<int64_t> code0;
  std::vector<std::string> labels;
  detail::unit_codes(ucol, code0, labels);
  const std::vector<size_t> o = detail::panel_rows(code0, tcol);
  const size_t n = o.size();
  std::vector<int64_t> unit(n);
  for (size_t k = 0; k < n; ++k) unit[k] = code0[o[k]];
  std::string blob;
  std::vector<int64_t> offsets(labels.size() + 1, 0);
  for (size_t k = 0; k < labels.size(); ++k) {
    blob += labels[k];
    offsets[k + 1] = static_cast<int64_t>(blob.size());
  }

  const bool datetime = tcol && tcol->kind == Table::Kind::datetime;
  std::vector<double> time_f;
  std::vector<int64_t> time_i;
  if (tcol) {
    if (datetime) {
      time_i.resize(n);
      for (size_t k = 0; k < n; ++k) time_i[k] = tcol->i64[o[k]];
    } else {
      time_f = detail::column_values(*tcol, o);
    }
  }
  std::vector<double> event;
  if (ecol) {
    if (ecol->kind != Table::Kind::numeric && ecol->kind != Table::Kind::integer) {
      fail("TypeError", "event column " + quoted(ecol->name) + " must hold numbers (nonzero = the event)");
    }
    event = detail::column_values(*ecol, o);
  }

  std::vector<std::vector<double>> arrays;
  std::string cols_json = "[";
  for (const auto& c : table.columns()) {
    if (c.name == table.unit() || c.name == table.time() || c.name == table.event()) continue;
    bool numeric = c.kind == Table::Kind::numeric || c.kind == Table::Kind::integer;
    cols_json += std::string(arrays.empty() ? "" : ", ") + "{\"name\": " + json_str(c.name) +
                 ", \"numeric\": " + (numeric ? "true" : "false") + "}";
    arrays.push_back(detail::column_values(c, o));
  }
  cols_json += "]";
  std::vector<const double*> ptrs;
  for (const auto& a : arrays) ptrs.push_back(a.data());
  if (ptrs.empty()) ptrs.push_back(nullptr);

  // Features.
  std::string feats = "null";
  if (!opt.feature_sets.empty()) {
    if (opt.features) fail("TypeError", "give features or feature_sets, not both");
    feats = "{";
    for (size_t i = 0; i < opt.feature_sets.size(); ++i) {
      feats += (i ? ", " : "") + json_str(opt.feature_sets[i].first) + ": " +
               detail::json_list(opt.feature_sets[i].second);
    }
    feats += "}";
  } else if (opt.features) {
    feats = detail::json_list(*opt.features);
  }

  // Horizon.
  std::optional<double> horizon = opt.horizon;
  std::string horizon_text = opt.horizon_text;
  if (!horizon && !horizon_text.empty()) {
    if (datetime) {
      horizon = static_cast<double>(horizon_ns(horizon_text));
    } else {
      const char* b = horizon_text.c_str();
      char* end = nullptr;
      double v = std::strtod(b, &end);
      if (end == b || *end != '\0') fail("ValueError", "horizon " + quoted(horizon_text) + " is not a number");
      horizon = v;
    }
  }
  if (horizon) {
    if (!tcol) fail("ValueError", "an offset or a horizon needs a time column");
    if (horizon_text.empty()) horizon_text = py_repr(*horizon);
  }

  std::string req = "{\"unit_name\": " + json_str(table.unit());
  req += ", \"time_name\": " + (tcol ? json_str(tcol->name) : std::string("null"));
  req += ", \"event_name\": " + (ecol ? json_str(ecol->name) : std::string("null"));
  req += std::string(", \"datetime\": ") + (datetime ? "true" : "false");
  req += ", \"columns\": " + cols_json;
  req += ", \"features\": " + feats;
  req += ", \"repeats\": " + std::to_string(opt.repeats);
  req += std::string(", \"random\": ") + (opt.random ? "true" : "false");
  req += ", \"seed\": " + std::to_string(opt.seed);
  req += ", \"n_pairs\": " + std::to_string(opt.n_pairs);
  req += ", \"mojolearn\": " + json_str(mojolearn_lib);
  if (horizon) {
    req += ", \"horizon\": " + json_str(encode_f64(*horizon));
    req += ", \"horizon_text\": " + json_str(horizon_text);
  }
  req += "}";

  const detail::Api api = detail::load(whowhen_lib);
  std::vector<char> lbuf(blob.begin(), blob.end());
  lbuf.push_back('\0');
  char* out_ptr = nullptr;
  int64_t out_len = 0;
  int64_t rc = api.report(req.data(), static_cast<int64_t>(req.size()), static_cast<int64_t>(n),
                          unit.data(), lbuf.data(), offsets.data(),
                          static_cast<int64_t>(labels.size()),
                          !tcol ? nullptr
                                : datetime ? static_cast<const void*>(time_i.data())
                                           : static_cast<const void*>(time_f.data()),
                          ecol ? event.data() : nullptr, ptrs.data(),
                          static_cast<int64_t>(arrays.size()), &out_ptr, &out_len);
  std::string text;
  if (out_ptr) {
    text.assign(out_ptr, static_cast<size_t>(out_len));
    api.free_text(out_ptr);
  }
  if (rc != 0) throw std::runtime_error(text.empty() ? "whowhen_report failed with code " + std::to_string(rc) : text);
  if (!out_ptr) throw std::runtime_error("whowhen_report returned no text");
  return text;
}

}  // namespace whowhen

#endif  // WHOWHEN_HPP
