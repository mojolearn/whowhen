// SPDX-FileCopyrightText: 2026 Andrew Hendel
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
//   std::cout << whowhen::report_text(report);          // the report as Python prints it
//
// The libraries are named by WHOWHEN_LIB (libwhowhen) and MOJOLEARN_CORE_LIB (libmojolearn_core),
// or passed explicitly to report_json.
//
// The wrapper hands the core the table as it is: rows in any order (the core drops repeated
// (unit, time) rows, keeping the first, and sorts by (unit, time) itself), and
//   - unit codes numbered in sorted order of the unit values (numbers by value, text by its UTF-8
//     bytes), each label the value as Python's str() writes it;
//   - every other column (not unit, time or event) as float64 in the table's order: numeric and
//     integer columns as their values, text and datetime columns as codes where equal values get
//     equal codes and a missing value is NaN (the core renumbers them itself);
//   - a datetime time column as exact int64 nanoseconds since 1970-01-01 UTC.
// The core reads the horizon ("12h", "30D", or a number) and writes the printed report.
//
// PLATFORM: POSIX only (dlopen). Windows is not supported.
// LOCALE: numbers are formatted with snprintf and read back with strtod, so LC_NUMERIC must be "C"
// (the default of every C++ program that does not call setlocale).
// LIMITS:
//   - A double unit column is labelled with Python's repr (shortest digits that read back to the
//     same double, exponent form at 1e16 and above or below 1e-4). The shortest digits are found
//     as the correctly rounded p-digit form for the smallest p that reads back; in rare cases at a
//     power-of-two boundary Python can pick a different shortest string. Use integer or text unit
//     identifiers to be safe.
//   - Integer columns go over as float64, exact for |value| <= 2^53, as numpy converts them.
//   - Datetime unit columns are refused (Python would label them with Timestamp's str()).
//   - Text time columns are refused: parse them to nanoseconds and use add_datetime_ns.
//   - With a datetime time column, give the horizon as horizon_string ("12h"); the core refuses
//     a plain number there.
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
using CitationFn = int64_t (*)(char**, int64_t*);

struct Api {
  ReportFn report = nullptr;
  FreeFn free_text = nullptr;
  CitationFn citation = nullptr;  // null in a libwhowhen built before whowhen_citation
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
  api.citation = reinterpret_cast<CitationFn>(::dlsym(h, "whowhen_citation"));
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
// be unset). features {"whowhenall"}: every column, ranked by importance.
// Horizon, at most one of:
//   horizon_string  as the user writes it: a duration ("12h", "90min", "30D") for a datetime time
//                   column, read as pandas.Timedelta reads it; a number ("6") otherwise.
//   horizon         a number in the time column's scale (numeric time columns only).
// horizon_text, when set, is how the report shows the horizon; unset, the core shows
// horizon_string as given, or the number.
struct Options {
  std::optional<std::vector<std::string>> features;
  std::vector<std::pair<std::string, std::vector<std::string>>> feature_sets;
  std::optional<std::string> horizon_string;
  std::optional<double> horizon;
  std::optional<std::string> horizon_text;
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

// One column as float64: values, or codes (equal values equal codes, missing NaN).
inline std::vector<double> column_values(const Table::Column& c) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const size_t n = c.size();
  std::vector<double> out(n);
  switch (c.kind) {
    case Table::Kind::numeric:
      out = c.num;
      break;
    case Table::Kind::integer:
      for (size_t k = 0; k < n; ++k) out[k] = static_cast<double>(c.i64[k]);
      break;
    case Table::Kind::text: {
      std::unordered_map<std::string, double> seen;
      for (size_t k = 0; k < n; ++k) {
        const auto& v = c.text[k];
        out[k] = v ? seen.emplace(*v, static_cast<double>(seen.size())).first->second : nan;
      }
      break;
    }
    case Table::Kind::datetime: {
      std::unordered_map<int64_t, double> seen;
      for (size_t k = 0; k < n; ++k) {
        int64_t v = c.i64[k];
        out[k] = v != kNaT ? seen.emplace(v, static_cast<double>(seen.size())).first->second : nan;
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

  // Unit codes and labels; rows stay in the table's order (the core sorts them).
  const size_t n = table.n_rows();
  std::vector<int64_t> unit;
  std::vector<std::string> labels;
  detail::unit_codes(ucol, unit, labels);
  std::string blob;
  std::vector<int64_t> offsets(labels.size() + 1, 0);
  for (size_t k = 0; k < labels.size(); ++k) {
    blob += labels[k];
    offsets[k + 1] = static_cast<int64_t>(blob.size());
  }

  const bool datetime = tcol && tcol->kind == Table::Kind::datetime;
  std::vector<double> time_f;
  if (tcol && tcol->kind == Table::Kind::text) {
    fail("TypeError", "time column " + quoted(tcol->name) +
                          " holds text; parse it to nanoseconds since 1970-01-01 UTC and add it "
                          "with add_datetime_ns");
  }
  if (tcol && !datetime) time_f = detail::column_values(*tcol);
  std::vector<double> event;
  if (ecol) {
    if (ecol->kind != Table::Kind::numeric && ecol->kind != Table::Kind::integer) {
      fail("TypeError", "event column " + quoted(ecol->name) + " must hold numbers (nonzero = the event)");
    }
    event = detail::column_values(*ecol);
  }

  std::vector<std::vector<double>> arrays;
  std::string cols_json = "[";
  for (const auto& c : table.columns()) {
    if (c.name == table.unit() || c.name == table.time() || c.name == table.event()) continue;
    bool numeric = c.kind == Table::Kind::numeric || c.kind == Table::Kind::integer;
    cols_json += std::string(arrays.empty() ? "" : ", ") + "{\"name\": " + json_str(c.name) +
                 ", \"numeric\": " + (numeric ? "true" : "false") + "}";
    arrays.push_back(detail::column_values(c));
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

  if (opt.horizon && opt.horizon_string) fail("TypeError", "give horizon or horizon_string, not both");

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
  if (opt.horizon_string) req += ", \"horizon\": " + json_str(*opt.horizon_string);
  if (opt.horizon) req += ", \"horizon\": " + json_str(encode_f64(*opt.horizon));
  if (opt.horizon_text) req += ", \"horizon_text\": " + json_str(*opt.horizon_text);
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
                                : datetime ? static_cast<const void*>(tcol->i64.data())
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

// BibTeX for whowhen: the paper, then a software entry with the library's version. The text is the
// core's (whowhen_citation), the same in every language; print it as it is.
inline std::string cite(const std::string& whowhen_lib = detail::env("WHOWHEN_LIB")) {
  const detail::Api api = detail::load(whowhen_lib);
  if (!api.citation) detail::fail("RuntimeError", whowhen_lib + " has no whowhen_citation; rebuild libwhowhen");
  char* out_ptr = nullptr;
  int64_t out_len = 0;
  api.citation(&out_ptr, &out_len);
  if (!out_ptr) throw std::runtime_error("whowhen_citation returned no text");
  std::string text(out_ptr, static_cast<size_t>(out_len));
  api.free_text(out_ptr);
  return text;
}

// The "text" member of a report JSON: the whole report as Python prints it.
inline std::string report_text(const std::string& report_json) {
  const std::string& x = report_json;
  size_t i = 0;
  auto bad = [&](const char* what) -> void {
    detail::fail("ValueError", std::string("report JSON: ") + what + " at byte " + std::to_string(i));
  };
  auto ws = [&]() {
    while (i < x.size() && (x[i] == ' ' || x[i] == '\n' || x[i] == '\r' || x[i] == '\t')) ++i;
  };
  auto hex4 = [&]() -> unsigned {
    if (i + 4 > x.size()) bad("short \\u escape");
    unsigned u = 0;
    for (int k = 0; k < 4; ++k) {
      char c = x[i++];
      u <<= 4;
      if (c >= '0' && c <= '9') u |= static_cast<unsigned>(c - '0');
      else if (c >= 'a' && c <= 'f') u |= static_cast<unsigned>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') u |= static_cast<unsigned>(c - 'A' + 10);
      else bad("bad \\u escape");
    }
    return u;
  };
  // A JSON string starting at x[i] == '"', unescaped to UTF-8.
  auto str = [&]() -> std::string {
    std::string out;
    ++i;
    for (;;) {
      if (i >= x.size()) bad("unterminated string");
      char c = x[i++];
      if (c == '"') return out;
      if (c != '\\') { out += c; continue; }
      if (i >= x.size()) bad("unterminated escape");
      char e = x[i++];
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
          if (u >= 0xD800 && u <= 0xDBFF && x.compare(i, 2, "\\u") == 0) {
            i += 2;
            unsigned lo = hex4();
            if (lo < 0xDC00 || lo > 0xDFFF) bad("bad surrogate pair");
            u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
          }
          if (u < 0x80) {
            out += static_cast<char>(u);
          } else if (u < 0x800) {
            out += static_cast<char>(0xC0 | (u >> 6));
            out += static_cast<char>(0x80 | (u & 0x3F));
          } else if (u < 0x10000) {
            out += static_cast<char>(0xE0 | (u >> 12));
            out += static_cast<char>(0x80 | ((u >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (u & 0x3F));
          } else {
            out += static_cast<char>(0xF0 | (u >> 18));
            out += static_cast<char>(0x80 | ((u >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((u >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (u & 0x3F));
          }
          break;
        }
        default: bad("bad escape");
      }
    }
  };
  // Skips one value: strings read whole, containers by nesting depth, scalars to a delimiter.
  auto skip = [&]() {
    int depth = 0;
    do {
      ws();
      if (i >= x.size()) bad("unexpected end");
      char c = x[i];
      if (c == '"') {
        str();
      } else if (c == '{' || c == '[') {
        ++depth;
        ++i;
      } else if (c == '}' || c == ']') {
        --depth;
        ++i;
      } else if (c == ',' || c == ':') {
        ++i;
      } else {
        do ++i;
        while (i < x.size() && x[i] != '\0' && std::strchr(",:{}[]\" \n\r\t", x[i]) == nullptr);
      }
    } while (depth > 0);
  };
  ws();
  if (i >= x.size() || x[i] != '{') bad("expected '{'");
  ++i;
  for (;;) {
    ws();
    if (i < x.size() && x[i] == '}') break;
    if (i >= x.size() || x[i] != '"') bad("expected a key");
    const std::string key = str();
    ws();
    if (i >= x.size() || x[i] != ':') bad("expected ':'");
    ++i;
    ws();
    if (key == "text") {
      if (i >= x.size() || x[i] != '"') bad("\"text\" is not a string");
      return str();
    }
    skip();
    ws();
    if (i < x.size() && x[i] == ',') { ++i; continue; }
    if (i < x.size() && x[i] == '}') break;
    bad("expected ',' or '}'");
  }
  detail::fail("KeyError", "the report JSON has no \"text\" member");
}

}  // namespace whowhen

#endif  // WHOWHEN_HPP
