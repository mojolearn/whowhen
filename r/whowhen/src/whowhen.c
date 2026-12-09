/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 Andrew Hendel
 *
 * whowhen.c -- the R package's shim over libwhowhen (include/whowhen.h in the whowhen repo).
 *
 * libwhowhen is opened with dlopen() at run time, never linked: the package builds without it and
 * names the library by path (WHOWHEN_LIB). The shim checks the ABI, hands the plain arrays the R
 * code built to whowhen_report, copies the result text into an R raw vector and always frees the
 * core's text with whowhen_free, also when R fails while copying.
 *
 * Also here, because R cannot do them exactly in doubles:
 *   ww_split_posix  POSIXct seconds -> (whole seconds, nanoseconds) by integer arithmetic
 *   ww_ns_bits      (whole seconds, nanoseconds) -> int64 nanoseconds, stored in a double's bits
 *   ww_strtod       text -> double with the C library's correctly rounded strtod
 */
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define WW_ABI 1

typedef int64_t (*ww_abi_fn)(void);
typedef int64_t (*ww_report_fn)(const char *, int64_t, int64_t, const int64_t *, const char *,
                                const int64_t *, int64_t, const void *, const double *,
                                const double *const *, int64_t, char **, int64_t *);
typedef int64_t (*ww_free_fn)(char *);
typedef int64_t (*ww_citation_fn)(char **, int64_t *);

/* The library last opened. It stays open for the session (dlopen is reference counted; a new
 * path opens the new library and keeps the old one mapped, since nothing is unloaded safely). */
static char *g_path = NULL;
static ww_report_fn g_report = NULL;
static ww_free_fn g_free = NULL;
static ww_citation_fn g_citation = NULL; /* NULL in a libwhowhen built before whowhen_citation */

static void ww_load(const char *path) {
    if (g_path != NULL && strcmp(g_path, path) == 0) return;
    dlerror();
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (h == NULL) {
        const char *e = dlerror();
        Rf_error("whowhen: cannot load libwhowhen from '%s': %s", path, e ? e : "dlopen failed");
    }
    ww_abi_fn abi = (ww_abi_fn) dlsym(h, "whowhen_abi_version");
    ww_report_fn rep = (ww_report_fn) dlsym(h, "whowhen_report");
    ww_free_fn fr = (ww_free_fn) dlsym(h, "whowhen_free");
    if (abi == NULL || rep == NULL || fr == NULL) {
        dlclose(h);
        Rf_error("whowhen: '%s' is not libwhowhen (whowhen_abi_version, whowhen_report or "
                 "whowhen_free is missing)", path);
    }
    int64_t v = abi();
    if (v != WW_ABI) {
        dlclose(h);
        Rf_error("whowhen: '%s' has ABI %lld, this package needs %d", path, (long long) v, WW_ABI);
    }
    char *p = (char *) malloc(strlen(path) + 1);
    if (p == NULL) Rf_error("whowhen: out of memory");
    strcpy(p, path);
    free(g_path);
    g_path = p;
    g_report = rep;
    g_free = fr;
    g_citation = (ww_citation_fn) dlsym(h, "whowhen_citation");
}

struct ww_out {
    char *ptr;
    int64_t len;
    ww_free_fn free_fn;
};

static SEXP ww_copy_out(void *data) {
    struct ww_out *o = (struct ww_out *) data;
    SEXP r = allocVector(RAWSXP, (R_xlen_t) o->len);
    if (o->len > 0) memcpy(RAW(r), o->ptr, (size_t) o->len);
    return r;
}

static void ww_free_out(void *data) {
    struct ww_out *o = (struct ww_out *) data;
    if (o->ptr != NULL) {
        o->free_fn(o->ptr);
        o->ptr = NULL;
    }
}

/* .Call(C_ww_report, lib, request, unit, labels, time, event, columns)
 *   lib      character(1): path of libwhowhen
 *   request  raw: the request JSON, UTF-8
 *   unit     integer[n]: unit codes 0 .. n_labels-1
 *   labels   character[n_labels]: unit labels (converted to UTF-8 here)
 *   time     NULL or double[n] (float64 values, or int64 nanoseconds in the doubles' bits)
 *   event    NULL or double[n]
 *   columns  list of double[n]
 * returns list(code = integer(1), text = raw) */
SEXP ww_report(SEXP lib, SEXP request, SEXP unit, SEXP labels, SEXP time, SEXP event,
               SEXP columns) {
    if (!isString(lib) || XLENGTH(lib) != 1 || STRING_ELT(lib, 0) == NA_STRING)
        Rf_error("whowhen: the libwhowhen path must be one string");
    if (TYPEOF(request) != RAWSXP) Rf_error("whowhen: request must be raw");
    if (TYPEOF(unit) != INTSXP) Rf_error("whowhen: unit codes must be integer");
    if (!isString(labels)) Rf_error("whowhen: labels must be character");
    if (TYPEOF(columns) != VECSXP) Rf_error("whowhen: columns must be a list");

    R_xlen_t n = XLENGTH(unit);
    R_xlen_t n_labels = XLENGTH(labels);
    R_xlen_t n_cols = XLENGTH(columns);
    if (time != R_NilValue && (TYPEOF(time) != REALSXP || XLENGTH(time) != n))
        Rf_error("whowhen: time must be NULL or a double vector of one value per row");
    if (event != R_NilValue && (TYPEOF(event) != REALSXP || XLENGTH(event) != n))
        Rf_error("whowhen: event must be NULL or a double vector of one value per row");

    /* Everything R might fail on happens before the call, so nothing the core returns leaks. */
    int64_t *unit64 = (int64_t *) R_alloc((size_t) (n > 0 ? n : 1), sizeof(int64_t));
    const int *u = INTEGER(unit);
    for (R_xlen_t i = 0; i < n; i++) {
        if (u[i] == NA_INTEGER || u[i] < 0 || (R_xlen_t) u[i] >= n_labels)
            Rf_error("whowhen: unit code %d at row %lld is out of range", u[i], (long long) i + 1);
        unit64[i] = (int64_t) u[i];
    }

    int64_t *offsets = (int64_t *) R_alloc((size_t) n_labels + 1, sizeof(int64_t));
    size_t total = 0;
    offsets[0] = 0;
    for (R_xlen_t k = 0; k < n_labels; k++) {
        SEXP s = STRING_ELT(labels, k);
        if (s == NA_STRING) Rf_error("whowhen: unit label %lld is NA", (long long) k + 1);
        total += strlen(translateCharUTF8(s));
        offsets[k + 1] = (int64_t) total;
    }
    char *blob = R_alloc(total + 1, 1);
    for (R_xlen_t k = 0; k < n_labels; k++) {
        const char *t = translateCharUTF8(STRING_ELT(labels, k));
        memcpy(blob + offsets[k], t, (size_t) (offsets[k + 1] - offsets[k]));
    }
    blob[total] = '\0';

    const double **cols = (const double **) R_alloc((size_t) (n_cols > 0 ? n_cols : 1),
                                                    sizeof(double *));
    cols[0] = NULL;
    for (R_xlen_t j = 0; j < n_cols; j++) {
        SEXP c = VECTOR_ELT(columns, j);
        if (TYPEOF(c) != REALSXP || XLENGTH(c) != n)
            Rf_error("whowhen: column %lld must be a double vector of one value per row",
                     (long long) j + 1);
        cols[j] = REAL(c);
    }

    const char *path = translateChar(STRING_ELT(lib, 0));
    ww_load(path);

    struct ww_out o = {NULL, 0, g_free};
    int64_t code = g_report((const char *) RAW(request), (int64_t) XLENGTH(request), (int64_t) n,
                            unit64, blob, offsets, (int64_t) n_labels,
                            time == R_NilValue ? NULL : (const void *) REAL(time),
                            event == R_NilValue ? NULL : REAL(event),
                            cols, (int64_t) n_cols, &o.ptr, &o.len);
    if (o.ptr == NULL && o.len != 0)
        Rf_error("whowhen: libwhowhen returned no text (code %lld)", (long long) code);
    if (o.len < 0) {
        ww_free_out(&o);
        Rf_error("whowhen: libwhowhen returned a negative text length");
    }
    /* R_ExecWithCleanup runs ww_free_out after the copy, and also when the copy fails. */
    SEXP text = PROTECT(R_ExecWithCleanup(ww_copy_out, &o, ww_free_out, &o));
    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SEXP nm = PROTECT(allocVector(STRSXP, 2));
    SET_VECTOR_ELT(out, 0, ScalarInteger((int) code));
    SET_VECTOR_ELT(out, 1, text);
    SET_STRING_ELT(nm, 0, mkChar("code"));
    SET_STRING_ELT(nm, 1, mkChar("text"));
    setAttrib(out, R_NamesSymbol, nm);
    UNPROTECT(3);
    return out;
}

/* .Call(C_ww_citation, lib): the core's citation text (whowhen_citation) as raw UTF-8. */
SEXP ww_citation(SEXP lib) {
    if (!isString(lib) || XLENGTH(lib) != 1 || STRING_ELT(lib, 0) == NA_STRING)
        Rf_error("whowhen: the libwhowhen path must be one string");
    const char *path = translateChar(STRING_ELT(lib, 0));
    ww_load(path);
    if (g_citation == NULL)
        Rf_error("whowhen: '%s' has no whowhen_citation; rebuild libwhowhen", path);
    struct ww_out o = {NULL, 0, g_free};
    g_citation(&o.ptr, &o.len);
    if (o.ptr == NULL || o.len < 0) {
        ww_free_out(&o);
        Rf_error("whowhen: whowhen_citation returned no text");
    }
    return R_ExecWithCleanup(ww_copy_out, &o, ww_free_out, &o);
}

/* POSIXct seconds -> list(sec = whole seconds, sub = nanoseconds in [0, 1e9)), both exact
 * doubles. sec = floor(x); sub = llround((x - sec) * 1e9), carried into sec at 1e9. Never
 * x * 1e9 in double, which is inexact above 2^53. Non-finite -> NA in both. */
SEXP ww_split_posix(SEXP x) {
    if (TYPEOF(x) != REALSXP) Rf_error("whowhen: POSIXct values must be double");
    R_xlen_t n = XLENGTH(x);
    SEXP sec = PROTECT(allocVector(REALSXP, n));
    SEXP sub = PROTECT(allocVector(REALSXP, n));
    const double *px = REAL(x);
    double *ps = REAL(sec), *pn = REAL(sub);
    for (R_xlen_t i = 0; i < n; i++) {
        double v = px[i];
        if (!R_FINITE(v)) {
            ps[i] = NA_REAL;
            pn[i] = NA_REAL;
            continue;
        }
        double s = floor(v);
        long long ns = llround((v - s) * 1e9);
        if (ns >= 1000000000LL) {
            s += 1.0;
            ns -= 1000000000LL;
        }
        ps[i] = s;
        pn[i] = (double) ns;
    }
    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SEXP nm = PROTECT(allocVector(STRSXP, 2));
    SET_VECTOR_ELT(out, 0, sec);
    SET_VECTOR_ELT(out, 1, sub);
    SET_STRING_ELT(nm, 0, mkChar("sec"));
    SET_STRING_ELT(nm, 1, mkChar("sub"));
    setAttrib(out, R_NamesSymbol, nm);
    UNPROTECT(4);
    return out;
}

/* (whole seconds, nanoseconds) -> int64 nanoseconds since 1970-01-01 UTC, the int64 stored in
 * the bits of each double (as bit64 does). NA -> INT64_MIN, as pandas writes NaT. */
SEXP ww_ns_bits(SEXP sec, SEXP sub) {
    if (TYPEOF(sec) != REALSXP || TYPEOF(sub) != REALSXP || XLENGTH(sec) != XLENGTH(sub))
        Rf_error("whowhen: seconds and nanoseconds must be double vectors of one length");
    R_xlen_t n = XLENGTH(sec);
    SEXP out = PROTECT(allocVector(REALSXP, n));
    const double *ps = REAL(sec), *pn = REAL(sub);
    double *po = REAL(out);
    for (R_xlen_t i = 0; i < n; i++) {
        int64_t v;
        if (ISNAN(ps[i]) || ISNAN(pn[i])) {
            v = INT64_MIN;
        } else {
            if (fabs(ps[i]) > 9.2e9)
                Rf_error("whowhen: time at row %lld is outside the int64 nanosecond range "
                         "(years 1677 to 2262)", (long long) i + 1);
            v = (int64_t) ps[i] * INT64_C(1000000000) + (int64_t) pn[i];
        }
        memcpy(po + i, &v, sizeof v);
    }
    UNPROTECT(1);
    return out;
}

/* Text -> double with the C library's strtod (correctly rounded on glibc and macOS; R's own
 * parser is not always). R keeps LC_NUMERIC at "C". Text strtod does not consume whole -> NA. */
SEXP ww_strtod(SEXP x) {
    if (!isString(x)) Rf_error("whowhen: text expected");
    R_xlen_t n = XLENGTH(x);
    SEXP out = PROTECT(allocVector(REALSXP, n));
    double *po = REAL(out);
    for (R_xlen_t i = 0; i < n; i++) {
        SEXP s = STRING_ELT(x, i);
        if (s == NA_STRING) {
            po[i] = NA_REAL;
            continue;
        }
        const char *c = CHAR(s);
        char *end = NULL;
        double v = strtod(c, &end);
        po[i] = (end == c || *end != '\0') ? NA_REAL : v;
    }
    UNPROTECT(1);
    return out;
}

static const R_CallMethodDef ww_calls[] = {
    {"C_ww_report", (DL_FUNC) &ww_report, 7},
    {"C_ww_citation", (DL_FUNC) &ww_citation, 1},
    {"C_ww_split_posix", (DL_FUNC) &ww_split_posix, 1},
    {"C_ww_ns_bits", (DL_FUNC) &ww_ns_bits, 2},
    {"C_ww_strtod", (DL_FUNC) &ww_strtod, 1},
    {NULL, NULL, 0}};

void R_init_whowhen(DllInfo *dll) {
    R_registerRoutines(dll, NULL, ww_calls, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
