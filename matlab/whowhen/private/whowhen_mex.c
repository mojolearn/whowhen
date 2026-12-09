/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 Andrew Hendel
 *
 * whowhen_mex.c -- the one MEX gateway between MATLAB / GNU Octave and libwhowhen (include/whowhen.h).
 *
 *   [code, text] = whowhen_mex(lib_path, request_utf8, unit, labels, label_offsets, time, event, columns)
 *
 *   lib_path        char: path of libwhowhen (.dylib / .so)
 *   request_utf8    uint8 vector: the request JSON as UTF-8 bytes
 *   unit            int64 vector, n_rows: unit codes 0 .. n_labels-1
 *   labels          uint8 vector: the unit labels as UTF-8, concatenated
 *   label_offsets   int64 vector, n_labels + 1
 *   time            [] (no time column), double vector (n_rows) or int64 vector (n_rows, nanoseconds)
 *   event           [] or double vector (n_rows)
 *   columns         cell of double vectors, each n_rows
 *
 *   code            double scalar: 0 = text is the report JSON, 1 = text is a refusal
 *   text            uint8 row vector: the result as UTF-8 bytes (decoded to char by the caller)
 *
 *   text = whowhen_mex(lib_path)   the core's citation text (whowhen_citation), uint8 UTF-8
 *
 * The library is dlopen()ed once per path and stays loaded (it loads the Mojo runtime, which must
 * not be unloaded). Plain C and the classic mx API so that both MATLAB `mex` and Octave
 * `mkoctfile --mex` compile it.
 */
#include <stdint.h>
#include <string.h>
#include "mex.h"

#ifdef _WIN32
#error "whowhen_mex: libwhowhen is not built for Windows (Mojo does not run there)"
#endif
#include <dlfcn.h>

#define WHOWHEN_ABI 1

typedef int64_t (*abi_fn)(void);
typedef int64_t (*report_fn)(const char *, int64_t, int64_t, const int64_t *, const char *,
                             const int64_t *, int64_t, const void *, const double *,
                             const double *const *, int64_t, char **, int64_t *);
typedef int64_t (*free_fn)(char *);
typedef int64_t (*citation_fn)(char **, int64_t *);

static char loaded_path[4096];
static void *handle = NULL;
static report_fn p_report = NULL;
static free_fn p_free = NULL;
static citation_fn p_citation = NULL; /* NULL in a libwhowhen built before whowhen_citation */

static void load(const char *path)
{
    void *h;
    abi_fn p_abi;
    report_fn r;
    free_fn f;
    int64_t abi;
    if (handle != NULL && strcmp(path, loaded_path) == 0)
        return;
    if (strlen(path) >= sizeof(loaded_path))
        mexErrMsgIdAndTxt("whowhen:lib", "whowhen_mex: library path is too long");
    h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (h == NULL)
        mexErrMsgIdAndTxt("whowhen:lib", "whowhen_mex: cannot load %s: %s", path, dlerror());
    p_abi = (abi_fn)dlsym(h, "whowhen_abi_version");
    r = (report_fn)dlsym(h, "whowhen_report");
    f = (free_fn)dlsym(h, "whowhen_free");
    if (p_abi == NULL || r == NULL || f == NULL)
        mexErrMsgIdAndTxt("whowhen:lib", "whowhen_mex: %s lacks whowhen_abi_version, whowhen_report or whowhen_free", path);
    abi = p_abi();
    if (abi != WHOWHEN_ABI)
        mexErrMsgIdAndTxt("whowhen:abi", "whowhen_mex: %s has ABI %lld, this package needs %d", path,
                          (long long)abi, WHOWHEN_ABI);
    /* Not dlclose()d: a previously loaded library (other path) stays loaded too. */
    handle = h;
    p_report = r;
    p_free = f;
    p_citation = (citation_fn)dlsym(h, "whowhen_citation");
    strcpy(loaded_path, path);
}

static int is_vec_of(const mxArray *a, mxClassID cls)
{
    return mxGetClassID(a) == cls && !mxIsComplex(a) && !mxIsSparse(a)
           && mxGetNumberOfDimensions(a) == 2 && (mxGetM(a) <= 1 || mxGetN(a) <= 1);
}

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    char *path;
    char *request;
    char *labels;
    const int64_t *unit;
    const int64_t *offsets;
    const void *time = NULL;
    const double *event = NULL;
    const double **cols;
    size_t n_rows, n_labels, n_columns, req_len, lab_len, j;
    char *out_ptr = NULL;
    int64_t out_len = 0, code;
    mxArray *text;

    if (nrhs == 1) {
        /* text = whowhen_mex(lib_path): the core's citation text (whowhen_citation) as uint8 UTF-8 */
        if (!mxIsChar(prhs[0]))
            mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: lib_path must be char");
        path = mxArrayToString(prhs[0]);
        if (path == NULL)
            mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: cannot read lib_path");
        load(path);
        mxFree(path);
        if (p_citation == NULL)
            mexErrMsgIdAndTxt("whowhen:lib", "whowhen_mex: %s has no whowhen_citation; rebuild libwhowhen", loaded_path);
        p_citation(&out_ptr, &out_len);
        text = mxCreateNumericMatrix(1, (out_ptr != NULL && out_len > 0) ? (size_t)out_len : 0, mxUINT8_CLASS, mxREAL);
        if (out_ptr != NULL && out_len > 0)
            memcpy(mxGetData(text), out_ptr, (size_t)out_len);
        if (out_ptr != NULL)
            p_free(out_ptr);
        plhs[0] = text;
        return;
    }
    if (nrhs != 8)
        mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: needs 8 inputs (or 1 for the citation)");
    if (nlhs > 2)
        mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: gives at most 2 outputs");
    if (!mxIsChar(prhs[0]))
        mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: lib_path must be char");
    if (!is_vec_of(prhs[1], mxUINT8_CLASS))
        mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: request must be a uint8 vector");
    if (!is_vec_of(prhs[2], mxINT64_CLASS))
        mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: unit must be an int64 vector");
    if (!is_vec_of(prhs[3], mxUINT8_CLASS) && !mxIsEmpty(prhs[3]))
        mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: labels must be a uint8 vector");
    if (!is_vec_of(prhs[4], mxINT64_CLASS) || mxGetNumberOfElements(prhs[4]) < 1)
        mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: label_offsets must be a non-empty int64 vector");
    if (!mxIsCell(prhs[7]))
        mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: columns must be a cell");

    n_rows = mxGetNumberOfElements(prhs[2]);
    n_labels = mxGetNumberOfElements(prhs[4]) - 1;
    unit = (const int64_t *)mxGetData(prhs[2]);
    offsets = (const int64_t *)mxGetData(prhs[4]);
    lab_len = mxGetNumberOfElements(prhs[3]);
    if (offsets[0] != 0 || offsets[n_labels] != (int64_t)lab_len)
        mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: label_offsets must run from 0 to the length of labels");
    for (j = 0; j < n_rows; j++)
        if (unit[j] < 0 || unit[j] >= (int64_t)n_labels)
            mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: unit code out of range at row %d", (int)(j + 1));

    if (!mxIsEmpty(prhs[5])) {
        if (!(is_vec_of(prhs[5], mxDOUBLE_CLASS) || is_vec_of(prhs[5], mxINT64_CLASS))
            || mxGetNumberOfElements(prhs[5]) != n_rows)
            mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: time must be [] or a double/int64 vector of n_rows");
        time = mxGetData(prhs[5]);
    }
    if (!mxIsEmpty(prhs[6])) {
        if (!is_vec_of(prhs[6], mxDOUBLE_CLASS) || mxGetNumberOfElements(prhs[6]) != n_rows)
            mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: event must be [] or a double vector of n_rows");
        event = (const double *)mxGetData(prhs[6]);
    }
    n_columns = mxGetNumberOfElements(prhs[7]);
    cols = (const double **)mxMalloc((n_columns + 1) * sizeof(double *));
    cols[0] = NULL;
    for (j = 0; j < n_columns; j++) {
        const mxArray *c = mxGetCell(prhs[7], j);
        if (c == NULL || !is_vec_of(c, mxDOUBLE_CLASS) || mxGetNumberOfElements(c) != n_rows)
            mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: column %d must be a double vector of n_rows", (int)(j + 1));
        cols[j] = (const double *)mxGetData(c);
    }

    path = mxArrayToString(prhs[0]);
    if (path == NULL)
        mexErrMsgIdAndTxt("whowhen:args", "whowhen_mex: cannot read lib_path");
    load(path);
    mxFree(path);

    req_len = mxGetNumberOfElements(prhs[1]);
    request = (char *)mxMalloc(req_len + 1);
    memcpy(request, mxGetData(prhs[1]), req_len);
    request[req_len] = 0;
    labels = (char *)mxMalloc(lab_len + 1);
    if (lab_len > 0)
        memcpy(labels, mxGetData(prhs[3]), lab_len);
    labels[lab_len] = 0;

    code = p_report(request, (int64_t)req_len, (int64_t)n_rows, unit, labels, offsets, (int64_t)n_labels,
                    time, event, (const double *const *)cols, (int64_t)n_columns, &out_ptr, &out_len);

    text = mxCreateNumericMatrix(1, (out_ptr != NULL && out_len > 0) ? (size_t)out_len : 0, mxUINT8_CLASS, mxREAL);
    if (out_ptr != NULL && out_len > 0)
        memcpy(mxGetData(text), out_ptr, (size_t)out_len);
    if (out_ptr != NULL)
        p_free(out_ptr);
    mxFree(request);
    mxFree(labels);
    mxFree((void *)cols);

    plhs[0] = mxCreateDoubleScalar((double)code);
    if (nlhs > 1)
        plhs[1] = text;
    else
        mxDestroyArray(text);
}
