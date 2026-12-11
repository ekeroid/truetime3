// Minimal MATLAB MEX API shim so the TrueTime 2.0 C++ kernel can be
// compiled and driven without MATLAB. Only what the kernel needs for
// C++ code functions is implemented; MATLAB callbacks abort.
#ifndef TT_ORACLE_MEX_SHIM_H
#define TT_ORACLE_MEX_SHIM_H

#include <cstdio>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <string>
#include <vector>

typedef enum { mxUNKNOWN_CLASS = 0, mxDOUBLE_CLASS, mxCHAR_CLASS, mxUINT64_CLASS, mxSTRUCT_CLASS } mxClassID;
typedef enum { mxREAL = 0, mxCOMPLEX } mxComplexity;

struct mxArray {
  mxClassID cls;
  size_t m, n;
  std::vector<double> pr;
  std::string s;
};

typedef mxArray mxArray_tag;

inline mxArray *mxCreateDoubleMatrix(size_t m, size_t n, mxComplexity) {
  mxArray *a = new mxArray; a->cls = mxDOUBLE_CLASS; a->m = m; a->n = n; a->pr.assign(m * n + 1, 0.0); return a;
}
inline mxArray *mxCreateDoubleScalar(double v) { mxArray *a = mxCreateDoubleMatrix(1, 1, mxREAL); a->pr[0] = v; return a; }
inline mxArray *mxCreateNumericMatrix(size_t m, size_t n, mxClassID c, mxComplexity x) { mxArray *a = mxCreateDoubleMatrix(m, n, x); a->cls = c; return a; }
inline mxArray *mxCreateString(const char *s) { mxArray *a = new mxArray; a->cls = mxCHAR_CLASS; a->m = 1; a->n = strlen(s); a->s = s; return a; }
inline double *mxGetPr(const mxArray *a) { return const_cast<double *>(a->pr.data()); }
inline void *mxGetData(const mxArray *a) { return (void *)mxGetPr(a); }
inline size_t mxGetM(const mxArray *a) { return a->m; }
inline size_t mxGetN(const mxArray *a) { return a->n; }
inline size_t mxGetNumberOfElements(const mxArray *a) { return a->m * a->n; }
inline bool mxIsDouble(const mxArray *a) { return a && a->cls == mxDOUBLE_CLASS; }
inline bool mxIsComplex(const mxArray *) { return false; }
inline bool mxIsChar(const mxArray *a) { return a && a->cls == mxCHAR_CLASS; }
inline bool mxIsEmpty(const mxArray *a) { return a->m * a->n == 0; }
inline mxClassID mxGetClassID(const mxArray *a) { return a->cls; }
inline void mxDestroyArray(mxArray *a) { delete a; }
inline mxArray *mxDuplicateArray(const mxArray *a) { return new mxArray(*a); }
inline int mxGetString(const mxArray *a, char *buf, size_t len) { strncpy(buf, a->s.c_str(), len); return 0; }
inline char *mxArrayToString(const mxArray *a) { return strdup(a->s.c_str()); }
inline void mxFree(void *p) { free(p); }
inline mxArray *mxGetField(const mxArray *, size_t, const char *) { return NULL; }
inline void mxSetField(mxArray *, size_t, const char *, mxArray *) {}

inline void mexMakeArrayPersistent(mxArray *) {}
inline void mexSetTrapFlag(int) {}
inline int mexPrintf(const char *fmt, ...) { va_list ap; va_start(ap, fmt); int r = vfprintf(stderr, fmt, ap); va_end(ap); return r; }
inline void mexErrMsgTxt(const char *msg) { fprintf(stderr, "mexErrMsgTxt: %s\n", msg); exit(2); }
inline int mexCallMATLAB(int, mxArray **, int, mxArray **, const char *fn) { fprintf(stderr, "oracle: mexCallMATLAB(%s) not supported\n", fn); exit(3); }
inline int mexEvalString(const char *) { return 0; }
inline const mxArray *mexGetVariablePtr(const char *, const char *) { return NULL; }
inline int mexPutVariable(const char *, const char *, const mxArray *) { return 0; }

#endif
