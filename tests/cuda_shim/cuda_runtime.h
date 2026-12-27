// CPU shim of the few CUDA runtime calls cuda/kv.cu makes, so that the page manager itself (handles, reference
// counts, copy on write, window trims, host tier, shared arena) can be built and tested without a GPU. TESTS ONLY:
// this directory is on the include path of the targets that compile tests/kv_cpu.cpp and of nothing else.
//   * "device" memory is host memory; every copy and fill happens at the call (streams have no queue);
//   * an event is complete after it has been queried HOUSHO_SHIM_EVENT_LAG times (default 0: at once) or synchronized,
//     so the paths that park pages until an event completes are taken.
// What it cannot show: ordering errors between streams. Those are covered on the GPU (tests/muse_kv_ring_check.cpp).
#pragma once
#include <cstdlib>
#include <cstring>

typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorNotReady = 34, cudaErrorMemoryAllocation = 2 };
typedef void * cudaStream_t;
struct ShimEvent { int queries_left; };
typedef ShimEvent * cudaEvent_t;
enum { cudaEventDefault = 0, cudaEventDisableTiming = 2, cudaHostAllocDefault = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };

inline int shim_event_lag() { static const int lag = getenv("HOUSHO_SHIM_EVENT_LAG") ? atoi(getenv("HOUSHO_SHIM_EVENT_LAG")) : 0; return lag; }
inline const char * cudaGetErrorString(cudaError_t e) { return e == cudaSuccess ? "no error" : e == cudaErrorNotReady ? "not ready" : "shim error"; }
inline cudaError_t cudaMalloc(void ** p, size_t n) { *p = n ? malloc(n) : nullptr; return n && !*p ? cudaErrorMemoryAllocation : cudaSuccess; }
template <class T> inline cudaError_t cudaMalloc(T ** p, size_t n) { void * v = nullptr; const cudaError_t e = cudaMalloc(&v, n); *p = (T *) v; return e; }
inline cudaError_t cudaFree(void * p) { free(p); return cudaSuccess; }
inline cudaError_t cudaHostAlloc(void ** p, size_t n, unsigned) { return cudaMalloc(p, n); }
inline cudaError_t cudaFreeHost(void * p) { free(p); return cudaSuccess; }
inline cudaError_t cudaMemset(void * p, int v, size_t n) { if (n) memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void * p, int v, size_t n, cudaStream_t = nullptr) { if (n) memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void * d, const void * s, size_t n, cudaMemcpyKind) { if (n) memmove(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void * d, const void * s, size_t n, cudaMemcpyKind, cudaStream_t = nullptr) { if (n) memmove(d, s, n); return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t * e, unsigned) { *e = new ShimEvent{0}; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t = nullptr) { e->queries_left = shim_event_lag(); return cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t e) { if (e->queries_left > 0) { --e->queries_left; return cudaErrorNotReady; } return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) { e->queries_left = 0; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float * ms, cudaEvent_t, cudaEvent_t) { *ms = 0; return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
