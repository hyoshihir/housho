// Cached CUDA device capabilities used to adapt launch parameters and memory policy
// across discrete HBM GPUs (A100 / SM80) and unified-memory Blackwell GPUs (GX10 / GB10 / SM121).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <mutex>

namespace housho::native::cuda {

struct DeviceInfo {
    int device = 0;
    int sm_major = 8;
    int sm_minor = 0;
    int num_sms = 108;
    int max_smem_optin = 166912;
    int l2_bytes = 40 * 1024 * 1024;
    bool integrated = false;          // true on GB10 / DGX Spark unified LPDDR5X
    bool can_map_host_memory = false;
    size_t total_global_mem = 0;

    bool is_blackwell() const { return sm_major >= 12; }
    bool is_gx10() const { return integrated && sm_major >= 12; }
    unsigned int pinned_alloc_flags() const {
        return (integrated && can_map_host_memory) ? cudaHostAllocMapped : cudaHostAllocDefault;
    }
};

inline const DeviceInfo & device_info(int device = -1) {
    static constexpr int kMaxDev = 16;
    static DeviceInfo cache[kMaxDev];
    static bool valid[kMaxDev] = {};
    static std::mutex mu;

    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) device = 0;
    }
    if (device < 0 || device >= kMaxDev) device = 0;

    std::lock_guard<std::mutex> lk(mu);
    if (!valid[device]) {
        DeviceInfo d;
        d.device = device;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            d.sm_major = prop.major;
            d.sm_minor = prop.minor;
            d.num_sms = prop.multiProcessorCount;
            d.l2_bytes = prop.l2CacheSize;
            d.integrated = prop.integrated != 0;
            d.can_map_host_memory = prop.canMapHostMemory != 0;
            d.total_global_mem = prop.totalGlobalMem;
        }
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess && optin > 0) {
            d.max_smem_optin = optin;
        }
        cache[device] = d;
        valid[device] = true;
    }
    return cache[device];
}

}  // namespace housho::native::cuda
