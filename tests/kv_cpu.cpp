// The page manager of the GPU engine (src/native/cuda/kv.cu, unmodified) compiled for the CPU against
// tests/cuda_shim/cuda_runtime.h. Tests and the scripted engine's Muse page model only.
#include "../src/native/cuda/kv.cu"
namespace housho::native::cuda {
cudaStream_t hs() { return nullptr; }
}
