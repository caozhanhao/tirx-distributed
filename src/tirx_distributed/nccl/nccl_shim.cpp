// Minimal on-demand compiled C++ host shim for tirx-distributed (NCCL Device API).
//
// Compiled once per host via `tirx_distributed.common.shim` against the local
// `<nccl.h>` + `<nccl_device/host.h>` so struct ABI evolution across NCCL
// releases never breaks Python ctypes bindings. Covers LSA / Multimem /
// Barrier / GIN host setup, effective devComm introspection, and host window
// pointer queries.

#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device/host.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

extern "C" {

typedef struct TirxDistNcclDevCommConfig {
  // LSA / Multimem / Barriers
  int32_t lsa_multimem;
  int32_t barrier_count;
  int32_t lsa_barrier_count;
  int32_t rail_gin_barrier_count;
  int32_t world_gin_barrier_count;

  // GIN
  int32_t gin_force_enable;
  int32_t gin_context_count;
  int32_t gin_signal_count;
  int32_t gin_counter_count;
  int32_t gin_connection_type;       // ncclGinConnectionType_t
  int32_t gin_exclusive_contexts;
  int32_t gin_queue_depth;
  int32_t gin_type;                  // ncclGinType_t (0 = auto)
  int32_t gin_strong_signals_required;
  int32_t gin_va_signals_required;
  int32_t gin_custom_stride;
} TirxDistNcclDevCommConfig;

typedef struct TirxDistNcclProperties {
  int32_t rank;
  int32_t nranks;
  int32_t cuda_dev;
  int32_t device_api_support;
  int32_t multimem_support;
  int32_t gin_type;
  int32_t railed_gin_type;
  int32_t n_lsa_teams;
  uint64_t dev_comm_runtime_size;
} TirxDistNcclProperties;

typedef struct TirxDistNcclDevCommInfo {
  int32_t rank;
  int32_t nranks;
  int32_t lsa_rank;
  int32_t lsa_size;
  uint32_t gin_context_count;
  int32_t gin_signal_count;
  int32_t gin_counter_count;
  int32_t gin_backend_type;          // ncclNetDeviceType (0=none, 2=proxy, 3=gdaki, 4=gpi, 5=efa_gda)
  uint64_t dev_comm_bytes;
} TirxDistNcclDevCommInfo;

int32_t tirx_dist_nccl_compile_version(void) {
#if defined(NCCL_VERSION_CODE)
  return static_cast<int32_t>(NCCL_VERSION_CODE);
#else
  return 0;
#endif
}

int tirx_dist_nccl_version(int32_t* out_version) {
  if (!out_version) return static_cast<int>(ncclInvalidArgument);
  int ver = 0;
  ncclResult_t res = ncclGetVersion(&ver);
  *out_version = static_cast<int32_t>(ver);
  return static_cast<int>(res);
}

const char* tirx_dist_nccl_error_string(int err) {
  return ncclGetErrorString(static_cast<ncclResult_t>(err));
}

int tirx_dist_nccl_get_unique_id(uint8_t out_id[NCCL_UNIQUE_ID_BYTES]) {
  if (!out_id) return static_cast<int>(ncclInvalidArgument);
  ncclUniqueId uid;
  std::memset(&uid, 0, sizeof(uid));
  ncclResult_t res = ncclGetUniqueId(&uid);
  if (res == ncclSuccess) {
    std::memcpy(out_id, uid.internal, NCCL_UNIQUE_ID_BYTES);
  }
  return static_cast<int>(res);
}

int tirx_dist_nccl_comm_init_rank(
    void** out_comm, int32_t nranks, const uint8_t id[NCCL_UNIQUE_ID_BYTES], int32_t rank) {
  if (!out_comm || !id) return static_cast<int>(ncclInvalidArgument);
  ncclUniqueId uid;
  std::memcpy(uid.internal, id, NCCL_UNIQUE_ID_BYTES);
  ncclComm_t comm = nullptr;
  ncclResult_t res = ncclCommInitRank(&comm, nranks, uid, rank);
  *out_comm = reinterpret_cast<void*>(comm);
  return static_cast<int>(res);
}

int tirx_dist_nccl_comm_destroy(void* comm_ptr) {
  if (!comm_ptr) return static_cast<int>(ncclSuccess);
  return static_cast<int>(ncclCommDestroy(reinterpret_cast<ncclComm_t>(comm_ptr)));
}

int tirx_dist_nccl_query_properties(void* comm_ptr, TirxDistNcclProperties* out_props) {
  if (!comm_ptr || !out_props) return static_cast<int>(ncclInvalidArgument);
  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  ncclResult_t res = ncclCommQueryProperties(reinterpret_cast<ncclComm_t>(comm_ptr), &props);
  if (res != ncclSuccess) return static_cast<int>(res);

  std::memset(out_props, 0, sizeof(*out_props));
  out_props->rank = props.rank;
  out_props->nranks = props.nRanks;
  out_props->cuda_dev = props.cudaDev;
  out_props->device_api_support = props.deviceApiSupport ? 1 : 0;
  out_props->multimem_support = props.multimemSupport ? 1 : 0;
  out_props->gin_type = static_cast<int32_t>(props.ginType);
  out_props->n_lsa_teams = props.nLsaTeams;
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 30, 0)
  out_props->railed_gin_type = static_cast<int32_t>(props.railedGinType);
#endif
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 0)
  out_props->dev_comm_runtime_size = static_cast<uint64_t>(props.devCommRuntimeVersionSize);
#else
  out_props->dev_comm_runtime_size = static_cast<uint64_t>(sizeof(ncclDevComm_t));
#endif
  return static_cast<int>(ncclSuccess);
}

int tirx_dist_nccl_dev_comm_create(
    void* comm_ptr,
    const TirxDistNcclDevCommConfig* cfg,
    void** out_host_dev_comm,
    void** out_gpu_dev_comm,
    TirxDistNcclDevCommInfo* out_info) {
  if (!comm_ptr || !cfg || !out_host_dev_comm || !out_gpu_dev_comm || !out_info) {
    return static_cast<int>(ncclInvalidArgument);
  }
  ncclComm_t comm = reinterpret_cast<ncclComm_t>(comm_ptr);

  // Keep useRuntimeVersion=false so NCCL populates outDevComm in the exact
  // compile-time header layout (`reqs.version == NCCL_VERSION_CODE`) that matches
  // both this shim and our NVCC JIT `<nccl_device.h>`, letting NCCL's built-in
  // devCompat layer translate cleanly when runtime libnccl.so is newer.
  const size_t dev_comm_bytes = sizeof(ncclDevComm_t);

  ncclDevCommRequirements_t reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.lsaMultimem = (cfg->lsa_multimem != 0);
  reqs.barrierCount = cfg->barrier_count;
  reqs.lsaBarrierCount = cfg->lsa_barrier_count;
  reqs.railGinBarrierCount = cfg->rail_gin_barrier_count;
  reqs.ginForceEnable = (cfg->gin_force_enable != 0);
  reqs.ginContextCount = cfg->gin_context_count;
  reqs.ginSignalCount = cfg->gin_signal_count;
  reqs.ginCounterCount = cfg->gin_counter_count;
  reqs.ginExclusiveContexts = (cfg->gin_exclusive_contexts != 0);
  reqs.ginQueueDepth = cfg->gin_queue_depth;
  reqs.ginConnectionType = static_cast<ncclGinConnectionType_t>(cfg->gin_connection_type);
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 30, 0)
  reqs.worldGinBarrierCount = cfg->world_gin_barrier_count;
#endif
#if defined(NCCL_VERSION_CODE) && NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 0)
  reqs.ginStrongSignalsRequired = (cfg->gin_strong_signals_required != 0);
  reqs.ginVaSignalsRequired = (cfg->gin_va_signals_required != 0);
  reqs.ginCustomStride = cfg->gin_custom_stride > 0 ? cfg->gin_custom_stride : 1;
  reqs.ginType = static_cast<ncclGinType_t>(cfg->gin_type);
  reqs.useRuntimeVersion = false;
#endif

  void* host_buf = std::calloc(1, dev_comm_bytes);
  if (!host_buf) return static_cast<int>(ncclSystemError);

  ncclResult_t res = ncclDevCommCreate(comm, &reqs, reinterpret_cast<ncclDevComm_t*>(host_buf));
  if (res != ncclSuccess) {
    std::free(host_buf);
    return static_cast<int>(res);
  }

  void* gpu_buf = nullptr;
  cudaError_t cerr = cudaMalloc(&gpu_buf, dev_comm_bytes);
  if (cerr != cudaSuccess) {
    ncclDevCommDestroy(comm, reinterpret_cast<const ncclDevComm_t*>(host_buf));
    std::free(host_buf);
    return static_cast<int>(ncclUnhandledCudaError);
  }

  cerr = cudaMemcpy(gpu_buf, host_buf, dev_comm_bytes, cudaMemcpyHostToDevice);
  if (cerr != cudaSuccess) {
    cudaFree(gpu_buf);
    ncclDevCommDestroy(comm, reinterpret_cast<const ncclDevComm_t*>(host_buf));
    std::free(host_buf);
    return static_cast<int>(ncclUnhandledCudaError);
  }

  const ncclDevComm_t* dev = reinterpret_cast<const ncclDevComm_t*>(host_buf);
  std::memset(out_info, 0, sizeof(*out_info));
  out_info->rank = dev->rank;
  out_info->nranks = dev->nRanks;
  out_info->lsa_rank = dev->lsaRank;
  out_info->lsa_size = dev->lsaSize;
  out_info->gin_context_count = dev->ginContextCount;
  out_info->gin_signal_count = dev->ginSignalCount;
  out_info->gin_counter_count = dev->ginCounterCount;
  out_info->gin_backend_type =
      (dev->ginConnectionCount > 0) ? static_cast<int32_t>(dev->ginNetDeviceTypes[0]) : 0;
  out_info->dev_comm_bytes = static_cast<uint64_t>(dev_comm_bytes);

  *out_host_dev_comm = host_buf;
  *out_gpu_dev_comm = gpu_buf;
  return static_cast<int>(ncclSuccess);
}

int tirx_dist_nccl_dev_comm_destroy(void* comm_ptr, void* host_dev_comm, void* gpu_dev_comm) {
  cudaError_t cerr = cudaSuccess;
  if (gpu_dev_comm) {
    cerr = cudaFree(gpu_dev_comm);
  }
  ncclResult_t res = ncclSuccess;
  if (comm_ptr && host_dev_comm) {
    res = ncclDevCommDestroy(
        reinterpret_cast<ncclComm_t>(comm_ptr),
        reinterpret_cast<const ncclDevComm_t*>(host_dev_comm));
  }
  if (host_dev_comm) {
    std::free(host_dev_comm);
  }
  if (res != ncclSuccess) {
    return static_cast<int>(res);
  }
  if (cerr != cudaSuccess) {
    return static_cast<int>(ncclUnhandledCudaError);
  }
  return static_cast<int>(ncclSuccess);
}

int tirx_dist_nccl_mem_alloc(void** out_ptr, uint64_t nbytes) {
  if (!out_ptr) return static_cast<int>(ncclInvalidArgument);
  return static_cast<int>(ncclMemAlloc(out_ptr, static_cast<size_t>(nbytes)));
}

int tirx_dist_nccl_mem_free(void* ptr) {
  if (!ptr) return static_cast<int>(ncclSuccess);
  return static_cast<int>(ncclMemFree(ptr));
}

int tirx_dist_nccl_window_register(
    void* comm_ptr, void* buf_ptr, uint64_t nbytes, int32_t win_flags, void** out_win) {
  if (!comm_ptr || !buf_ptr || !out_win) return static_cast<int>(ncclInvalidArgument);
  ncclWindow_t win = nullptr;
  ncclResult_t res = ncclCommWindowRegister(
      reinterpret_cast<ncclComm_t>(comm_ptr),
      buf_ptr,
      static_cast<size_t>(nbytes),
      &win,
      win_flags);
  *out_win = reinterpret_cast<void*>(win);
  return static_cast<int>(res);
}

int tirx_dist_nccl_window_deregister(void* comm_ptr, void* win_ptr) {
  if (!comm_ptr || !win_ptr) return static_cast<int>(ncclSuccess);
  return static_cast<int>(ncclCommWindowDeregister(
      reinterpret_cast<ncclComm_t>(comm_ptr), reinterpret_cast<ncclWindow_t>(win_ptr)));
}

int tirx_dist_nccl_get_lsa_device_pointer(
    void* win_ptr, uint64_t offset, int32_t lsa_rank, void** out_ptr) {
  if (!win_ptr || !out_ptr) return static_cast<int>(ncclInvalidArgument);
  return static_cast<int>(ncclGetLsaDevicePointer(
      reinterpret_cast<ncclWindow_t>(win_ptr), static_cast<size_t>(offset), lsa_rank, out_ptr));
}

int tirx_dist_nccl_get_peer_device_pointer(
    void* win_ptr, uint64_t offset, int32_t peer, void** out_ptr) {
  if (!win_ptr || !out_ptr) return static_cast<int>(ncclInvalidArgument);
  return static_cast<int>(ncclGetPeerDevicePointer(
      reinterpret_cast<ncclWindow_t>(win_ptr), static_cast<size_t>(offset), peer, out_ptr));
}

int tirx_dist_nccl_get_lsa_multimem_device_pointer(
    void* win_ptr, uint64_t offset, void** out_ptr) {
  if (!win_ptr || !out_ptr) return static_cast<int>(ncclInvalidArgument);
  return static_cast<int>(ncclGetLsaMultimemDevicePointer(
      reinterpret_cast<ncclWindow_t>(win_ptr), static_cast<size_t>(offset), out_ptr));
}

}  // extern "C"
