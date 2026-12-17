// Header-free CPython C-API trampoline for zero-copy DLPack capsules.
//
// Compiled once on demand via ``tirx_distributed.common.shim`` with zero
// ``<Python.h>`` / ``python3-dev`` dependency. Function pointers for the
// stable CPython Limited API symbols are supplied once from Python via
// ``ctypes.pythonapi``.
//
// Why a C trampoline instead of a Python ``ctypes.CFUNCTYPE`` callback:
// - C consumers (NumPy, PyTorch, CuPy, JAX) frequently ``Py_DECREF`` a rejected
//   DLPack capsule *while an exception is already pending* (``PyErr_Occurred()``).
//   Executing any Python code inside a ``ctypes`` callback under a pending
//   exception triggers ``SystemError`` / clobbers the active exception and leaks
//   the export lease.
// - Consumer tensor deleters may also run on C++ threads without holding the
//   GIL or during interpreter shutdown.
//
// This trampoline saves/restores the pending exception via ``PyErr_Fetch`` /
// ``PyErr_Restore``, acquires the GIL via ``PyGILState_Ensure`` /
// ``PyGILState_Release``, and owns the export lease as a ``PyObject*`` reference.
// Checking ``Py_IsInitialized()`` skips cleanup after shutdown; consumers
// should release tensors before interpreter finalization starts.

#include <cstddef>
#include <cstdint>

extern "C" {

typedef struct TirxDistDLDevice {
  int32_t device_type;
  int32_t device_id;
} TirxDistDLDevice;

typedef struct TirxDistDLDataType {
  uint8_t code;
  uint8_t bits;
  uint16_t lanes;
} TirxDistDLDataType;

typedef struct TirxDistDLTensor {
  void* data;
  TirxDistDLDevice device;
  int32_t ndim;
  TirxDistDLDataType dtype;
  int64_t* shape;
  int64_t* strides;
  uint64_t byte_offset;
} TirxDistDLTensor;

struct TirxDistDLManagedTensor;
typedef void (*TirxDistDLDeleter)(struct TirxDistDLManagedTensor* self);

typedef struct TirxDistDLManagedTensor {
  TirxDistDLTensor dl_tensor;
  void* manager_ctx;
  TirxDistDLDeleter deleter;
} TirxDistDLManagedTensor;

static_assert(sizeof(void*) != 8 || sizeof(TirxDistDLManagedTensor) == 64,
              "Unexpected LP64 DLManagedTensor ABI size");

typedef void (*TirxDistCapsuleDestructor)(void* capsule);

typedef struct TirxDistPyApi {
  void (*Py_IncRef)(void* obj);
  void (*Py_DecRef)(void* obj);
  int (*Py_IsInitialized)(void);
  int (*PyGILState_Ensure)(void);
  void (*PyGILState_Release)(int state);
  void (*PyErr_Fetch)(void** ptype, void** pvalue, void** ptraceback);
  void (*PyErr_Restore)(void* type, void* value, void* traceback);
  void* (*PyCapsule_New)(void* pointer, const char* name, TirxDistCapsuleDestructor destructor);
  int (*PyCapsule_IsValid)(void* capsule, const char* name);
  void* (*PyCapsule_GetPointer)(void* capsule, const char* name);
} TirxDistPyApi;

static TirxDistPyApi g_api = {};
static int g_initialized = 0;
static const char kDLTensorName[] = "dltensor";

int tirx_dist_dlpack_init(const TirxDistPyApi* api) {
  if (!api || !api->Py_IncRef || !api->Py_DecRef || !api->Py_IsInitialized ||
      !api->PyGILState_Ensure || !api->PyGILState_Release || !api->PyErr_Fetch ||
      !api->PyErr_Restore || !api->PyCapsule_New || !api->PyCapsule_IsValid ||
      !api->PyCapsule_GetPointer) {
    return -1;
  }
  g_api = *api;
  g_initialized = 1;
  return 0;
}

static void release_managed_ctx(TirxDistDLManagedTensor* managed, int ensure_gil) {
  if (!managed || !g_initialized) return;
  if (!g_api.Py_IsInitialized()) return;

  void* ctx = managed->manager_ctx;
  managed->manager_ctx = nullptr;
  if (!ctx) return;

  int gstate = 0;
  if (ensure_gil) {
    gstate = g_api.PyGILState_Ensure();
  }
  void* exc_type = nullptr;
  void* exc_val = nullptr;
  void* exc_tb = nullptr;
  g_api.PyErr_Fetch(&exc_type, &exc_val, &exc_tb);
  g_api.Py_DecRef(ctx);
  g_api.PyErr_Restore(exc_type, exc_val, exc_tb);
  if (ensure_gil) {
    g_api.PyGILState_Release(gstate);
  }
}

static void tirx_dist_dlpack_deleter(TirxDistDLManagedTensor* managed) {
  release_managed_ctx(managed, /*ensure_gil=*/1);
}

static void tirx_dist_dlpack_capsule_destructor(void* capsule) {
  if (!capsule || !g_initialized) return;
  if (!g_api.Py_IsInitialized()) return;

  void* exc_type = nullptr;
  void* exc_val = nullptr;
  void* exc_tb = nullptr;
  g_api.PyErr_Fetch(&exc_type, &exc_val, &exc_tb);
  if (g_api.PyCapsule_IsValid(capsule, kDLTensorName)) {
    void* ptr = g_api.PyCapsule_GetPointer(capsule, kDLTensorName);
    if (ptr) {
      auto* managed = static_cast<TirxDistDLManagedTensor*>(ptr);
      void* ctx = managed->manager_ctx;
      managed->manager_ctx = nullptr;
      if (ctx) {
        g_api.Py_DecRef(ctx);
      }
    }
  }
  g_api.PyErr_Restore(exc_type, exc_val, exc_tb);
}

void* tirx_dist_dlpack_create_capsule(void* managed_ptr, void* lease_obj) {
  if (!managed_ptr || !lease_obj || !g_initialized) return nullptr;
  auto* managed = static_cast<TirxDistDLManagedTensor*>(managed_ptr);
  managed->manager_ctx = lease_obj;
  managed->deleter = &tirx_dist_dlpack_deleter;
  g_api.Py_IncRef(lease_obj);
  void* cap =
      g_api.PyCapsule_New(managed_ptr, kDLTensorName, &tirx_dist_dlpack_capsule_destructor);
  if (!cap) {
    managed->manager_ctx = nullptr;
    managed->deleter = nullptr;
    g_api.Py_DecRef(lease_obj);
    return nullptr;
  }
  return cap;
}

}  // extern "C"
