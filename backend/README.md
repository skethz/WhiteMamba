# GPU backend

[`whitemamba/`](whitemamba/) contains the encrypted model source and component checks. [`fideslib/`](fideslib/) contains the FIDESlib integration sources used by the GPU implementation. The model source is preserved without arithmetic changes.

The build requires Linux, a CUDA-capable C++ toolchain, CMake 3.25.2 or newer, NCCL, OpenFHE, and a compatible FIDESlib installation that exports `fideslib::fideslib`. The integration files require the matching complete FIDESlib source tree and its dependencies.

After installing those dependencies, configure the model with their installation prefixes:

```bash
cmake -S backend/whitemamba -B build/whitemamba \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="/path/to/fideslib/install;/path/to/nccl"
cmake --build build/whitemamba --target whitemamba_nlayer -j
```

If NCCL is installed outside the search path, pass `-DNCCL_LIBRARY=/path/to/libnccl.so`. Supply the public weight binary and per-site normalization fits for the intended workload. Those inputs and compiled dependencies are not included in this repository.

The additional CMake targets are `whitemamba_faithful`, `conv_unittest`, and `wm_pt_stats`. Measurement definitions are in the [profiling guide](../docs/reproduction.md#profiling).
