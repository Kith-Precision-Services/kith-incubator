// SPDX-License-Identifier: Apache-2.0

// f32 subnormals kept, in the _dp variant of a device tape kernel (build.rs compiles each twice; -DDENORM_PRESERVE here).
// A shader that names no float mode gets the driver's: RADV flushes f32 subnormals to zero there, where torch (HIP on the same
// discrete GPU, and the CPU) keeps them. A hidden unit deep in GELU's tail has a grad of subnormals in torch and of exact zeros on a
// flushing device: rtie1-seed-tie2's step 1082, unit 1426, the whole row of 1.weight (2175 claimed) gone. DenormPreserve 32
// is SPIR-V's float controls (core from Vulkan 1.2; the device must report shaderDenormPreserveFloat32, vk::devtape asks).
#ifdef DENORM_PRESERVE
#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4464], 4459, 32);
#endif
