// SPDX-License-Identifier: Apache-2.0

//! The Vulkan device through ash: the loader, the instance, one physical device, a compute queue, and one-shot submits.
//!
//! Vulkan only. The device is the proof the work is on the accelerator (microbenchmark): the
//! probe names it by what the driver says, never by a flag.

use ash::vk;
use std::ffi::CStr;

pub type VkRes<T> = Result<T, String>;

pub(crate) fn vkerr(what: &str) -> impl Fn(vk::Result) -> String + '_ {
    move |e| format!("{what}: {e:?}")
}

/// The loader, by the first door that opens: INCUBATOR_VK_LOADER, the platform's default name, then the known homes.
pub fn load_entry() -> VkRes<(ash::Entry, String)> {
    let mut tried = Vec::new();
    if let Ok(p) = std::env::var("INCUBATOR_VK_LOADER") {
        match unsafe { ash::Entry::load_from(&p) } {
            Ok(e) => return Ok((e, p)),
            Err(e) => return Err(format!("INCUBATOR_VK_LOADER={p}: {e}")),
        }
    }
    match unsafe { ash::Entry::load() } {
        Ok(e) => return Ok((e, "default (platform loader name)".into())),
        Err(e) => tried.push(format!("default: {e}")),
    }
    let mut homes: Vec<String> = Vec::new();
    if cfg!(target_os = "macos") {
        if let Ok(sdk) = std::env::var("VULKAN_SDK") {
            homes.push(format!("{sdk}/macOS/lib/libvulkan.1.dylib"));
            homes.push(format!("{sdk}/macOS/lib/libMoltenVK.dylib"));
            homes.push(format!("{sdk}/lib/libMoltenVK.dylib"));
        }
        let arm_lib = ["", "opt", "home"].join("/") + "brew/lib";
        homes.push(format!("{arm_lib}/libvulkan.1.dylib"));
        homes.push("/usr/local/lib/libvulkan.1.dylib".to_string());
        homes.push(format!("{arm_lib}/libMoltenVK.dylib"));
    } else {
        homes.extend([
            "/usr/lib/x86_64-linux-gnu/libvulkan.so.1".to_string(),
            "/usr/lib64/libvulkan.so.1".to_string(),
            "/usr/lib/libvulkan.so.1".to_string(),
        ]);
    }
    for h in &homes {
        if std::path::Path::new(h).exists() {
            match unsafe { ash::Entry::load_from(h) } {
                Ok(e) => return Ok((e, h.clone())),
                Err(e) => tried.push(format!("{h}: {e}")),
            }
        }
    }
    Err(format!("no Vulkan loader opened ({})", tried.join("; ")))
}

pub fn version_string(v: u32) -> String {
    format!("{}.{}.{}", vk::api_version_major(v), vk::api_version_minor(v), vk::api_version_patch(v))
}

pub(crate) fn cstr_field(raw: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = raw.iter().take_while(|c| **c != 0).map(|c| *c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// An instance made the way every Incubator door makes it: API 1.3 where the loader has it (1.2 at least), and
/// portability enumeration where the loader offers it (MoltenVK lists only through it).
pub struct Instance {
    pub entry: ash::Entry,
    pub loader: String,
    pub instance: ash::Instance,
    pub api: u32,
    pub portability: bool,
}

impl Instance {
    pub fn new() -> VkRes<Self> {
        let (entry, loader) = load_entry()?;
        let loader_api = unsafe { entry.try_enumerate_instance_version() }.map_err(vkerr("instance version"))?.unwrap_or(vk::API_VERSION_1_0);
        if loader_api < vk::API_VERSION_1_2 {
            return Err(format!("loader {loader} offers Vulkan {}; Incubator needs 1.2", version_string(loader_api)));
        }
        let api = loader_api.min(vk::API_VERSION_1_3);
        let exts = unsafe { entry.enumerate_instance_extension_properties(None) }.map_err(vkerr("instance extensions"))?;
        let has = |n: &CStr| exts.iter().any(|e| e.extension_name_as_c_str().map(|s| s == n).unwrap_or(false));
        let portability = has(ash::khr::portability_enumeration::NAME);
        let mut names = Vec::new();
        if portability {
            names.push(ash::khr::portability_enumeration::NAME.as_ptr());
        }
        let app = vk::ApplicationInfo::default().application_name(c"incubator").engine_name(c"incubator").api_version(api);
        let mut ci = vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&names);
        if portability {
            ci = ci.flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        }
        let instance = unsafe { entry.create_instance(&ci, None) }.map_err(vkerr("create instance"))?;
        Ok(Instance { entry, loader, instance, api, portability })
    }

    pub fn physical_devices(&self) -> VkRes<Vec<vk::PhysicalDevice>> {
        unsafe { self.instance.enumerate_physical_devices() }.map_err(vkerr("enumerate devices"))
    }

    pub fn device_extensions(&self, pd: vk::PhysicalDevice) -> Vec<String> {
        unsafe { self.instance.enumerate_device_extension_properties(pd) }
            .unwrap_or_default()
            .iter()
            .map(|e| cstr_field(&e.extension_name))
            .collect()
    }

    /// The device Incubator works on: explicit index if given, else INCUBATOR_VK_DEVICE (an index) if named,
    /// else the discrete GPU with largest `DEVICE_LOCAL` heap, else the integrated GPU with largest
    /// `DEVICE_LOCAL` heap, else the first device listed.
    pub fn pick(&self) -> VkRes<(usize, vk::PhysicalDevice)> {
        self.pick_index(None)
    }

    /// Select a physical device by explicit index, env override, or GPU preference.
    pub fn pick_index(&self, explicit: Option<usize>) -> VkRes<(usize, vk::PhysicalDevice)> {
        let pds = self.physical_devices()?;
        if pds.is_empty() {
            return Err("the loader lists no Vulkan device".into());
        }
        if let Some(i) = explicit {
            return pds.get(i).map(|p| (i, *p)).ok_or(format!("vk-device={i}: only {} devices", pds.len()));
        }
        if let Ok(i) = std::env::var("INCUBATOR_VK_DEVICE") {
            let i: usize = i.parse().map_err(|_| format!("INCUBATOR_VK_DEVICE={i} is not an index"))?;
            return pds.get(i).map(|p| (i, *p)).ok_or(format!("INCUBATOR_VK_DEVICE={i}: only {} devices", pds.len()));
        }
        let candidates: Vec<(vk::PhysicalDeviceType, u64)> = pds
            .iter()
            .map(|p| {
                let props = unsafe { self.instance.get_physical_device_properties(*p) };
                let mem = unsafe { self.instance.get_physical_device_memory_properties(*p) };
                let vram_bytes: u64 = mem.memory_heaps[..mem.memory_heap_count as usize]
                    .iter()
                    .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                    .fold(0u64, |acc, h| acc.saturating_add(h.size));
                (props.device_type, vram_bytes)
            })
            .collect();
        let i = select_preferred_gpu_index(&candidates).unwrap_or(0);
        Ok((i, pds[i]))
    }
}

/// Pure device selector: prefer `DISCRETE_GPU` (largest `DEVICE_LOCAL` heap, tie-breaking by lowest
/// index) over `INTEGRATED_GPU` (largest `DEVICE_LOCAL` heap), falling back to index `0`.
pub fn select_preferred_gpu_index(candidates: &[(vk::PhysicalDeviceType, u64)]) -> Option<usize> {
    if candidates.is_empty() {
        return None;
    }
    let best_of = |want: vk::PhysicalDeviceType| -> Option<usize> {
        let mut best: Option<(usize, u64)> = None;
        for (idx, &(dt, vram)) in candidates.iter().enumerate() {
            if dt != want {
                continue;
            }
            if best.is_none_or(|(_, bv)| vram > bv) {
                best = Some((idx, vram));
            }
        }
        best.map(|(idx, _)| idx)
    };
    best_of(vk::PhysicalDeviceType::DISCRETE_GPU)
        .or_else(|| best_of(vk::PhysicalDeviceType::INTEGRATED_GPU))
        .or(Some(0))
}

impl Drop for Instance {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// The one definition of the seat's driver (microbenchmark: verify by what the driver says). gpu-host's GPU is read through Mesa
/// RADV: `driverID` MESA_RADV and `driverName` "radv", both. MoltenVK, AMDVLK (AMD_OPEN_SOURCE), the AMD proprietary
/// driver, llvmpipe and a mismatched pair are refused. `driver_id` is ash's Debug name of the driver id.
pub fn radv_refusal(driver_id: &str, driver_name: &str) -> Option<String> {
    let name_ok = driver_name.trim().eq_ignore_ascii_case("radv");
    if driver_id == "MESA_RADV" && name_ok {
        return None;
    }
    Some(format!(
        "driver {driver_id} / \"{driver_name}\" is not RADV (driverID MESA_RADV, driverName \"radv\"): nothing here is read as the seat's"
    ))
}

/// The opened device: one compute queue, one command pool, its limits and memory types.
pub struct Gpu {
    pub device: ash::Device,
    pub physical: vk::PhysicalDevice,
    pub index: usize,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub props: vk::PhysicalDeviceProperties,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub max_memory_allocation: u64,
    pub driver_id: vk::DriverId,
    /// The driver's own name (`driverName`): Mesa's RADV says "radv".
    pub driver_name: String,
    pub name: String,
    /// The subgroup size the driver reports for compute (a kernel's WARP / SubGroupSize spec constant).
    pub subgroup_size: u32,
    /// The subgroup sizes a pipeline may require, when subgroup size control is enabled (else None).
    pub subgroup_range: Option<(u32, u32)>,
    /// computeFullSubgroups enabled (a pipeline may require full subgroups).
    pub full_subgroups: bool,
    /// shaderFloat16 enabled (the fp16 variants may run).
    pub shader_float16: bool,
    /// storageBuffer16BitAccess enabled (a kernel may read uint16 from a storage buffer: matmul_bf16u16_f32).
    pub storage_buffer16: bool,
    /// shaderDenormPreserveFloat32 (Vulkan 1.2 float controls): a shader may keep f32 subnormals (SPIR-V DenormPreserve 32).
    /// RADV flushes them in a shader that names no float mode; torch (HIP on the same card, the CPU) keeps them.
    pub denorm_preserve_f32: bool,
    /// timestampValidBits of the queue family this device submits on (0: that queue cannot write a timestamp).
    pub timestamp_valid_bits: u32,
    /// VK_KHR_cooperative_matrix and vulkanMemoryModel enabled: only under INCUBATOR_LIFT_F16_COOPMAT=1 (E3's L4), refused by name
    /// on a device without them; off, the device is opened exactly as before
    pub coopmat: bool,
    /// VK_KHR_shader_bfloat16 with bf16 cooperative matrices enabled (under the same lift, where the device has them; else false)
    pub coopmat_bf16: bool,
    /// True when `VK_KHR_cooperative_matrix` reports a 16x16x16 `FLOAT16 x FLOAT16 + FLOAT32 -> FLOAT32` subgroup matrix.
    pub coopmat_f16_f32: bool,
    /// VK_EXT_external_memory_host enabled (only when opened via `open_index_with_host_import`).
    pub ext_memory_host: bool,
    /// Minimum host pointer alignment reported by VK_EXT_external_memory_host (0 when unavailable).
    pub min_imported_host_ptr_alignment: u64,
    pool: vk::CommandPool,
    // Dropped last: the device is destroyed before the instance.
    pub inst: Instance,
}

impl Gpu {
    pub fn open() -> VkRes<Self> {
        Self::open_index(None)
    }

    pub fn open_index(explicit: Option<usize>) -> VkRes<Self> {
        Self::open_index_with_host_import(explicit, false)
    }

    /// Open a Vulkan compute device, optionally enabling `VK_EXT_external_memory_host` when present.
    pub fn open_index_with_host_import(explicit: Option<usize>, want_host_import: bool) -> VkRes<Self> {
        let inst = Instance::new()?;
        let (index, physical) = inst.pick_index(explicit)?;
        let i = &inst.instance;
        let props = unsafe { i.get_physical_device_properties(physical) };
        let memory = unsafe { i.get_physical_device_memory_properties(physical) };
        let exts = inst.device_extensions(physical);
        let has_ext = |n: &str| exts.iter().any(|e| e == n);
        let sgsc_ok = props.api_version >= vk::API_VERSION_1_3 || has_ext("VK_EXT_subgroup_size_control");
        let ext_host_ok = want_host_import && has_ext("VK_EXT_external_memory_host");
        let mut maint3 = vk::PhysicalDeviceMaintenance3Properties::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut sgsc_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut float_controls = vk::PhysicalDeviceFloatControlsProperties::default();
        let mut host_mem_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        {
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut maint3).push_next(&mut driver).push_next(&mut subgroup).push_next(&mut float_controls);
            if sgsc_ok {
                p2 = p2.push_next(&mut sgsc_props);
            }
            if ext_host_ok {
                p2 = p2.push_next(&mut host_mem_props);
            }
            unsafe { i.get_physical_device_properties2(physical, &mut p2) };
        }
        let families = unsafe { i.get_physical_device_queue_family_properties(physical) };
        let queue_family = families
            .iter()
            .enumerate()
            // A compute-only family first (the async compute queue), else any family with compute.
            .min_by_key(|(_, q)| (!q.queue_flags.contains(vk::QueueFlags::COMPUTE), q.queue_flags.contains(vk::QueueFlags::GRAPHICS)))
            .filter(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .map(|(n, _)| n as u32)
            .ok_or("no queue family with compute")?;

        let mut names = Vec::new();
        if has_ext("VK_KHR_portability_subset") {
            names.push(c"VK_KHR_portability_subset".as_ptr());
        }
        if sgsc_ok && props.api_version < vk::API_VERSION_1_3 {
            names.push(c"VK_EXT_subgroup_size_control".as_ptr());
        }
        let ext_memory_host = ext_host_ok && host_mem_props.min_imported_host_pointer_alignment > 0;
        if ext_memory_host {
            names.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
        let mut f16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut s16 = vk::PhysicalDevice16BitStorageFeatures::default();
        let mut sgsc = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let base_features = {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f16).push_next(&mut s16);
            if sgsc_ok {
                f2 = f2.push_next(&mut sgsc);
            }
            unsafe { i.get_physical_device_features2(physical, &mut f2) };
            f2.features
        };
        // What the forward kernels may ask for, where the device has it; nothing it lacks is asked.
        let features = vk::PhysicalDeviceFeatures::default().shader_int16(base_features.shader_int16 == vk::TRUE);
        let mut want_f16 = vk::PhysicalDeviceShaderFloat16Int8Features::default()
            .shader_float16(f16.shader_float16 == vk::TRUE)
            .shader_int8(f16.shader_int8 == vk::TRUE);
        let mut want_s16 = vk::PhysicalDevice16BitStorageFeatures::default()
            .storage_buffer16_bit_access(s16.storage_buffer16_bit_access == vk::TRUE)
            .uniform_and_storage_buffer16_bit_access(s16.uniform_and_storage_buffer16_bit_access == vk::TRUE);
        let size_control = sgsc_ok && sgsc.subgroup_size_control == vk::TRUE;
        let full_subgroups = sgsc_ok && sgsc.compute_full_subgroups == vk::TRUE;
        let mut want_sgsc = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
            .subgroup_size_control(size_control)
            .compute_full_subgroups(full_subgroups);
        // L4 (INCUBATOR_LIFT_F16_COOPMAT=1): the cooperative-matrix extension, its feature and the memory model its shaders
        // name; refused by name where the device lacks any of them. Off, nothing below is asked of the device.
        let coopmat = crate::lift::on(crate::lift::Lift::F16Coopmat).map_err(|e| e.to_string())?;
        let mut want_cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut want_vmm = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
        use super::probe::{ShaderBfloat16FeaturesKHR, STYPE_SHADER_BFLOAT16_FEATURES_KHR};
        let mut want_bf16 = ShaderBfloat16FeaturesKHR {
            s_type: vk::StructureType::from_raw(STYPE_SHADER_BFLOAT16_FEATURES_KHR),
            p_next: std::ptr::null_mut(),
            shader_bfloat16_type: vk::FALSE,
            shader_bfloat16_dot_product: vk::FALSE,
            shader_bfloat16_cooperative_matrix: vk::FALSE,
        };
        let mut coopmat_bf16 = false;
        let mut coopmat_f16_f32 = false;
        if coopmat {
            if !has_ext("VK_KHR_cooperative_matrix") {
                return Err("INCUBATOR_LIFT_F16_COOPMAT refused: the device has no VK_KHR_cooperative_matrix".into());
            }
            let mut cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut vmm = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut cm).push_next(&mut vmm);
            unsafe { i.get_physical_device_features2(physical, &mut f2) };
            if cm.cooperative_matrix != vk::TRUE || vmm.vulkan_memory_model != vk::TRUE {
                return Err(format!(
                    "INCUBATOR_LIFT_F16_COOPMAT refused: cooperativeMatrix {} vulkanMemoryModel {}",
                    cm.cooperative_matrix, vmm.vulkan_memory_model
                ));
            }
            let ci_ext = ash::khr::cooperative_matrix::Instance::new(&inst.entry, i);
            if let Ok(props_list) = unsafe { ci_ext.get_physical_device_cooperative_matrix_properties(physical) } {
                coopmat_f16_f32 = props_list.iter().any(|p| {
                    p.m_size == 16
                        && p.n_size == 16
                        && p.k_size == 16
                        && p.a_type == vk::ComponentTypeKHR::FLOAT16
                        && p.b_type == vk::ComponentTypeKHR::FLOAT16
                        && p.c_type == vk::ComponentTypeKHR::FLOAT32
                        && p.result_type == vk::ComponentTypeKHR::FLOAT32
                        && p.scope == vk::ScopeKHR::SUBGROUP
                });
            }
            names.push(c"VK_KHR_cooperative_matrix".as_ptr());
            want_cm = want_cm.cooperative_matrix(true);
            want_vmm = want_vmm.vulkan_memory_model(true).vulkan_memory_model_device_scope(vmm.vulkan_memory_model_device_scope == vk::TRUE);
            if has_ext("VK_KHR_shader_bfloat16") {
                let mut bf = ShaderBfloat16FeaturesKHR { s_type: want_bf16.s_type, p_next: std::ptr::null_mut(), shader_bfloat16_type: vk::FALSE, shader_bfloat16_dot_product: vk::FALSE, shader_bfloat16_cooperative_matrix: vk::FALSE };
                let mut f2 = vk::PhysicalDeviceFeatures2 { p_next: &mut bf as *mut ShaderBfloat16FeaturesKHR as *mut std::ffi::c_void, ..Default::default() };
                unsafe { i.get_physical_device_features2(physical, &mut f2) };
                if bf.shader_bfloat16_type == vk::TRUE && bf.shader_bfloat16_cooperative_matrix == vk::TRUE {
                    names.push(c"VK_KHR_shader_bfloat16".as_ptr());
                    want_bf16.shader_bfloat16_type = vk::TRUE;
                    want_bf16.shader_bfloat16_cooperative_matrix = vk::TRUE;
                    coopmat_bf16 = true;
                }
            }
        }
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(queue_family).queue_priorities(&prio)];
        let mut dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&names)
            .enabled_features(&features)
            .push_next(&mut want_f16)
            .push_next(&mut want_s16);
        if sgsc_ok {
            dci = dci.push_next(&mut want_sgsc);
        }
        if coopmat {
            dci = dci.push_next(&mut want_cm).push_next(&mut want_vmm);
        }
        if coopmat_bf16 {
            // ash 0.38 has no type for it (probe.rs spells it): chained by hand at the head of the create info's p_next
            want_bf16.p_next = dci.p_next as *mut std::ffi::c_void;
            dci.p_next = &want_bf16 as *const ShaderBfloat16FeaturesKHR as *const std::ffi::c_void;
        }
        let device = unsafe { i.create_device(physical, &dci, None) }.map_err(vkerr("create device"))?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let pci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = match unsafe { device.create_command_pool(&pci, None) } {
            Ok(p) => p,
            Err(e) => {
                unsafe { device.destroy_device(None) };
                return Err(format!("command pool: {e:?}"));
            }
        };
        let name = cstr_field(&props.device_name);
        Ok(Gpu {
            device,
            physical,
            index,
            queue,
            queue_family,
            props,
            memory,
            max_memory_allocation: maint3.max_memory_allocation_size,
            driver_id: driver.driver_id,
            driver_name: cstr_field(&driver.driver_name),
            name,
            subgroup_size: subgroup.subgroup_size,
            subgroup_range: size_control.then_some((sgsc_props.min_subgroup_size, sgsc_props.max_subgroup_size)),
            full_subgroups,
            shader_float16: f16.shader_float16 == vk::TRUE,
            storage_buffer16: s16.storage_buffer16_bit_access == vk::TRUE,
            denorm_preserve_f32: float_controls.shader_denorm_preserve_float32 == vk::TRUE,
            timestamp_valid_bits: families[queue_family as usize].timestamp_valid_bits,
            coopmat,
            coopmat_bf16,
            coopmat_f16_f32,
            ext_memory_host,
            min_imported_host_ptr_alignment: if ext_memory_host { host_mem_props.min_imported_host_pointer_alignment } else { 0 },
            pool,
            inst,
        })
    }

    /// MoltenVK (the Mac): its numbers are numerics only, never a timing claim.
    pub fn numerics_only(&self) -> bool {
        self.driver_id == vk::DriverId::MOLTENVK
    }

    /// Why this device is not the seat's driver (None when it is RADV), by what the driver says.
    pub fn driver_refusal(&self) -> Option<String> {
        radv_refusal(&format!("{:?}", self.driver_id), &self.driver_name)
    }

    /// The seat's driver or nothing: gpu-host serves on RADV, and a number read on any other driver is not gpu-host's. Only an
    /// explicit local-shape run (`--local-shape`, off-box numerics) passes a driver that is not RADV.
    pub fn require_radv(&self, local_shape: bool) -> VkRes<()> {
        match self.driver_refusal() {
            Some(why) if !local_shape => Err(why),
            _ => Ok(()),
        }
    }

    /// Why this device cannot time a dispatch by its own clock (timestamp.rs), or None when it can.
    pub fn timestamp_refusal(&self) -> Option<String> {
        let l = self.limits();
        super::timestamp::timestamp_refusal(&self.name, l.timestamp_compute_and_graphics == vk::TRUE, self.timestamp_valid_bits, l.timestamp_period)
    }

    pub fn limits(&self) -> &vk::PhysicalDeviceLimits {
        &self.props.limits
    }

    /// Record one command buffer, submit it, and wait for it whole. The command buffer is freed after.
    /// Record `record` into a command buffer and submit it with a fence, without waiting: the work runs while the host goes on
    /// (the device tape's chunked recorder). `finish` waits for it and frees what it held.
    pub fn submit_async(&self, record: impl FnOnce(vk::CommandBuffer)) -> VkRes<(vk::CommandBuffer, vk::Fence)> {
        let d = &self.device;
        let ai = vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let cb = unsafe { d.allocate_command_buffers(&ai) }.map_err(vkerr("allocate command buffer"))?[0];
        let fence = match unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(f) => f,
            Err(e) => {
                unsafe { d.free_command_buffers(self.pool, &[cb]) };
                return Err(format!("fence: {e:?}"));
            }
        };
        let run = || -> VkRes<()> {
            unsafe {
                d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vkerr("begin"))?;
            }
            record(cb);
            unsafe {
                d.end_command_buffer(cb).map_err(vkerr("end"))?;
                let cbs = [cb];
                let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
                d.queue_submit(self.queue, &si, fence).map_err(vkerr("submit"))?;
            }
            Ok(())
        };
        match run() {
            Ok(()) => Ok((cb, fence)),
            Err(e) => {
                unsafe {
                    d.destroy_fence(fence, None);
                    d.free_command_buffers(self.pool, &[cb]);
                }
                Err(e)
            }
        }
    }

    /// Wait for a `submit_async`'s work and free its command buffer and fence.
    pub fn finish(&self, cb: vk::CommandBuffer, fence: vk::Fence) -> VkRes<()> {
        let d = &self.device;
        let r = unsafe { d.wait_for_fences(&[fence], true, u64::MAX) }.map_err(vkerr("wait"));
        unsafe {
            d.destroy_fence(fence, None);
            d.free_command_buffers(self.pool, &[cb]);
        }
        r
    }

    pub fn submit_once(&self, record: impl FnOnce(vk::CommandBuffer)) -> VkRes<()> {
        let d = &self.device;
        let ai = vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let cb = unsafe { d.allocate_command_buffers(&ai) }.map_err(vkerr("allocate command buffer"))?[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(vkerr("fence"));
        let run = || -> VkRes<()> {
            let fence = fence.clone()?;
            unsafe {
                d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                    .map_err(vkerr("begin"))?;
            }
            record(cb);
            unsafe {
                d.end_command_buffer(cb).map_err(vkerr("end"))?;
                let cbs = [cb];
                let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
                d.queue_submit(self.queue, &si, fence).map_err(vkerr("submit"))?;
                d.wait_for_fences(&[fence], true, u64::MAX).map_err(vkerr("wait"))?;
            }
            Ok(())
        };
        let out = run();
        unsafe {
            if let Ok(f) = fence {
                d.destroy_fence(f, None);
            }
            d.free_command_buffers(self.pool, &[cb]);
        }
        out
    }

    /// The first memory type with all of `want`, allowed by `type_bits`.
    pub fn memory_type(&self, type_bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.memory.memory_type_count).find(|&t| type_bits & (1 << t) != 0 && self.memory.memory_types[t as usize].property_flags.contains(want))
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_string_reads_major_minor_patch() {
        assert_eq!(version_string(vk::make_api_version(0, 1, 3, 281)), "1.3.281");
    }

    #[test]
    fn cstr_field_stops_at_nul() {
        let raw: Vec<std::ffi::c_char> = b"Radeon 8060S\0junk".iter().map(|b| *b as std::ffi::c_char).collect();
        assert_eq!(cstr_field(&raw), "Radeon 8060S");
    }

    #[test]
    fn radv_is_the_only_driver_the_seat_accepts() {
        assert_eq!(radv_refusal("MESA_RADV", "radv"), None);
        assert_eq!(radv_refusal("MESA_RADV", "RADV"), None);
        // MoltenVK (the Mac), AMDVLK, the AMD proprietary driver, llvmpipe, a Mesa driver that is not RADV.
        for (id, name) in [
            ("MOLTENVK", "MoltenVK"),
            ("AMD_OPEN_SOURCE", "AMD open-source driver"),
            ("AMD_PROPRIETARY", "AMD proprietary driver"),
            ("MESA_LLVMPIPE", "llvmpipe"),
            ("MESA_ANV", "Intel open-source Mesa driver"),
        ] {
            let why = radv_refusal(id, name).unwrap_or_else(|| panic!("{id} / {name} must be refused"));
            assert!(why.contains(id) && why.contains("not RADV"), "{why}");
        }
        // The id and the name must both say RADV: a mismatched pair is not read as the seat's.
        assert!(radv_refusal("MOLTENVK", "radv").is_some());
        assert!(radv_refusal("MESA_RADV", "MoltenVK").is_some());
        assert!(radv_refusal("", "").is_some());
    }

    #[test]
    fn select_preferred_gpu_prefers_discrete_largest_vram_over_igpu() {
        let gib = 1u64 << 30;
        // Empty list -> None
        assert_eq!(select_preferred_gpu_index(&[]), None);
        // iGPU at index 0 + 32 GiB discrete GPU at index 1 -> picks discrete index 1!
        assert_eq!(
            select_preferred_gpu_index(&[
                (vk::PhysicalDeviceType::INTEGRATED_GPU, 2 * gib),
                (vk::PhysicalDeviceType::DISCRETE_GPU, 32 * gib),
            ]),
            Some(1)
        );
        // Two discrete GPUs (16 GiB at 0, 32 GiB at 2) + iGPU at 1 -> picks largest discrete (2)
        assert_eq!(
            select_preferred_gpu_index(&[
                (vk::PhysicalDeviceType::DISCRETE_GPU, 16 * gib),
                (vk::PhysicalDeviceType::INTEGRATED_GPU, 64 * gib),
                (vk::PhysicalDeviceType::DISCRETE_GPU, 32 * gib),
            ]),
            Some(2)
        );
        // Tie among discrete GPUs -> lowest index wins
        assert_eq!(
            select_preferred_gpu_index(&[
                (vk::PhysicalDeviceType::CPU, 0),
                (vk::PhysicalDeviceType::DISCRETE_GPU, 32 * gib),
                (vk::PhysicalDeviceType::DISCRETE_GPU, 32 * gib),
            ]),
            Some(1)
        );
        // Integrated-only (e.g. UMA APU) -> picks largest integrated GPU
        assert_eq!(
            select_preferred_gpu_index(&[
                (vk::PhysicalDeviceType::CPU, 0),
                (vk::PhysicalDeviceType::INTEGRATED_GPU, 96 * gib),
            ]),
            Some(1)
        );
        // Software-only fallback -> index 0
        assert_eq!(select_preferred_gpu_index(&[(vk::PhysicalDeviceType::CPU, 0)]), Some(0));
    }

    #[test]
    fn the_driver_ids_are_spelled_as_ash_prints_them() {
        assert_eq!(format!("{:?}", vk::DriverId::MESA_RADV), "MESA_RADV");
        assert_eq!(format!("{:?}", vk::DriverId::MOLTENVK), "MOLTENVK");
        assert_eq!(format!("{:?}", vk::DriverId::AMD_OPEN_SOURCE), "AMD_OPEN_SOURCE");
    }

    #[test]
    #[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
    fn device_opens() {
        let g = Gpu::open().expect("asked to run, but the device did not open");
        assert!(!g.name.is_empty());
        assert!(g.limits().max_storage_buffer_range > 0);
        assert!(g.subgroup_size > 0);
    }
}
