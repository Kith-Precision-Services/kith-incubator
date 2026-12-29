// SPDX-License-Identifier: Apache-2.0

//! M0's read: what the device says it can do, before any claim.
//!
//! VK_KHR_cooperative_matrix (its types and sizes), VK_KHR_shader_bfloat16, shaderFloat16, maxStorageBufferRange and
//! maxBufferSize, the subgroup size, the device's name and driver; and the box's memory beside the seat (gtt.rs).
//! Read only: nothing is allocated on the device.

use super::device::{cstr_field, version_string, Gpu, Instance};
use super::gtt;
use ash::vk;
use serde::Serialize;
use serde_json::{json, Value};
use std::ffi::c_void;

/// VkPhysicalDeviceShaderBfloat16FeaturesKHR. ash 0.38 (Vulkan headers 1.3.281) predates VK_KHR_shader_bfloat16
/// (extension 142, headers 1.4.311), so its struct is spelled here from the registry.
#[repr(C)]
pub(crate) struct ShaderBfloat16FeaturesKHR {
    pub(crate) s_type: vk::StructureType,
    pub(crate) p_next: *mut c_void,
    pub(crate) shader_bfloat16_type: vk::Bool32,
    pub(crate) shader_bfloat16_dot_product: vk::Bool32,
    pub(crate) shader_bfloat16_cooperative_matrix: vk::Bool32,
}

/// VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR = 1000141000 (extension 142).
pub(crate) const STYPE_SHADER_BFLOAT16_FEATURES_KHR: i32 = 1_000_141_000;
const BFLOAT16_EXT: &str = "VK_KHR_shader_bfloat16";
const COOPMAT_EXT: &str = "VK_KHR_cooperative_matrix";

/// VkComponentTypeKHR by name; VK_COMPONENT_TYPE_BFLOAT16_KHR is 1000141000 (the bfloat16 extension).
pub fn component_name(c: i32) -> String {
    match c {
        0 => "float16".into(),
        1 => "float32".into(),
        2 => "float64".into(),
        3 => "sint8".into(),
        4 => "sint16".into(),
        5 => "sint32".into(),
        6 => "sint64".into(),
        7 => "uint8".into(),
        8 => "uint16".into(),
        9 => "uint32".into(),
        10 => "uint64".into(),
        1_000_141_000 => "bfloat16".into(),
        1_000_491_000 => "sint8_packed".into(),
        1_000_491_001 => "uint8_packed".into(),
        1_000_491_002 => "float8_e4m3".into(),
        1_000_491_003 => "float8_e5m2".into(),
        n => format!("unknown({n})"),
    }
}

pub fn scope_name(s: i32) -> &'static str {
    match s {
        1 => "device",
        2 => "workgroup",
        3 => "subgroup",
        5 => "queue_family",
        _ => "unknown",
    }
}

fn device_type(t: vk::PhysicalDeviceType) -> &'static str {
    match t {
        vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated_gpu",
        vk::PhysicalDeviceType::DISCRETE_GPU => "discrete_gpu",
        vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual_gpu",
        vk::PhysicalDeviceType::CPU => "cpu",
        _ => "other",
    }
}

fn b(x: vk::Bool32) -> bool {
    x == vk::TRUE
}

/// One device's read.
fn read_device(inst: &Instance, pd: vk::PhysicalDevice, index: usize) -> Value {
    let i = &inst.instance;
    let exts = inst.device_extensions(pd);
    let has = |n: &str| exts.iter().any(|e| e == n);
    let base = unsafe { i.get_physical_device_properties(pd) };
    let dev_api = base.api_version;
    let core13 = dev_api >= vk::API_VERSION_1_3;

    // Properties.
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut maint3 = vk::PhysicalDeviceMaintenance3Properties::default();
    let mut maint4 = vk::PhysicalDeviceMaintenance4Properties::default();
    let mut sgsc = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut coop_props = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
    let has_m4 = core13 || has("VK_KHR_maintenance4");
    let has_sgsc = core13 || has("VK_EXT_subgroup_size_control");
    let has_coop = has(COOPMAT_EXT);
    {
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver).push_next(&mut subgroup).push_next(&mut maint3);
        if has_m4 {
            p2 = p2.push_next(&mut maint4);
        }
        if has_sgsc {
            p2 = p2.push_next(&mut sgsc);
        }
        if has_coop {
            p2 = p2.push_next(&mut coop_props);
        }
        unsafe { i.get_physical_device_properties2(pd, &mut p2) };
    }

    // Features.
    let mut f16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut s16 = vk::PhysicalDevice16BitStorageFeatures::default();
    let mut coop_f = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let has_bf16 = has(BFLOAT16_EXT);
    let mut bf16 = ShaderBfloat16FeaturesKHR {
        s_type: vk::StructureType::from_raw(STYPE_SHADER_BFLOAT16_FEATURES_KHR),
        p_next: std::ptr::null_mut(),
        shader_bfloat16_type: vk::FALSE,
        shader_bfloat16_dot_product: vk::FALSE,
        shader_bfloat16_cooperative_matrix: vk::FALSE,
    };
    {
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f16).push_next(&mut s16);
        if has_coop {
            f2 = f2.push_next(&mut coop_f);
        }
        if has_bf16 {
            // Chain the hand-spelled struct at the head of the pNext list (ash's push_next does the same).
            bf16.p_next = f2.p_next;
            f2.p_next = &mut bf16 as *mut ShaderBfloat16FeaturesKHR as *mut c_void;
        }
        unsafe { i.get_physical_device_features2(pd, &mut f2) };
    }

    let coop_list: Value = if has_coop {
        let ci = ash::khr::cooperative_matrix::Instance::new(&inst.entry, i);
        match unsafe { ci.get_physical_device_cooperative_matrix_properties(pd) } {
            Ok(v) => Value::Array(
                v.iter()
                    .map(|p| {
                        json!({
                            "m": p.m_size, "n": p.n_size, "k": p.k_size,
                            "a": component_name(p.a_type.as_raw()), "b": component_name(p.b_type.as_raw()),
                            "c": component_name(p.c_type.as_raw()), "result": component_name(p.result_type.as_raw()),
                            "saturating": b(p.saturating_accumulation), "scope": scope_name(p.scope.as_raw()),
                        })
                    })
                    .collect(),
            ),
            Err(e) => json!({"error": format!("{e:?}")}),
        }
    } else {
        Value::Array(vec![])
    };

    let mem = unsafe { i.get_physical_device_memory_properties(pd) };
    let heaps: Vec<Value> = (0..mem.memory_heap_count as usize)
        .map(|h| {
            let heap = mem.memory_heaps[h];
            let types: Vec<String> = (0..mem.memory_type_count as usize)
                .filter(|t| mem.memory_types[*t].heap_index as usize == h)
                .map(|t| format!("{:?}", mem.memory_types[t].property_flags))
                .collect();
            json!({
                "index": h, "bytes": heap.size, "gib": (heap.size as f64 / gtt::GIB * 100.0).round() / 100.0,
                "device_local": heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL), "types": types,
            })
        })
        .collect();

    let l = &base.limits;
    let moltenvk = driver.driver_id == vk::DriverId::MOLTENVK;
    let radv_why = super::device::radv_refusal(&format!("{:?}", driver.driver_id), &cstr_field(&driver.driver_name));
    let of_note = [
        COOPMAT_EXT,
        BFLOAT16_EXT,
        "VK_NV_cooperative_matrix2",
        "VK_KHR_16bit_storage",
        "VK_KHR_shader_float16_int8",
        "VK_KHR_shader_integer_dot_product",
        "VK_EXT_subgroup_size_control",
        "VK_KHR_maintenance4",
        "VK_EXT_memory_budget",
        "VK_KHR_portability_subset",
    ];
    let present: serde_json::Map<String, Value> = of_note.iter().map(|n| (n.to_string(), Value::Bool(has(n)))).collect();
    json!({
        "index": index,
        "name": cstr_field(&base.device_name),
        "type": device_type(base.device_type),
        "vendor_id": format!("{:#06x}", base.vendor_id),
        "device_id": format!("{:#06x}", base.device_id),
        "api": version_string(dev_api),
        "driver": {
            "id": format!("{:?}", driver.driver_id),
            "name": cstr_field(&driver.driver_name),
            "info": cstr_field(&driver.driver_info),
            "version": base.driver_version,
            "conformance": format!("{}.{}.{}.{}", driver.conformance_version.major, driver.conformance_version.minor,
                                   driver.conformance_version.subminor, driver.conformance_version.patch),
        },
        "cooperative_matrix": {
            "extension": has_coop,
            "feature": b(coop_f.cooperative_matrix),
            "stages": format!("{:?}", coop_props.cooperative_matrix_supported_stages),
            "types": coop_list,
        },
        "shader_bfloat16": {
            "extension": has_bf16,
            "type": b(bf16.shader_bfloat16_type),
            "dot_product": b(bf16.shader_bfloat16_dot_product),
            "cooperative_matrix": b(bf16.shader_bfloat16_cooperative_matrix),
        },
        "shader_float16": b(f16.shader_float16),
        "shader_int8": b(f16.shader_int8),
        "storage_buffer_16bit": b(s16.storage_buffer16_bit_access),
        "max_storage_buffer_range": l.max_storage_buffer_range,
        "max_buffer_size": if has_m4 { json!(maint4.max_buffer_size) } else { Value::Null },
        "max_memory_allocation_size": maint3.max_memory_allocation_size,
        "max_push_constants_size": l.max_push_constants_size,
        "max_compute_shared_memory_size": l.max_compute_shared_memory_size,
        "max_compute_work_group_invocations": l.max_compute_work_group_invocations,
        "max_compute_work_group_count": l.max_compute_work_group_count,
        "min_storage_buffer_offset_alignment": l.min_storage_buffer_offset_alignment,
        "subgroup": {
            "size": subgroup.subgroup_size,
            "min_size": if has_sgsc { json!(sgsc.min_subgroup_size) } else { Value::Null },
            "max_size": if has_sgsc { json!(sgsc.max_subgroup_size) } else { Value::Null },
            "operations": format!("{:?}", subgroup.supported_operations),
        },
        "memory_heaps": heaps,
        "extensions_of_note": present,
        "extension_count": exts.len(),
        "numerics_only": moltenvk,
        "radv": radv_why.is_none(),
        "radv_refusal": radv_why,
        "timing_note": if moltenvk { "MoltenVK: numerics only, never a timing claim" } else { "a read, not a bench: no timing is claimed by M0" },
    })
}


/// What every probe names before it reads a device: the verb, the host, the box's memory beside the seat, the pin.
fn header(margin_gib: f64) -> Result<Value, String> {
    let budget = serde_json::to_value(gtt::budget(margin_gib)?).unwrap_or(Value::Null);
    Ok(json!({
        "verb": "probe",
        "incubator": env!("CARGO_PKG_VERSION"),
        "milestone": "M0",
        "host": hostname(),
        "ts": now_utc(),
        "host_memory": budget,
    }))
}

/// The reads the probe makes, in order; `--dry-run` names them and makes none of the device's.
pub const READS: [&str; 6] = [
    "Vulkan loader and instance (portability enumeration where offered)",
    "every physical device: name, type, driver, API, conformance",
    "VK_KHR_cooperative_matrix (types, sizes, scope), VK_KHR_shader_bfloat16, shaderFloat16, 16-bit storage",
    "maxStorageBufferRange, maxBufferSize, maxMemoryAllocationSize, push constants, shared memory, workgroups",
    "subgroup size and its control range, memory heaps and types",
    "sysfs card*/device/mem_info_gtt_{used,total} and /proc/meminfo MemAvailable: LIMIT = min of the two less the margin",
];

/// The probe's plan without opening the Vulkan loader: the box's memory (sysfs and meminfo, read only), the pin, and
/// the device reads it would make. Never a device claim.
pub fn probe_dry_run(margin_gib: f64) -> (bool, Value) {
    match header(margin_gib) {
        Ok(base) => (
            true,
            merge(base, json!({"ok": true, "dry_run": true, "device": "not opened (dry run)", "would_read": READS})),
        ),
        Err(e) => (false, json!({"verb": "probe", "ok": false, "dry_run": true, "error": e})),
    }
}

/// Why the picked device is not the seat's driver (None when it is RADV): read from the probe's own device rows, so the
/// one definition (`device::radv_refusal`) decides, here as in `Gpu`.
fn picked_refusal(devices: &[Value], picked: &Value) -> Option<String> {
    let Some(d) = picked.as_u64().and_then(|n| devices.get(n as usize)) else {
        return Some(format!("no device was picked ({picked}): nothing here is read as the seat's"));
    };
    super::device::radv_refusal(d["driver"]["id"].as_str().unwrap_or(""), d["driver"]["name"].as_str().unwrap_or(""))
}

/// What the silicon says about bf16 and cooperative matrices, read from the one device read (`read_device`) so the
/// probe and the microbench cannot disagree. The bench prints it beside every number (microbenchmark: match dtype to
/// silicon) and refuses a bf16 kernel timing when the device does not advertise VK_KHR_shader_bfloat16.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SiliconCaps {
    pub device: String,
    /// VK_KHR_shader_bfloat16 is in the device's extension list.
    pub bf16_extension: bool,
    pub bf16_type: bool,
    pub bf16_dot_product: bool,
    pub bf16_cooperative_matrix: bool,
    /// VK_KHR_cooperative_matrix is in the device's extension list, and its feature bit.
    pub coopmat_extension: bool,
    pub coopmat_feature: bool,
    /// Each coopmat shape the device lists, `MxNxK A*B+C->R scope`.
    pub coopmat_types: Vec<String>,
    /// storageBuffer16BitAccess (VK_KHR_16bit_storage, core in 1.1): a 16-bit value may be read from a storage buffer.
    pub storage_buffer_16bit: bool,
}

impl SiliconCaps {
    /// From one device's `read_device` JSON. A device that says nothing carries nothing (fail closed).
    pub fn from_device_json(d: &Value) -> Self {
        let flag = |v: &Value, k: &str| v.get(k).and_then(Value::as_bool).unwrap_or(false);
        let (bf, cm) = (&d["shader_bfloat16"], &d["cooperative_matrix"]);
        let text = |t: &Value, k: &str| t.get(k).and_then(Value::as_str).unwrap_or("?").to_string();
        let coopmat_types = cm["types"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter(|t| t.get("m").is_some())
                    .map(|t| {
                        format!(
                            "{}x{}x{} {}*{}+{}->{} {}",
                            t["m"], t["n"], t["k"], text(t, "a"), text(t, "b"), text(t, "c"), text(t, "result"), text(t, "scope")
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        SiliconCaps {
            device: d["name"].as_str().unwrap_or("?").to_string(),
            bf16_extension: flag(bf, "extension"),
            bf16_type: flag(bf, "type"),
            bf16_dot_product: flag(bf, "dot_product"),
            bf16_cooperative_matrix: flag(bf, "cooperative_matrix"),
            coopmat_extension: flag(cm, "extension"),
            coopmat_feature: flag(cm, "feature"),
            coopmat_types,
            storage_buffer_16bit: flag(d, "storage_buffer_16bit"),
        }
    }

    /// Why a kernel that reads 16-bit values from a storage buffer cannot run here, or None when the device advertises
    /// storageBuffer16BitAccess. A device that says nothing is refused (fail closed).
    pub fn storage16_refusal(&self) -> Option<String> {
        (!self.storage_buffer_16bit).then(|| {
            format!("{} does not advertise storageBuffer16BitAccess (VK_KHR_16bit_storage); a uint16 storage read is not built on it", self.device)
        })
    }

    /// Why a bf16 kernel timing is not read here, or None when the device advertises bf16 (the extension and its type
    /// feature). The refusal names the extension and what the device did say.
    pub fn bf16_refusal(&self) -> Option<String> {
        let seen = format!(
            "{} says VK_KHR_shader_bfloat16 {}, shaderBFloat16Type {}, VK_KHR_cooperative_matrix {}",
            self.device,
            if self.bf16_extension { "present" } else { "absent" },
            self.bf16_type,
            if self.coopmat_extension { "present" } else { "absent" },
        );
        if !self.bf16_extension {
            Some(format!("VK_KHR_shader_bfloat16 is not advertised ({seen}); a bf16 kernel timing is not read on a dtype the silicon does not carry (microbenchmark)"))
        } else if !self.bf16_type {
            Some(format!("VK_KHR_shader_bfloat16 is advertised but shaderBFloat16Type is false ({seen}); a bf16 kernel timing is not read on it (microbenchmark)"))
        } else {
            None
        }
    }
}

/// The open device's silicon read, through the probe's own device read.
pub fn silicon_caps(gpu: &Gpu) -> SiliconCaps {
    SiliconCaps::from_device_json(&read_device(&gpu.inst, gpu.physical, gpu.index))
}

/// The whole probe: every device, the one Incubator picks, and the box's memory beside the seat. The picked device
/// must be RADV (gpu-host's driver, by driverID and driverName): any other driver is refused (`ok:false`, exit 1, the
/// devices still read beside the error) unless `local_shape` names an off-box run, which reads the shape only and
/// never writes a microbench result.
pub fn probe(margin_gib: f64, local_shape: bool) -> (bool, Value) {
    let base = match header(margin_gib) {
        Ok(b) => b,
        Err(e) => return (false, json!({"verb": "probe", "ok": false, "error": e})),
    };
    let inst = match Instance::new() {
        Ok(i) => i,
        Err(e) => return (false, merge(base, json!({"ok": false, "error": e}))),
    };
    let pds = match inst.physical_devices() {
        Ok(p) => p,
        Err(e) => return (false, merge(base, json!({"ok": false, "loader": inst.loader, "error": e}))),
    };
    let devices: Vec<Value> = pds.iter().enumerate().map(|(n, pd)| read_device(&inst, *pd, n)).collect();
    let picked = inst.pick().map(|(n, _)| json!(n)).unwrap_or_else(|e| json!({"error": e}));
    let refused = picked_refusal(&devices, &picked).filter(|_| !local_shape);
    let ok = !devices.is_empty() && refused.is_none();
    (
        ok,
        merge(
            base,
            json!({
                "ok": ok,
                "local_shape": local_shape,
                "microbench": "never written by a probe",
                "error": refused.map(|why| format!("refused: {why}")),
                "loader": inst.loader,
                "instance_api": version_string(inst.api),
                "portability_enumeration": inst.portability,
                "picked": picked,
                "devices": devices,
            }),
        ),
    )
}

fn merge(mut a: Value, b: Value) -> Value {
    if let (Some(a), Value::Object(b)) = (a.as_object_mut(), b) {
        a.extend(b);
    }
    a
}

pub fn hostname() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .or_else(|| std::process::Command::new("hostname").output().ok().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()))
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

/// UTC now as 2026-11-30T12:00:00Z, without a date crate.
pub fn now_utc() -> String {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let (days, rem) = (s / 86_400, s % 86_400);
    // Civil from days (Howard Hinnant's algorithm).
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn component_names_cover_the_types_m0_reads() {
        assert_eq!(component_name(0), "float16");
        assert_eq!(component_name(1), "float32");
        assert_eq!(component_name(1_000_141_000), "bfloat16");
        assert_eq!(component_name(42), "unknown(42)");
        assert_eq!(scope_name(3), "subgroup");
    }

    fn fake_caps(bf16_ext: bool, bf16_type: bool) -> SiliconCaps {
        SiliconCaps {
            device: "fake gfx1151".into(),
            bf16_extension: bf16_ext,
            bf16_type,
            bf16_dot_product: false,
            bf16_cooperative_matrix: false,
            coopmat_extension: true,
            coopmat_feature: true,
            coopmat_types: vec![],
            storage_buffer_16bit: true,
        }
    }

    #[test]
    fn storage16_read_from_the_device_json_and_refused_when_absent() {
        let c = SiliconCaps::from_device_json(&json!({"name": "dev", "storage_buffer_16bit": true}));
        assert!(c.storage_buffer_16bit && c.storage16_refusal().is_none());
        let why = SiliconCaps::from_device_json(&json!({"name": "dev"})).storage16_refusal().expect("says nothing: refused");
        assert!(why.contains("storageBuffer16BitAccess"), "{why}");
    }

    #[test]
    fn bf16_refusal_names_the_extension_when_absent() {
        let why = fake_caps(false, false).bf16_refusal().expect("no extension, no bf16 timing");
        assert!(why.contains("VK_KHR_shader_bfloat16") && why.contains("not advertised") && why.contains("fake gfx1151"), "{why}");
        let why = fake_caps(true, false).bf16_refusal().expect("extension without the type feature refuses too");
        assert!(why.contains("shaderBFloat16Type is false"), "{why}");
        assert!(fake_caps(true, true).bf16_refusal().is_none());
    }

    #[test]
    fn caps_read_from_the_device_json_the_probe_writes() {
        let d = json!({
            "name": "AMD RADV GFX1151",
            "cooperative_matrix": {"extension": true, "feature": true, "types": [
                {"m": 16, "n": 16, "k": 16, "a": "float16", "b": "float16", "c": "float32", "result": "float32", "saturating": false, "scope": "subgroup"}]},
            "shader_bfloat16": {"extension": false, "type": false, "dot_product": false, "cooperative_matrix": false},
        });
        let c = SiliconCaps::from_device_json(&d);
        assert_eq!(c.device, "AMD RADV GFX1151");
        assert!(!c.bf16_extension && c.coopmat_extension && c.coopmat_feature);
        assert_eq!(c.coopmat_types, vec!["16x16x16 float16*float16+float32->float32 subgroup".to_string()]);
        assert!(c.bf16_refusal().is_some());
        // a device that says nothing carries nothing: fail closed
        assert!(SiliconCaps::from_device_json(&json!({})).bf16_refusal().is_some());
    }

    #[test]
    fn bfloat16_struct_matches_the_registry_layout() {
        // sType (4) + pad (4) + pNext (8) + three VkBool32 (12) + pad (4) on a 64-bit host.
        assert_eq!(std::mem::size_of::<ShaderBfloat16FeaturesKHR>(), 32);
    }

    #[test]
    fn now_utc_is_iso() {
        let t = now_utc();
        assert_eq!(t.len(), 20);
        assert!(t.ends_with('Z') && t.as_bytes()[10] == b'T');
    }

    #[test]
    fn dry_run_opens_no_device() {
        let (ok, v) = probe_dry_run(8.0);
        assert!(ok, "{v}");
        assert_eq!(v["dry_run"], true);
        assert!(v.get("devices").is_none() && v.get("loader").is_none(), "a dry run names no device: {v}");
        assert_eq!(v["would_read"].as_array().unwrap().len(), READS.len());
        assert_eq!(v["host_memory"]["margin_gib"], 8.0);
    }


    fn device_row(id: &str, name: &str) -> Value {
        json!({"name": "stand-in", "driver": {"id": id, "name": name}})
    }

    #[test]
    fn a_picked_moltenvk_or_amdvlk_device_is_refused() {
        let rows = [
            device_row("MOLTENVK", "MoltenVK"),
            device_row("AMD_OPEN_SOURCE", "AMD open-source driver"),
            device_row("MESA_RADV", "radv"),
        ];
        let why = picked_refusal(&rows, &json!(0)).expect("MoltenVK is not the seat's driver");
        assert!(why.contains("MOLTENVK") && why.contains("not RADV"), "{why}");
        let why = picked_refusal(&rows, &json!(1)).expect("AMDVLK is not the seat's driver");
        assert!(why.contains("AMD_OPEN_SOURCE"), "{why}");
        assert_eq!(picked_refusal(&rows, &json!(2)), None);
        // No pick, or a pick off the list, is never the seat's.
        assert!(picked_refusal(&rows, &json!({"error": "no device"})).is_some());
        assert!(picked_refusal(&rows, &json!(9)).is_some());
        assert!(picked_refusal(&[], &json!(0)).is_some());
    }

    #[test]
    fn a_bad_margin_is_refused_before_any_read() {
        for m in [-1.0, f64::NAN] {
            let (ok, v) = probe_dry_run(m);
            assert!(!ok && v["error"].as_str().unwrap().contains("margin"), "{v}");
            let (ok, v) = probe(m, false);
            assert!(!ok && v.get("devices").is_none(), "{v}");
        }
    }

    #[test]
    #[ignore = "SKIPPED (not run): reads a Vulkan device; run with -- --include-ignored where one is present"]
    fn probe_reads_a_device() {
        let (ok, v) = probe(8.0, true);
        assert!(ok, "asked to run, but the probe read no device: {v}");
        assert!(v["devices"][0]["max_storage_buffer_range"].as_u64().unwrap() > 0);
    }
}
