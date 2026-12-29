// SPDX-License-Identifier: Apache-2.0

//! Compute pipelines from SPIR-V: one shader module, storage buffers at set 0 bindings 0..n, one push-constant range,
//! the op's specialization constants, and the subgroup the op requires. The SPIR-V is the crate's own, compiled
//! by build.rs from src/vk/shaders; this module builds whatever `KernelSpec` it is handed, so the op table,
//! not this code, says what runs.

use super::arena::DeviceBuffer;
use super::device::{vkerr, Gpu, VkRes};
use super::timestamp::GpuTimer;
use super::util::SPIRV_MAGIC;
use ash::vk;

/// A specialization constant's value, as the shader declares its type (a bool is a 32-bit VkBool32).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpecValue {
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
}

impl SpecValue {
    fn word(self) -> u32 {
        match self {
            SpecValue::U32(v) => v,
            SpecValue::I32(v) => v as u32,
            SpecValue::F32(v) => v.to_bits(),
            SpecValue::Bool(v) => v as u32,
        }
    }
}

/// Everything a pipeline is built from.
#[derive(Debug, Clone)]
pub struct KernelSpec {
    pub name: String,
    pub spirv: Vec<u32>,
    pub entry: String,
    /// Storage buffers at set 0, bindings 0..bindings.
    pub bindings: u32,
    /// The push block's size in bytes (a multiple of 4).
    pub push_size: u32,
    /// (constant_id, value)
    pub spec: Vec<(u32, SpecValue)>,
    /// kernel's required_subgroup_size (0: none). Refused when the device cannot honour it and it is not the default.
    pub required_subgroup: u32,
    /// kernel's require_full_subgroups.
    pub full_subgroups: bool,
}

/// The specialization map and its data, one 4-byte word per constant.
pub fn spec_data(spec: &[(u32, SpecValue)]) -> (Vec<vk::SpecializationMapEntry>, Vec<u8>) {
    let entries = spec
        .iter()
        .enumerate()
        .map(|(i, (id, _))| vk::SpecializationMapEntry { constant_id: *id, offset: (i * 4) as u32, size: 4 })
        .collect();
    let data = spec.iter().flat_map(|(_, v)| v.word().to_le_bytes()).collect();
    (entries, data)
}

pub struct Kernel<'g> {
    gpu: &'g Gpu,
    pub name: String,
    pub bindings: u32,
    pub push_size: u32,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
}

impl<'g> Kernel<'g> {
    pub fn new(gpu: &'g Gpu, spec: &KernelSpec) -> VkRes<Self> {
        if !spec.push_size.is_multiple_of(4) || spec.push_size > gpu.limits().max_push_constants_size {
            return Err(format!(
                "{}: push block {} bytes (multiple of 4, at most the device's {})",
                spec.name,
                spec.push_size,
                gpu.limits().max_push_constants_size
            ));
        }
        if spec.spirv.first() != Some(&SPIRV_MAGIC) {
            return Err(format!("{}: not SPIR-V", spec.name));
        }
        // The subgroup the op is written for: required where the device can pin it, else it must be the default.
        let pin_size = match (spec.required_subgroup, gpu.subgroup_range) {
            (0, _) => None,
            (n, Some((lo, hi))) if (lo..=hi).contains(&n) => Some(n),
            (n, _) if n == gpu.subgroup_size => None,
            (n, r) => {
                return Err(format!(
                    "{}: needs subgroup {n}; the device runs {} and can pin {r:?}",
                    spec.name, gpu.subgroup_size
                ))
            }
        };
        let d = &gpu.device;
        let mut k = Kernel {
            gpu,
            name: spec.name.clone(),
            bindings: spec.bindings,
            push_size: spec.push_size,
            module: vk::ShaderModule::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
        };
        // Each handle is set on `k` as it is made, so a fall part way is cleaned by Drop.
        k.module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spec.spirv), None) }
            .map_err(vkerr("shader module"))?;
        let binds: Vec<_> = (0..spec.bindings)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        k.set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None) }
            .map_err(vkerr("set layout"))?;
        let sets = [k.set_layout];
        let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: spec.push_size }];
        let mut lci = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
        if spec.push_size > 0 {
            lci = lci.push_constant_ranges(&ranges);
        }
        k.layout = unsafe { d.create_pipeline_layout(&lci, None) }.map_err(vkerr("pipeline layout"))?;
        let (entries, data) = spec_data(&spec.spec);
        let si = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let entry = std::ffi::CString::new(spec.entry.clone()).map_err(|_| "entry name has a NUL")?;
        let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(pin_size.unwrap_or(0));
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(k.module)
            .name(&entry)
            .specialization_info(&si);
        if spec.full_subgroups && gpu.full_subgroups {
            stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }
        if pin_size.is_some() {
            stage = stage.push_next(&mut req);
        }
        let cci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(k.layout)];
        k.pipeline = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &cci, None) }
            .map_err(|(_, e)| format!("{}: compute pipeline: {e:?}", spec.name))?[0];
        let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: spec.bindings.max(1) * 8 }];
        let pci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(8)
            .pool_sizes(&sizes)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);
        k.pool = unsafe { d.create_descriptor_pool(&pci, None) }.map_err(vkerr("descriptor pool"))?;
        Ok(k)
    }

    /// Bind `bufs` at bindings 0..n, push `push`, dispatch `groups`, and wait for it. The results are host-visible after.
    pub fn dispatch(&self, bufs: &[&DeviceBuffer], push: &[u8], groups: [u32; 3]) -> VkRes<()> {
        self.dispatch_with(bufs, push, groups, None)
    }

    /// `dispatch`, with a GPU timestamp written before and after it in the same command buffer: the milliseconds the
    /// device's clock read across the dispatch (the microbenchmark number), never the host's submit and fence wait.
    pub fn dispatch_timed(&self, bufs: &[&DeviceBuffer], push: &[u8], groups: [u32; 3], timer: &GpuTimer) -> VkRes<f64> {
        self.dispatch_with(bufs, push, groups, Some(timer))?;
        timer.read_ms()
    }

    fn dispatch_with(&self, bufs: &[&DeviceBuffer], push: &[u8], groups: [u32; 3], timer: Option<&GpuTimer>) -> VkRes<()> {
        if bufs.len() as u32 != self.bindings {
            return Err(format!("{}: {} buffers for {} bindings", self.name, bufs.len(), self.bindings));
        }
        if push.len() as u32 != self.push_size {
            return Err(format!("{}: push of {} bytes, the block is {}", self.name, push.len(), self.push_size));
        }
        let max = self.gpu.limits().max_compute_work_group_count;
        if groups.iter().zip(max.iter()).any(|(g, m)| *g == 0 || g > m) {
            return Err(format!("{}: groups {groups:?} outside 1..={max:?}", self.name));
        }
        let d = &self.gpu.device;
        let layouts = [self.set_layout];
        let set = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&layouts)) }
            .map_err(vkerr("descriptor set"))?[0];
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
            bufs.iter().map(|b| [vk::DescriptorBufferInfo { buffer: b.buffer, offset: 0, range: vk::WHOLE_SIZE }]).collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        unsafe { d.update_descriptor_sets(&writes, &[]) };
        let out = self.gpu.submit_once(|cb| unsafe {
            if let Some(t) = timer {
                t.record_start(cb);
            }
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[set], &[]);
            if !push.is_empty() {
                d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
            if let Some(t) = timer {
                t.record_end(cb);
            }
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &barrier, &[], &[]);
        });
        unsafe {
            let _ = d.free_descriptor_sets(self.pool, &[set]);
        }
        out
    }
}

impl Kernel<'_> {
    /// The set layout a recorder allocates this kernel's descriptor set from (`Vk::run`: many dispatches, one submit).
    pub(crate) fn set_layout(&self) -> vk::DescriptorSetLayout {
        self.set_layout
    }

    /// The pipeline and its layout, for a recorder that binds this kernel inside its own command buffer.
    pub(crate) fn bind_handles(&self) -> (vk::Pipeline, vk::PipelineLayout) {
        (self.pipeline, self.layout)
    }
}

impl Drop for Kernel<'_> {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        unsafe {
            if self.pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.pool, None);
            }
            if self.pipeline != vk::Pipeline::null() {
                d.destroy_pipeline(self.pipeline, None);
            }
            if self.layout != vk::PipelineLayout::null() {
                d.destroy_pipeline_layout(self.layout, None);
            }
            if self.set_layout != vk::DescriptorSetLayout::null() {
                d.destroy_descriptor_set_layout(self.set_layout, None);
            }
            if self.module != vk::ShaderModule::null() {
                d.destroy_shader_module(self.module, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_data_is_one_word_per_constant() {
        let (e, d) = spec_data(&[(0, SpecValue::Bool(true)), (1, SpecValue::Bool(false)), (7, SpecValue::F32(0.5)), (3, SpecValue::I32(-2))]);
        assert_eq!(e.len(), 4);
        assert_eq!((e[2].constant_id, e[2].offset, e[2].size), (7, 8, 4));
        assert_eq!(d.len(), 16);
        assert_eq!(&d[0..4], &1u32.to_le_bytes());
        assert_eq!(&d[4..8], &0u32.to_le_bytes());
        assert_eq!(&d[8..12], &0.5f32.to_bits().to_le_bytes());
        assert_eq!(&d[12..16], &(-2i32 as u32).to_le_bytes());
    }
}
