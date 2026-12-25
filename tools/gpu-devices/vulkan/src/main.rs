//! A Pipefitter device node on Vulkan compute, through the `ash` bindings.
//!
//! ```bash
//! cargo run --release -- raw secs=5
//! cargo run --release -- pipe secs=5 wait=native
//! ```
//!
//! The job, the pipeline around the device node and the options are the
//! `gpu-harness` crate's. What is here is the `Device` implementation:
//!
//! - **Before the device threads** ([`Context::new`], in `main`): one
//!   instance, one logical device with one compute queue, and the compute
//!   pipeline, for the whole process. `main` destroys them after the device
//!   threads have been joined (see [`Context`] for why not sooner).
//! - **Factory** ([`Vulkan::open`], on the device thread): a command pool
//!   and a descriptor pool of the thread's own. The only thing two device
//!   threads share that needs a lock is the queue, around `vkQueueSubmit`.
//! - **Slot**: a command buffer, a fence, a descriptor set, a host-visible
//!   buffer each way that stays mapped, and on a discrete card a device-local
//!   buffer each way for the shader.
//! - **`submit`**: copy the units into the mapped upload buffer, record the
//!   command buffer, `vkResetFences`, `vkQueueSubmit` with the fence. Vulkan
//!   has no separate flush: `vkQueueSubmit` hands the work to the card.
//! - **`poll`**: `vkGetFenceStatus`.
//! - **`wait`**: `vkWaitForFences` with the timeout (with `wait=native`). It
//!   sleeps, and it is what to copy: the default wait, which polls every
//!   100 us, is as good only when a kernel lasts longer than that.
//! - **`collect`**: read the mapped download buffer.
//!
//! Two options of this crate's own, beside the harness's:
//!
//! - `card=<text>`: part of the name of the card to use. The default is the
//!   discrete card with the most memory, or any card that can compute.
//! - `buffers=`: `staged` (the shader uses device-local buffers, with a
//!   copy each way; the default on a discrete card) or `direct` (the shader
//!   uses the host-visible buffers; the default on an integrated one, where
//!   both are the same memory). Try both on a discrete card. This job reads
//!   each word once and writes each once, and for it `direct` was the faster
//!   on the card it was measured on; a kernel that reads its input many
//!   times pays for each read across the bus.

use ash::vk;
use gpu_harness::{Backend, Out, Spec, Unit, pack};
use pipefitter::device::{Device, Emit, Units};
use std::rc::Rc;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// `hash.comp` as SPIR-V. The command that makes it is in `hash.comp`.
const SHADER: &[u8] = include_bytes!("hash.spv");
/// `local_size_x` in `hash.comp`: words one workgroup does.
const LOCAL_SIZE: usize = 256;

/// An option of this crate's own from the command line (`name=value`). The
/// harness hands such options to a backend in `Spec::option`, but the card is
/// opened in `main`, before the harness reads the command line.
fn option(name: &str) -> Option<String> {
    std::env::args().filter_map(|arg| arg.strip_prefix(name)?.strip_prefix('=').map(str::to_string)).last()
}

/// Names the Vulkan call in the error a driver result becomes.
fn failed(call: &'static str) -> impl Fn(vk::Result) -> String {
    move |result| format!("{call}: {result:?}")
}

/// The logical device, for the whole process: every device thread uses this
/// one. `main` makes it before the device threads start and drops it after
/// they have been joined.
///
/// An instance and a logical device for each device thread, destroyed by
/// that thread, also work while they run, but hung on the way out on
/// NVIDIA's driver: `vkDestroyDevice` on one thread deadlocked inside the
/// driver with another device thread that was exiting at that moment.
/// Nothing in Pipefitter ends a device thread that is stuck in its `drop`.
/// Destroying the device when no thread that used it is still exiting
/// avoids that.
struct Context {
    instance: ash::Instance,
    device: ash::Device,
    /// `vkQueueSubmit` needs the queue to itself. The lock is held around
    /// that call and nothing else, so a device thread never waits long.
    queue: Mutex<vk::Queue>,
    /// The queue's family, for the device threads' command pools.
    family: u32,
    card: String,
    /// Whether slots get device-local buffers and copies (`buffers=`).
    staged: bool,
    limits: vk::PhysicalDeviceLimits,
    memory: vk::PhysicalDeviceMemoryProperties,
    // Null until `build` has made them; destroying a null handle does nothing.
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    /// The loaded Vulkan library: dropped after `drop` has destroyed the rest.
    _entry: ash::Entry,
}

/// What one device thread's slots share and no other thread may touch: a
/// `VkCommandPool` and a `VkDescriptorPool` must not be used by two threads at
/// once. Made, used and dropped on the device thread, behind an `Rc`.
struct Pools {
    context: Arc<Context>,
    commands: vk::CommandPool,
    descriptors: vk::DescriptorPool,
}

/// A card that can run the job.
struct Card {
    physical: vk::PhysicalDevice,
    name: String,
    discrete: bool,
    /// The index of a queue family that takes compute work.
    family: u32,
    limits: vk::PhysicalDeviceLimits,
    memory: vk::PhysicalDeviceMemoryProperties,
}

impl Card {
    /// The card named by `card=`, or else the discrete card with the most
    /// device-local memory, or else any card with a compute queue. A machine
    /// may list an integrated GPU and several cards, in any order.
    fn pick(instance: &ash::Instance) -> Result<Card, String> {
        let wanted = option("card");
        let mut best: Option<((bool, u64), Card)> = None;
        // SAFETY (this and the queries below): `instance` is live, and the
        // handles come from it.
        let all = unsafe { instance.enumerate_physical_devices() }.map_err(failed("vkEnumeratePhysicalDevices"))?;
        for physical in all {
            let properties = unsafe { instance.get_physical_device_properties(physical) };
            let name = properties.device_name_as_c_str().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
            if wanted.as_ref().is_some_and(|wanted| !name.contains(wanted.as_str())) {
                continue;
            }
            let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
            let Some(family) = families.iter().position(|family| family.queue_flags.contains(vk::QueueFlags::COMPUTE)) else {
                continue;
            };
            let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
            let local = memory.memory_heaps_as_slice().iter().filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
            let discrete = properties.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            let rank = (discrete, local.map(|heap| heap.size).sum::<u64>());
            if best.as_ref().is_none_or(|(most, _)| rank > *most) {
                let family = family as u32;
                best = Some((rank, Card { physical, name, discrete, family, limits: properties.limits, memory }));
            }
        }
        best.map(|(_, card)| card).ok_or_else(|| match wanted {
            Some(wanted) => format!("no Vulkan device with a compute queue has `{wanted}` in its name"),
            None => "no Vulkan device with a compute queue".to_string(),
        })
    }
}

impl Context {
    fn new() -> Result<Context, String> {
        // SAFETY: loads the system's Vulkan library, which stays loaded for as
        // long as `_entry` lives.
        let entry = unsafe { ash::Entry::load() }.map_err(|error| format!("cannot load the Vulkan library: {error}"))?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_0);
        let instance = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: the create-info and what it points to outlive the call.
        let instance = unsafe { entry.create_instance(&instance, None) }.map_err(failed("vkCreateInstance"))?;

        let opened = Card::pick(&instance).and_then(|card| {
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(card.family).queue_priorities(&priorities)];
            let device = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
            // SAFETY: `card.physical` came from this instance.
            let device = unsafe { instance.create_device(card.physical, &device, None) }.map_err(failed("vkCreateDevice"))?;
            Ok((card, device))
        });
        let (card, device) = match opened {
            Ok(opened) => opened,
            Err(error) => {
                // SAFETY: nothing was made from the instance.
                unsafe { instance.destroy_instance(None) };
                return Err(error);
            }
        };
        // SAFETY: the device was created with one queue of this family.
        let queue = unsafe { device.get_device_queue(card.family, 0) };
        // From here on a failure drops `context`, which destroys what was made.
        let mut context = Context {
            instance,
            device,
            queue: Mutex::new(queue),
            family: card.family,
            card: card.name,
            // An integrated GPU's memory is the host's: copies gain nothing.
            staged: card.discrete,
            limits: card.limits,
            memory: card.memory,
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            _entry: entry,
        };
        match option("buffers").as_deref() {
            Some("staged") => context.staged = true,
            Some("direct") => context.staged = false,
            Some(other) => return Err(format!("buffers=`{other}`: use staged or direct")),
            None => {}
        }
        context.build()?;
        Ok(context)
    }

    /// The compute pipeline and its layouts.
    fn build(&mut self) -> Result<(), String> {
        let d = &self.device;
        // SAFETY: `d` is live, every handle passed was made from it just
        // above, and the create-info structures outlive the calls.
        unsafe {
            // Binding 0 is the input and binding 1 the output, as in hash.comp.
            let bindings = [0, 1].map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            });
            let set_layout = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            self.set_layout = d.create_descriptor_set_layout(&set_layout, None).map_err(failed("vkCreateDescriptorSetLayout"))?;
            // The push constants are the word count and the rounds: 8 bytes.
            let constants = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(8)];
            let set_layouts = [self.set_layout];
            let layout = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&constants);
            self.layout = d.create_pipeline_layout(&layout, None).map_err(failed("vkCreatePipelineLayout"))?;

            // `read_spv` copies the bytes into words: an included file is not
            // aligned for them.
            let code = ash::util::read_spv(&mut std::io::Cursor::new(SHADER)).map_err(|error| format!("hash.spv: {error}"))?;
            let module = vk::ShaderModuleCreateInfo::default().code(&code);
            let module = d.create_shader_module(&module, None).map_err(failed("vkCreateShaderModule"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let pipeline = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)];
            let pipelines = d.create_compute_pipelines(vk::PipelineCache::null(), &pipeline, None);
            // The pipeline keeps the compiled code, not the module.
            d.destroy_shader_module(module, None);
            self.pipeline = pipelines.map_err(|(_, result)| failed("vkCreateComputePipelines")(result))?[0];
        }
        Ok(())
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        let d = &self.device;
        // SAFETY: every device thread's pools, slots and buffers hold an `Arc`
        // of this, so all of them have gone, and Pipefitter drops a slot only when
        // its work has finished (a slot that never finishes is leaked, and
        // this with it).
        unsafe {
            // Not on the main path: a last check that the card holds nothing.
            let _ = d.device_wait_idle();
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

impl Drop for Pools {
    fn drop(&mut self) {
        // SAFETY: every slot holds an `Rc` of this, so every slot has gone,
        // and with the pools go the command buffers and descriptor sets made
        // from them. Null handles are ignored.
        unsafe {
            self.context.device.destroy_descriptor_pool(self.descriptors, None);
            self.context.device.destroy_command_pool(self.commands, None);
        }
    }
}

/// A buffer with memory of its own.
struct Buffer {
    context: Arc<Context>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// The properties of the memory type it got.
    flags: vk::MemoryPropertyFlags,
    /// Where the host sees it: mapped once, for as long as the buffer lasts.
    /// Null for memory that was not asked to be host-visible.
    mapped: *mut u32,
}

impl Buffer {
    /// `wanted` lists memory properties in order of preference: the buffer
    /// gets the first memory type that has all the properties of one entry.
    fn new(context: &Arc<Context>, bytes: usize, usage: vk::BufferUsageFlags, wanted: &[vk::MemoryPropertyFlags]) -> Result<Buffer, String> {
        let d = &context.device;
        let (buffer, memory) = (vk::Buffer::null(), vk::DeviceMemory::null());
        // Made first, so that whatever a failure below leaves behind is freed.
        let mut made = Buffer { context: Arc::clone(context), buffer, memory, flags: Default::default(), mapped: std::ptr::null_mut() };
        // SAFETY: `d` is live; the buffer and memory are made here and used
        // for nothing else.
        unsafe {
            let info = vk::BufferCreateInfo::default().size(bytes as u64).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
            made.buffer = d.create_buffer(&info, None).map_err(failed("vkCreateBuffer"))?;
            let needs = d.get_buffer_memory_requirements(made.buffer);
            let types = context.memory.memory_types_as_slice();
            let with = |flags| (0..types.len()).find(|&i| needs.memory_type_bits & (1 << i) != 0 && types[i].property_flags.contains(flags));
            let Some((asked, index)) = wanted.iter().find_map(|&flags| Some((flags, with(flags)?))) else {
                return Err(format!("no memory type for a buffer with {wanted:?}"));
            };
            made.flags = types[index].property_flags;
            let memory = vk::MemoryAllocateInfo::default().allocation_size(needs.size).memory_type_index(index as u32);
            made.memory = d.allocate_memory(&memory, None).map_err(failed("vkAllocateMemory"))?;
            d.bind_buffer_memory(made.buffer, made.memory, 0).map_err(failed("vkBindBufferMemory"))?;
            if asked.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                let mapped = d.map_memory(made.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty());
                made.mapped = mapped.map_err(failed("vkMapMemory"))?.cast();
            }
        }
        Ok(made)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: the slot that owned this has finished its work (see
        // `Context`'s `drop`). Freeing the memory unmaps it. Null handles are
        // ignored.
        unsafe {
            self.context.device.destroy_buffer(self.buffer, None);
            self.context.device.free_memory(self.memory, None);
        }
    }
}

/// What one submission in flight needs and no other may touch.
struct Slot {
    pools: Rc<Pools>,
    commands: vk::CommandBuffer,
    /// Bound once to this slot's shader buffers.
    set: vk::DescriptorSet,
    fence: vk::Fence,
    /// Host-visible, mapped: `submit` writes it, `collect` reads the other.
    upload: Buffer,
    download: Buffer,
    /// The shader's input and output when they are device-local buffers that
    /// the command buffer copies into and out of. `None`: the shader uses
    /// `upload` and `download` themselves.
    local: Option<(Buffer, Buffer)>,
    /// Set only once `vkQueueSubmit` has taken the work. The fence alone
    /// cannot say "nothing in flight": it is reset before the submit, so
    /// after a submit that failed it would never signal.
    in_flight: bool,
}

impl Drop for Slot {
    fn drop(&mut self) {
        // SAFETY: the slot's work has finished, so the fence is not in use.
        unsafe { self.pools.context.device.destroy_fence(self.fence, None) };
    }
}

struct Vulkan {
    pools: Rc<Pools>,
    spec: Spec,
}

impl Vulkan {
    /// The factory: runs on the device thread, and makes what belongs to it.
    fn open(context: Arc<Context>, spec: &Spec) -> Result<Vulkan, String> {
        // One submission is one dispatch over one storage buffer.
        let groups = spec.slot_words().div_ceil(LOCAL_SIZE);
        if groups > context.limits.max_compute_work_group_count[0] as usize || spec.slot_bytes() > context.limits.max_storage_buffer_range as usize {
            return Err(format!("{}: {} words in a submission are more than one dispatch may cover", context.card, spec.slot_words()));
        }
        let (commands, descriptors) = (vk::CommandPool::null(), vk::DescriptorPool::null());
        // Made first, so that a failure below destroys the pool before it.
        let mut pools = Pools { context, commands, descriptors };
        let d = &pools.context.device;
        // SAFETY: the device is live, and the create-info structures outlive
        // the calls.
        unsafe {
            // RESET_COMMAND_BUFFER: each slot records its command buffer again
            // for every submission, and may then reset it alone.
            let commands = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                .queue_family_index(pools.context.family);
            pools.commands = d.create_command_pool(&commands, None).map_err(failed("vkCreateCommandPool"))?;
            let slots = spec.slots as u32;
            let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(2 * slots)];
            let descriptors = vk::DescriptorPoolCreateInfo::default().max_sets(slots).pool_sizes(&sizes);
            pools.descriptors = d.create_descriptor_pool(&descriptors, None).map_err(failed("vkCreateDescriptorPool"))?;
        }
        Ok(Vulkan { pools: Rc::new(pools), spec: spec.clone() })
    }

    fn slot(&self) -> Result<Slot, String> {
        use vk::BufferUsageFlags as Usage;
        use vk::MemoryPropertyFlags as Memory;
        let (pools, context, bytes) = (&self.pools, &self.pools.context, self.spec.slot_bytes());
        // Every implementation has a memory type that is HOST_VISIBLE and
        // HOST_COHERENT. Asking for it means no vkFlushMappedMemoryRanges
        // after writing and no vkInvalidateMappedMemoryRanges before reading.
        let visible = Memory::HOST_VISIBLE | Memory::HOST_COHERENT;
        // HOST_CACHED for the buffer the host reads, where the card has it.
        // Reading uncached (write-combined) memory is many times slower:
        // without this the download was the slowest step of every run.
        let read = [visible | Memory::HOST_CACHED, visible];
        let (upload, download, local);
        if context.staged {
            upload = Buffer::new(context, bytes, Usage::TRANSFER_SRC, &[visible])?;
            download = Buffer::new(context, bytes, Usage::TRANSFER_DST, &read)?;
            let input = Buffer::new(context, bytes, Usage::TRANSFER_DST | Usage::STORAGE_BUFFER, &[Memory::DEVICE_LOCAL])?;
            let output = Buffer::new(context, bytes, Usage::STORAGE_BUFFER | Usage::TRANSFER_SRC, &[Memory::DEVICE_LOCAL])?;
            local = Some((input, output));
        } else {
            upload = Buffer::new(context, bytes, Usage::STORAGE_BUFFER, &[visible])?;
            download = Buffer::new(context, bytes, Usage::STORAGE_BUFFER, &read)?;
            local = None;
        }
        let (input, output) = local.as_ref().map_or((&upload, &download), |(input, output)| (input, output));

        let d = &context.device;
        // SAFETY: `d` is live and the pools and layout are its own. The
        // command buffer and the set are freed with their pools, and the
        // buffers free themselves, so a failure here leaks nothing.
        unsafe {
            let commands = vk::CommandBufferAllocateInfo::default()
                .command_pool(pools.commands)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let commands = d.allocate_command_buffers(&commands).map_err(failed("vkAllocateCommandBuffers"))?[0];
            let set_layouts = [context.set_layout];
            let set = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pools.descriptors).set_layouts(&set_layouts);
            let set = d.allocate_descriptor_sets(&set).map_err(failed("vkAllocateDescriptorSets"))?[0];
            let ranges = [input, output].map(|buffer| [vk::DescriptorBufferInfo::default().buffer(buffer.buffer).range(vk::WHOLE_SIZE)]);
            let writes = [0, 1].map(|binding| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&ranges[binding])
            });
            d.update_descriptor_sets(&writes, &[]);
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(failed("vkCreateFence"))?;
            Ok(Slot { pools: Rc::clone(pools), commands, set, fence, upload, download, local, in_flight: false })
        }
    }
}

impl Device for Vulkan {
    type In = Vec<Unit>;
    type Unit = Unit;
    type Out = Out;
    type Slot = Slot;
    type Error = String;

    fn slots(&mut self) -> Result<Vec<Slot>, String> {
        let slots = (0..self.spec.slots).map(|_| self.slot()).collect::<Result<Vec<_>, _>>()?;
        if let Some(slot) = slots.first() {
            let shader = slot.local.as_ref().map_or("the same buffers".to_string(), |(input, _)| format!("{:?}", input.flags));
            println!(
                "vulkan device {}: {}; upload memory {:?}, download memory {:?}, shader memory {shader}",
                self.spec.index, self.pools.context.card, slot.upload.flags, slot.download.flags
            );
        }
        Ok(slots)
    }

    fn capacity(&self) -> usize {
        self.spec.capacity
    }

    fn unpack(item: Vec<Unit>, units: &mut Units<'_, Unit>) {
        units.extend(item);
    }

    fn submit(&mut self, slot: &mut Slot, units: &[Unit]) -> Result<(), String> {
        let (context, commands) = (&*self.pools.context, slot.commands);
        let d = &context.device;
        // The upload: into memory the slot owns, never a pointer into `units`.
        // SAFETY: the mapping is `slot_words` words long and lasts as long as
        // the slot, and nothing of this slot is in flight, so the card is not
        // reading it. `pack` only writes, which suits write-combined memory.
        let words = pack(units, unsafe { std::slice::from_raw_parts_mut(slot.upload.mapped, self.spec.slot_words()) });
        let bytes = [vk::BufferCopy::default().size(words as u64 * 4)];
        let mut job = [0u8; 8];
        job[..4].copy_from_slice(&(words as u32).to_ne_bytes());
        job[4..].copy_from_slice(&self.spec.rounds.to_ne_bytes());

        // A memory barrier between two steps makes what the first wrote
        // visible to the second: without one the steps may overlap.
        let barrier = |from, wrote, to, reads| {
            let barrier = [vk::MemoryBarrier::default().src_access_mask(wrote).dst_access_mask(reads)];
            // SAFETY: `commands` is being recorded (see below).
            unsafe { d.cmd_pipeline_barrier(commands, from, to, vk::DependencyFlags::empty(), &barrier, &[], &[]) };
        };
        use vk::{AccessFlags as Access, PipelineStageFlags as Stage};
        // SAFETY: the pool and the command buffer are used by this thread
        // only, and the queue under its lock; the command buffer is not
        // pending (the slot is free); every handle recorded belongs to this
        // slot or to the context and outlives the submission.
        unsafe {
            // Beginning resets the last recording. It is recorded again each
            // time because the count differs: a batch is often not full.
            let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            d.begin_command_buffer(commands, &begin).map_err(failed("vkBeginCommandBuffer"))?;
            // Host writes made before vkQueueSubmit are visible to the
            // submission, so nothing is needed before the first step.
            if let Some((input, _)) = &slot.local {
                d.cmd_copy_buffer(commands, slot.upload.buffer, input.buffer, &bytes);
                barrier(Stage::TRANSFER, Access::TRANSFER_WRITE, Stage::COMPUTE_SHADER, Access::SHADER_READ);
            }
            d.cmd_bind_pipeline(commands, vk::PipelineBindPoint::COMPUTE, context.pipeline);
            d.cmd_bind_descriptor_sets(commands, vk::PipelineBindPoint::COMPUTE, context.layout, 0, &[slot.set], &[]);
            d.cmd_push_constants(commands, context.layout, vk::ShaderStageFlags::COMPUTE, 0, &job);
            d.cmd_dispatch(commands, words.div_ceil(LOCAL_SIZE) as u32, 1, 1);
            // The last barrier is to the host: a signalled fence says the
            // work has finished, not that the host may read what it wrote.
            if let Some((_, output)) = &slot.local {
                barrier(Stage::COMPUTE_SHADER, Access::SHADER_WRITE, Stage::TRANSFER, Access::TRANSFER_READ);
                d.cmd_copy_buffer(commands, output.buffer, slot.download.buffer, &bytes);
                barrier(Stage::TRANSFER, Access::TRANSFER_WRITE, Stage::HOST, Access::HOST_READ);
            } else {
                barrier(Stage::COMPUTE_SHADER, Access::SHADER_WRITE, Stage::HOST, Access::HOST_READ);
            }
            d.end_command_buffer(commands).map_err(failed("vkEndCommandBuffer"))?;

            // vkQueueSubmit returns once the driver has the work: it does not
            // wait for it, and no flush is needed after it. Nothing has been
            // queued before it, so an error here leaves nothing to wait for.
            d.reset_fences(&[slot.fence]).map_err(failed("vkResetFences"))?;
            let commands = [commands];
            let work = [vk::SubmitInfo::default().command_buffers(&commands)];
            // The lock guards a handle, which a panic elsewhere cannot spoil.
            let queue = context.queue.lock().unwrap_or_else(PoisonError::into_inner);
            d.queue_submit(*queue, &work, slot.fence).map_err(failed("vkQueueSubmit"))?;
        }
        slot.in_flight = true;
        Ok(())
    }

    fn poll(&mut self, slot: &mut Slot) -> Result<bool, String> {
        if !slot.in_flight {
            return Ok(true);
        }
        // vkGetFenceStatus never blocks. A lost device is its error.
        // SAFETY: the fence is this slot's, on a live device.
        unsafe { self.pools.context.device.get_fence_status(slot.fence) }.map_err(failed("vkGetFenceStatus"))
    }

    fn wait(&mut self, slot: &mut Slot, timeout: Duration) -> Result<bool, String> {
        if self.spec.native_wait && slot.in_flight {
            // vkWaitForFences sleeps in the driver until the fence signals or
            // the timeout, which it takes in nanoseconds, has passed.
            let nanos = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
            // SAFETY: the fence is this slot's, on a live device.
            return match unsafe { self.pools.context.device.wait_for_fences(&[slot.fence], true, nanos) } {
                Ok(()) => Ok(true),
                Err(vk::Result::TIMEOUT) => Ok(false),
                Err(result) => Err(failed("vkWaitForFences")(result)),
            };
        }
        // `wait=default`: what `Device::wait` does when it is not overridden.
        let deadline = Instant::now() + timeout;
        loop {
            if self.poll(slot)? {
                return Ok(true);
            }
            if Instant::now() >= deadline {
                return Ok(false);
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    fn collect(&mut self, slot: &mut Slot, units: &[Unit], out: &mut Emit<'_, Out>) -> Result<(), String> {
        // One output a submission, read straight into a buffer the pipeline
        // hands back for reuse (`acquire`): the device thread allocates
        // nothing and copies the results once.
        let mut done = out.acquire();
        self.read(slot, units.len() * self.spec.words, &mut done.data)?;
        done.ids.extend(units.iter().map(|unit| unit.id));
        out.push(done);
        Ok(())
    }
}

impl Backend for Vulkan {
    fn read(&mut self, slot: &mut Slot, words: usize, into: &mut Vec<u32>) -> Result<(), String> {
        into.clear();
        // The download: one copy out of the mapped buffer.
        // SAFETY: the mapping is at least `words` long, and the slot's fence
        // has signalled, so the card has finished writing it.
        into.extend_from_slice(unsafe { std::slice::from_raw_parts(slot.download.mapped, words) });
        slot.in_flight = false;
        Ok(())
    }
}

fn main() -> std::process::ExitCode {
    // One logical device for the process, made before any device thread.
    let context = Context::new().map(Arc::new);
    let shared = context.clone();
    let code = gpu_harness::main("vulkan", move |spec: &Spec| Vulkan::open(shared.clone()?, spec));
    // The harness has joined the device threads, so none of them is still
    // exiting: now the device can be destroyed (see `Context`).
    drop(context);
    code
}
