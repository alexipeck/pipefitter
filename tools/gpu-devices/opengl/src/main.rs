//! A Pipefitter device node on OpenGL compute shaders, in an EGL context with no
//! window, through the `glow` and `khronos-egl` bindings.
//!
//! ```bash
//! cargo run --release -- raw secs=5
//! cargo run --release -- pipe secs=5 wait=native
//! ```
//!
//! The job, the pipeline around the device node and the options are the
//! `gpu-harness` crate's. What is here is the `Device` implementation:
//!
//! - **Before the device threads** ([`Egl::open`], in `main`): the card is
//!   chosen and its EGL display initialised, once for the process. `main`
//!   terminates the display after the device threads have been joined (see
//!   [`Egl`] for why not sooner).
//! - **Factory** ([`OpenGl::open`], on the device thread): an OpenGL context
//!   of the thread's own, made current there with no surface, and the compute
//!   program. A context is current on one thread at a time, so two device
//!   threads are two contexts.
//! - **Slot**: an input and an output buffer object, and the sync object of
//!   the submission in flight.
//! - **`submit`**: copy the units into the input buffer, bind the slot's
//!   buffers, `glDispatchCompute`, `glMemoryBarrier`, `glFenceSync`, then
//!   `glFlush`: OpenGL may hold queued commands back until a flush.
//! - **`poll`**: `glClientWaitSync` with a timeout of zero.
//! - **`wait`**: `glClientWaitSync` with the timeout (with `wait=native`).
//!   Whether that sleeps is the driver's choice: Mesa's slept, and NVIDIA's
//!   spun a whole core for the same rate, so measure it against the default
//!   wait (poll every 100 us) before using it.
//! - **`collect`**: read the output buffer, then `glDeleteSync`.
//!
//! Options of this crate's own, beside the harness's:
//!
//! - `card=<text>`: part of the name of the card to use (EGL's vendor and
//!   renderer names and its DRM device file, as the first line of a run
//!   prints them). The default is the first EGL device that is not a software
//!   renderer and can be initialised.
//! - `buffers=`: how the words get to the card and back. `direct` (the
//!   default): the shader uses buffers that stay mapped into the host
//!   (`glBufferStorage` with `GL_MAP_PERSISTENT_BIT`). `staged`: the shader
//!   uses buffers on the card, and `glCopyBufferSubData` copies from and to
//!   mapped transfer buffers. `subdata`: `glBufferSubData` up and
//!   `glGetBufferSubData` down, the only form OpenGL 4.3 has without
//!   ARB_buffer_storage. Try all three: the order differs from driver to
//!   driver. On NVIDIA's, `direct` and `staged` were within the noise of
//!   each other, `subdata` moved about half as much in a bare loop, and its
//!   `glGetBufferSubData` took as long as the kernels queued behind it. On
//!   Mesa's for an AMD card `subdata` was the fastest in a bare loop and
//!   `staged` the slowest.
//! - `flush=`: `submit` (the default: `glFlush` after `glFenceSync`), `wait`
//!   (no `glFlush`; every `glClientWaitSync` asks for the flush with
//!   `GL_SYNC_FLUSH_COMMANDS_BIT`) or `none` (neither). The last two are
//!   here so that what the flush is worth can be measured on a driver, not
//!   for use: on NVIDIA's the rate was the same without it, and on Mesa's a
//!   bare loop ran 40 % slower with either.

use glow::HasContext;
use gpu_harness::{Backend, Out, Spec, Unit, pack};
use khronos_egl as egl;
use pipefitter::device::{Device, Emit, Units};
use std::ffi::{CStr, c_char, c_void};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The compute shader, compiled by the driver when a device opens.
const SHADER: &str = include_str!("hash.comp");
/// `local_size_x` in `hash.comp`: words one workgroup does.
const LOCAL_SIZE: usize = 256;

// Values of EGL extensions that `khronos-egl` has no names for.
/// EGL_EXT_platform_device: a display that is a device, not a window system.
const PLATFORM_DEVICE_EXT: egl::Enum = 0x313F;
/// EGL_EXT_device_query_name: the device's name.
const RENDERER_EXT: egl::Int = 0x335F;
/// EGL_EXT_device_drm: the device's file, such as `/dev/dri/card1`.
const DRM_DEVICE_FILE_EXT: egl::Int = 0x3233;

/// `eglQueryDevicesEXT` (EGL_EXT_device_enumeration).
type QueryDevices = unsafe extern "system" fn(egl::Int, *mut *mut c_void, *mut egl::Int) -> egl::Boolean;
/// `eglQueryDeviceStringEXT` (EGL_EXT_device_query).
type QueryDeviceString = unsafe extern "system" fn(*mut c_void, egl::Int) -> *const c_char;

/// An option of this crate's own from the command line (`name=value`). The
/// harness hands such options to a backend in `Spec::option`, but the card is
/// chosen in `main`, before the harness reads the command line.
fn option(name: &str) -> Option<String> {
    std::env::args().filter_map(|arg| arg.strip_prefix(name)?.strip_prefix('=').map(str::to_string)).next_back()
}

/// Names the EGL call in the error a failed call becomes.
fn failed(call: &'static str) -> impl Fn(egl::Error) -> String {
    move |error| format!("{call}: {error}")
}

/// Whether a space-separated extension list has `name`.
fn has(extensions: &str, name: &str) -> bool {
    extensions.split_ascii_whitespace().any(|extension| extension == name)
}

/// The EGL display of the card, for the whole process: every device thread
/// makes its context on this one. `main` makes it before the device threads
/// start and drops it after they have been joined.
///
/// `eglGetPlatformDisplay` gives every caller the same display for a device,
/// and `eglTerminate` ends it for all of them, so a device thread must never
/// terminate it: another thread's context lives on it.
struct Egl {
    api: egl::DynamicInstance<egl::EGL1_5>,
    display: egl::Display,
    config: egl::Config,
    /// What EGL calls the card.
    card: String,
}

// SAFETY: EGL may be called from any thread, and a display and a config are
// handles of the process, not of a thread. What EGL keeps per thread (the
// bound API and the current context) each device thread sets for itself.
unsafe impl Send for Egl {}
unsafe impl Sync for Egl {}

impl Egl {
    /// Chooses the card and initialises its display. No window system is
    /// involved: the display is the device itself (EGL_EXT_platform_device),
    /// which is also the only EGL platform where the program, and not the
    /// order the drivers are installed in, says which card it gets.
    fn open() -> Result<Egl, String> {
        // SAFETY: loads the system's libEGL, which stays loaded for as long
        // as `api` lives.
        let api = unsafe { egl::DynamicInstance::<egl::EGL1_5>::load_required() }.map_err(|error| format!("cannot load libEGL: {error}"))?;
        let none = "this EGL cannot list devices (EGL_EXT_device_enumeration, EGL_EXT_device_query, EGL_EXT_platform_device)";
        let client = api.query_string(None, egl::EXTENSIONS).map_err(failed("eglQueryString"))?.to_string_lossy();
        let (Some(devices), Some(string), true) =
            (api.get_proc_address("eglQueryDevicesEXT"), api.get_proc_address("eglQueryDeviceStringEXT"), has(&client, "EGL_EXT_platform_device"))
        else {
            return Err(none.to_string());
        };
        // SAFETY: these are the signatures the two extensions give.
        let query_devices = unsafe { std::mem::transmute::<extern "system" fn(), QueryDevices>(devices) };
        let query_string = unsafe { std::mem::transmute::<extern "system" fn(), QueryDeviceString>(string) };

        let mut devices = [std::ptr::null_mut(); 32];
        let mut count = 0;
        // SAFETY: the array has room for the 32 devices asked for.
        if unsafe { query_devices(devices.len() as egl::Int, devices.as_mut_ptr(), &mut count) } != egl::TRUE {
            return Err(format!("eglQueryDevicesEXT: {:?}", api.get_error()));
        }
        // A machine lists every GPU of every driver, sometimes one card twice
        // (once by a driver that cannot open it), and a software renderer.
        let wanted = option("card");
        let mut listed = Vec::new();
        for &device in &devices[..count as usize] {
            let text = |name| {
                // SAFETY: `device` came from eglQueryDevicesEXT; the result
                // is null or a static string.
                let text = unsafe { query_string(device, name) };
                if text.is_null() { String::new() } else { unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned() }
            };
            let extensions = text(egl::EXTENSIONS);
            let mut name = String::new();
            if has(&extensions, "EGL_EXT_device_query_name") {
                name = format!("{} {}", text(egl::VENDOR), text(RENDERER_EXT));
            }
            if has(&extensions, "EGL_EXT_device_drm") {
                name = format!("{name} {}", text(DRM_DEVICE_FILE_EXT));
            }
            let software = has(&extensions, "EGL_MESA_device_software");
            if software {
                name += " software";
            }
            let name = name.trim().to_string();
            let skip = match &wanted {
                Some(wanted) => !name.contains(wanted.as_str()),
                None => software,
            };
            if skip {
                listed.push(format!("`{name}` (not tried)"));
                continue;
            }
            match Self::display(&api, device) {
                Ok((display, config)) => return Ok(Egl { api, display, config, card: name }),
                Err(error) => listed.push(format!("`{name}` ({error})")),
            }
        }
        Err(match wanted {
            Some(wanted) => format!("no usable EGL device has `{wanted}` in its name: {}", listed.join(", ")),
            None => format!("no usable EGL device: {}", listed.join(", ")),
        })
    }

    /// The display of one device, initialised, and a config for a context
    /// that will never draw to a surface.
    fn display(api: &egl::DynamicInstance<egl::EGL1_5>, device: *mut c_void) -> Result<(egl::Display, egl::Config), String> {
        // SAFETY: `device` came from eglQueryDevicesEXT, and the attribute
        // list is terminated.
        let display = unsafe { api.get_platform_display(PLATFORM_DEVICE_EXT, device, &[egl::ATTRIB_NONE]) }.map_err(failed("eglGetPlatformDisplay"))?;
        api.initialize(display).map_err(failed("eglInitialize"))?;
        let config = (|| {
            let extensions = api.query_string(Some(display), egl::EXTENSIONS).map_err(failed("eglQueryString"))?.to_string_lossy();
            // The device threads make their contexts current with no surface.
            if !has(&extensions, "EGL_KHR_surfaceless_context") {
                return Err("no EGL_KHR_surfaceless_context".to_string());
            }
            // Both attributes must be given: eglChooseConfig's defaults are a
            // window surface, which a device display has none of, and
            // OpenGL ES.
            let attributes = [egl::SURFACE_TYPE, egl::PBUFFER_BIT, egl::RENDERABLE_TYPE, egl::OPENGL_BIT, egl::NONE];
            let config = api.choose_first_config(display, &attributes).map_err(failed("eglChooseConfig"))?;
            config.ok_or_else(|| "no EGL config for OpenGL without a window".to_string())
        })();
        if config.is_err() {
            // Nothing else uses the display yet: this is still `main`.
            let _ = api.terminate(display);
        }
        Ok((display, config?))
    }
}

impl Drop for Egl {
    fn drop(&mut self) {
        // Every device holds an `Arc` of this, so every device thread has
        // released and destroyed its context (a device that Pipefitter leaked
        // because its work never finished keeps its `Arc`, and this never
        // runs).
        let _ = self.api.terminate(self.display);
    }
}

/// OpenGL 4.3 is the first with compute shaders; the core profile, because
/// some drivers give the compatibility profile an older version.
const CONTEXT: [egl::Int; 7] = [
    egl::CONTEXT_MAJOR_VERSION,
    4,
    egl::CONTEXT_MINOR_VERSION,
    3,
    egl::CONTEXT_OPENGL_PROFILE_MASK,
    egl::CONTEXT_OPENGL_CORE_PROFILE_BIT,
    egl::NONE,
];

/// One device thread's context, current on that thread from the factory
/// until this is dropped there.
struct Current {
    egl: Arc<Egl>,
    context: egl::Context,
}

impl Drop for Current {
    fn drop(&mut self) {
        let (api, display) = (&self.egl.api, self.egl.display);
        // Released first: a context that is destroyed while current stays
        // alive, and stays current on a thread that is about to end. Then
        // eglReleaseThread drops what EGL keeps for this thread. (This is
        // EGL's rule. On the two drivers this ran on, runs also ended
        // cleanly when device threads ended with their contexts still
        // current.) Failures here have nowhere to go.
        let _ = api.make_current(display, None, None, None);
        let _ = api.destroy_context(display, self.context);
        let _ = api.release_thread();
    }
}

/// How a slot's words get to the card and back (`buffers=`).
#[derive(Clone, Copy, PartialEq)]
enum Buffers {
    /// The shader reads and writes buffers that stay mapped into the host.
    Direct,
    /// The shader's buffers are on the card; copies go through mapped
    /// transfer buffers.
    Staged,
    /// `glBufferSubData` and `glGetBufferSubData`.
    SubData,
}

/// Who flushes (`flush=`).
#[derive(Clone, Copy, PartialEq)]
enum Flush {
    Submit,
    Wait,
    None,
}

/// A buffer object.
struct Buffer {
    gl: Rc<glow::Context>,
    id: glow::Buffer,
    /// Where the host sees it, if it is persistently mapped; else null.
    mapped: *mut u32,
}

impl Buffer {
    /// A buffer the host reaches only through OpenGL calls. `usage` is a
    /// hint: `GL_STREAM_DRAW` for one the host fills, `GL_STREAM_READ` for
    /// one it reads back, `GL_STREAM_COPY` for one only the card touches.
    fn plain(gl: &Rc<glow::Context>, bytes: i32, usage: u32) -> Result<Buffer, String> {
        // SAFETY (here and in `mapped`): the context is current on this
        // thread, and the buffer is made here and bound to a target nothing
        // else relies on.
        unsafe {
            let made = Buffer { gl: Rc::clone(gl), id: gl.create_buffer()?, mapped: std::ptr::null_mut() };
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(made.id));
            gl.buffer_data_size(glow::COPY_WRITE_BUFFER, bytes, usage);
            check(gl, "glBufferData")?;
            Ok(made)
        }
    }

    /// A buffer that stays mapped into the host for as long as it lasts, for
    /// writing (`GL_MAP_WRITE_BIT`) or reading (`GL_MAP_READ_BIT`), while the
    /// card uses it (`GL_MAP_PERSISTENT_BIT`). Needs OpenGL 4.4 or
    /// ARB_buffer_storage.
    ///
    /// `GL_MAP_COHERENT_BIT`: what the host writes is seen by every later
    /// command with no `glFlushMappedBufferRange`, and what the card writes
    /// is seen by the host once a fence made after the write has signalled.
    ///
    /// Where the driver puts such a buffer is its own choice. The hint
    /// `GL_CLIENT_STORAGE_BIT` changed where NVIDIA's said it put it, and
    /// the rate by no more than runs differ anyway, so it is not given.
    fn mapped(gl: &Rc<glow::Context>, bytes: i32, access: u32) -> Result<Buffer, String> {
        let flags = access | glow::MAP_PERSISTENT_BIT | glow::MAP_COHERENT_BIT;
        unsafe {
            let mut made = Buffer { gl: Rc::clone(gl), id: gl.create_buffer()?, mapped: std::ptr::null_mut() };
            gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(made.id));
            gl.buffer_storage(glow::COPY_WRITE_BUFFER, bytes, None, flags);
            made.mapped = gl.map_buffer_range(glow::COPY_WRITE_BUFFER, 0, bytes, flags).cast();
            check(gl, "glBufferStorage, glMapBufferRange")?;
            if made.mapped.is_null() {
                return Err("glMapBufferRange gave no mapping".to_string());
            }
            Ok(made)
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: slots are dropped on the device thread, before the device
        // and so with its context still current, and only when their work
        // has finished. Deleting a mapped buffer unmaps it.
        unsafe { self.gl.delete_buffer(self.id) };
    }
}

/// The text of `glGetError`, if an error is waiting. OpenGL calls return
/// nothing: an error is a flag on the context, read here.
fn check(gl: &glow::Context, call: &str) -> Result<(), String> {
    // SAFETY: the context is current on this thread.
    let name = match unsafe { gl.get_error() } {
        glow::NO_ERROR => return Ok(()),
        glow::INVALID_ENUM => "GL_INVALID_ENUM",
        glow::INVALID_VALUE => "GL_INVALID_VALUE",
        glow::INVALID_OPERATION => "GL_INVALID_OPERATION",
        glow::OUT_OF_MEMORY => "GL_OUT_OF_MEMORY",
        glow::CONTEXT_LOST => "GL_CONTEXT_LOST",
        _ => "an OpenGL error",
    };
    Err(format!("{call}: {name}"))
}

/// What one submission in flight needs and no other may touch.
struct Slot {
    gl: Rc<glow::Context>,
    /// What the shader reads and what it writes.
    input: Buffer,
    output: Buffer,
    /// With `buffers=staged`: the mapped buffers the host writes and reads,
    /// which the submission copies from and to.
    transfer: Option<(Buffer, Buffer)>,
    /// The sync object of the submission in flight. `None`: nothing is in
    /// flight, which a sync object cannot say.
    fence: Option<glow::Fence>,
}

impl Slot {
    /// Where the host writes a submission's words, or null (`glBufferSubData`).
    fn upload(&self) -> *mut u32 {
        self.transfer.as_ref().map_or(self.input.mapped, |(upload, _)| upload.mapped)
    }

    /// Where the host reads the results, or null (`glGetBufferSubData`).
    fn download(&self) -> *mut u32 {
        self.transfer.as_ref().map_or(self.output.mapped, |(_, download)| download.mapped)
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        if let Some(fence) = self.fence.take() {
            // SAFETY: as for `Buffer`.
            unsafe { self.gl.delete_sync(fence) };
        }
    }
}

struct OpenGl {
    gl: Rc<glow::Context>,
    program: glow::Program,
    /// The shader's `count` uniform: the words in a submission.
    count: glow::UniformLocation,
    buffers: Buffers,
    flush: Flush,
    /// With `buffers=subdata`: where a submission's words are gathered for
    /// `glBufferSubData`, which copies them before it returns.
    gathered: Vec<u32>,
    spec: Spec,
    /// `GL_RENDERER` and `GL_VERSION`, for the first line of the report.
    renderer: String,
    /// The context. Last, so that it is released after everything above.
    _current: Current,
}

impl OpenGl {
    /// The factory: runs on the device thread, and makes its context there.
    fn open(egl: Arc<Egl>, spec: &Spec) -> Result<OpenGl, String> {
        let buffers = match spec.option("buffers") {
            None | Some("direct") => Buffers::Direct,
            Some("staged") => Buffers::Staged,
            Some("subdata") => Buffers::SubData,
            Some(other) => return Err(format!("buffers=`{other}`: use direct, staged or subdata")),
        };
        let flush = match spec.option("flush") {
            None | Some("submit") => Flush::Submit,
            Some("wait") => Flush::Wait,
            Some("none") => Flush::None,
            Some(other) => return Err(format!("flush=`{other}`: use submit, wait or none")),
        };
        // glow takes buffer sizes as `i32`.
        if i32::try_from(spec.slot_bytes()).is_err() {
            return Err(format!("{} bytes in a submission are more than one buffer may hold here", spec.slot_bytes()));
        }

        let (api, display) = (&egl.api, egl.display);
        // Which API eglCreateContext makes a context for is per-thread
        // state, and it starts as OpenGL ES: so here, not in `main`.
        api.bind_api(egl::OPENGL_API).map_err(failed("eglBindAPI"))?;
        // No share context: the device threads share no OpenGL objects.
        // (Contexts that did share ran the same, within the noise, and
        // ended as cleanly.)
        let context = api.create_context(display, egl.config, None, &CONTEXT).map_err(failed("eglCreateContext"))?;
        // From here on a failure drops `current`, which destroys the context.
        let current = Current { egl: Arc::clone(&egl), context };
        // No surface (EGL_KHR_surfaceless_context): a compute shader draws
        // nothing. The context is now this thread's, and no other thread can
        // make it current until it is released.
        api.make_current(display, None, None, Some(context)).map_err(failed("eglMakeCurrent"))?;
        let load = |name: &str| api.get_proc_address(name).map_or(std::ptr::null(), |function| function as *const c_void);
        // SAFETY: a context is current on this thread (glow reads GL_VERSION
        // through it, and panics if it cannot), and eglGetProcAddress gives
        // functions of that context's driver.
        let gl = Rc::new(unsafe { glow::Context::from_loader_function(load) });

        let version = gl.version();
        // An OpenGL ES 3.1 context also has compute shaders, and would get
        // as far as failing to compile `#version 430`.
        if version.is_embedded || (version.major, version.minor) < (4, 3) {
            return Err(format!("{}: the context is {version:?}, and compute shaders need OpenGL 4.3", egl.card));
        }
        if buffers != Buffers::SubData && (version.major, version.minor) < (4, 4) && !gl.supported_extensions().contains("GL_ARB_buffer_storage") {
            return Err(format!("{}: no glBufferStorage (OpenGL 4.4 or ARB_buffer_storage): use buffers=subdata", egl.card));
        }
        // SAFETY (to the end of the function): the context is current on
        // this thread.
        let renderer = unsafe { format!("{}, OpenGL {}", gl.get_parameter_string(glow::RENDERER), gl.get_parameter_string(glow::VERSION)) };
        // One submission is one dispatch over one shader storage block.
        let groups = spec.slot_words().div_ceil(LOCAL_SIZE);
        let (most_groups, most_bytes) = unsafe { (gl.get_parameter_indexed_i32(glow::MAX_COMPUTE_WORK_GROUP_COUNT, 0), gl.get_parameter_i64(glow::MAX_SHADER_STORAGE_BLOCK_SIZE)) };
        if groups > most_groups as usize || spec.slot_bytes() > most_bytes as usize {
            return Err(format!("{}: {} words in a submission are more than one dispatch may cover", egl.card, spec.slot_words()));
        }

        // Objects a failure below leaves behind go with the context.
        let program = unsafe {
            let shader = gl.create_shader(glow::COMPUTE_SHADER)?;
            gl.shader_source(shader, SHADER);
            gl.compile_shader(shader);
            if !gl.get_shader_compile_status(shader) {
                return Err(format!("hash.comp: {}", gl.get_shader_info_log(shader)));
            }
            let program = gl.create_program()?;
            gl.attach_shader(program, shader);
            gl.link_program(program);
            // The program keeps the compiled code.
            gl.delete_shader(shader);
            if !gl.get_program_link_status(program) {
                return Err(format!("hash.comp: {}", gl.get_program_info_log(program)));
            }
            program
        };
        let (count, rounds) = unsafe { (gl.get_uniform_location(program, "count"), gl.get_uniform_location(program, "rounds")) };
        let (Some(count), Some(rounds)) = (count, rounds) else {
            return Err("hash.comp: no `count` or `rounds` uniform".to_string());
        };
        unsafe {
            // The program in use is context state, and this context has one
            // program: bound once. A uniform's value is the program's state:
            // `rounds` is set once, `count` in every submit.
            gl.use_program(Some(program));
            gl.uniform_1_u32(Some(&rounds), spec.rounds);
        }
        check(&gl, "making the compute program")?;
        let gathered = if buffers == Buffers::SubData { vec![0; spec.slot_words()] } else { Vec::new() };
        Ok(OpenGl {
            gl,
            program,
            count,
            buffers,
            flush,
            gathered,
            spec: spec.clone(),
            renderer,
            _current: current,
        })
    }

    fn slot(&self) -> Result<Slot, String> {
        let (gl, bytes) = (&self.gl, self.spec.slot_bytes() as i32);
        let (input, output, transfer);
        match self.buffers {
            Buffers::Direct => {
                input = Buffer::mapped(gl, bytes, glow::MAP_WRITE_BIT)?;
                output = Buffer::mapped(gl, bytes, glow::MAP_READ_BIT)?;
                transfer = None;
            }
            Buffers::Staged => {
                input = Buffer::plain(gl, bytes, glow::STREAM_COPY)?;
                output = Buffer::plain(gl, bytes, glow::STREAM_COPY)?;
                transfer = Some((Buffer::mapped(gl, bytes, glow::MAP_WRITE_BIT)?, Buffer::mapped(gl, bytes, glow::MAP_READ_BIT)?));
            }
            Buffers::SubData => {
                input = Buffer::plain(gl, bytes, glow::STREAM_DRAW)?;
                output = Buffer::plain(gl, bytes, glow::STREAM_READ)?;
                transfer = None;
            }
        }
        Ok(Slot { gl: Rc::clone(gl), input, output, transfer, fence: None })
    }

    /// `glClientWaitSync`: whether the fence has signalled, waiting at most
    /// `nanos` for it. With zero it only asks.
    fn signalled(&self, fence: glow::Fence, nanos: i32) -> Result<bool, String> {
        // With `flush=wait` the wait itself hands the work over, if the
        // fence has not signalled: the specification's remedy for a fence
        // that was never flushed.
        let flags = if self.flush == Flush::Wait { glow::SYNC_FLUSH_COMMANDS_BIT } else { 0 };
        // SAFETY: the context is current, and the fence is a live sync
        // object of this context.
        match unsafe { self.gl.client_wait_sync(fence, flags, nanos) } {
            glow::ALREADY_SIGNALED | glow::CONDITION_SATISFIED => Ok(true),
            glow::TIMEOUT_EXPIRED => Ok(false),
            // GL_WAIT_FAILED, which also leaves an OpenGL error.
            _ => Err(check(&self.gl, "glClientWaitSync").err().unwrap_or_else(|| "glClientWaitSync: GL_WAIT_FAILED".to_string())),
        }
    }
}

impl Drop for OpenGl {
    fn drop(&mut self) {
        // SAFETY: on the device thread, with the context still current (it
        // is released when `_current` is dropped, after this).
        unsafe { self.gl.delete_program(self.program) };
    }
}

impl Device for OpenGl {
    type In = Vec<Unit>;
    type Unit = Unit;
    type Out = Out;
    type Slot = Slot;
    type Error = String;

    fn slots(&mut self) -> Result<Vec<Slot>, String> {
        let slots = (0..self.spec.slots).map(|_| self.slot()).collect::<Result<Vec<_>, _>>()?;
        println!("opengl device {}: {} ({})", self.spec.index, self.renderer, self._current.egl.card);
        Ok(slots)
    }

    fn capacity(&self) -> usize {
        self.spec.capacity
    }

    fn unpack(item: Vec<Unit>, units: &mut Units<'_, Unit>) {
        units.extend(item);
    }

    fn submit(&mut self, slot: &mut Slot, units: &[Unit]) -> Result<(), String> {
        let gl = &*self.gl;
        // SAFETY: the context is current on this thread; the buffers are
        // this slot's, and nothing of the slot is in flight, so the card is
        // not using them; a mapping is `slot_words` words long and lasts as
        // long as its buffer.
        let fence = unsafe {
            // The upload: into memory the slot owns, never a pointer into
            // `units`. `pack` only writes, which suits a write mapping.
            let host = slot.upload();
            let words = if host.is_null() {
                let words = pack(units, &mut self.gathered);
                gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(slot.input.id));
                // glBufferSubData copies the words before it returns.
                gl.buffer_sub_data_u8_slice(glow::COPY_WRITE_BUFFER, 0, std::slice::from_raw_parts(self.gathered.as_ptr().cast(), words * 4));
                words
            } else {
                pack(units, std::slice::from_raw_parts_mut(host, self.spec.slot_words()))
            };
            let bytes = words as i32 * 4;
            if let Some((upload, _)) = &slot.transfer {
                gl.bind_buffer(glow::COPY_READ_BUFFER, Some(upload.id));
                gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(slot.input.id));
                gl.copy_buffer_sub_data(glow::COPY_READ_BUFFER, glow::COPY_WRITE_BUFFER, 0, 0, bytes);
            }
            // Buffer bindings are context state and differ from slot to
            // slot: set for every submission. A batch is often not full, so
            // the count is too.
            gl.bind_buffer_base(glow::SHADER_STORAGE_BUFFER, 0, Some(slot.input.id));
            gl.bind_buffer_base(glow::SHADER_STORAGE_BUFFER, 1, Some(slot.output.id));
            gl.uniform_1_u32(Some(&self.count), words as u32);
            // Queues the work; it does not wait for it.
            gl.dispatch_compute(words.div_ceil(LOCAL_SIZE) as u32, 1, 1);
            // What a shader wrote is only promised to whoever reads it after
            // a barrier that names how it will be read: through the mapping,
            // or with glGetBufferSubData or glCopyBufferSubData. (From the
            // specification: NVIDIA's driver gave right results without it.)
            gl.memory_barrier(if self.buffers == Buffers::Direct { glow::CLIENT_MAPPED_BUFFER_BARRIER_BIT } else { glow::BUFFER_UPDATE_BARRIER_BIT });
            if let Some((_, download)) = &slot.transfer {
                gl.bind_buffer(glow::COPY_READ_BUFFER, Some(slot.output.id));
                gl.bind_buffer(glow::COPY_WRITE_BUFFER, Some(download.id));
                gl.copy_buffer_sub_data(glow::COPY_READ_BUFFER, glow::COPY_WRITE_BUFFER, 0, 0, bytes);
            }
            // The fence signals when everything queued before it is done.
            let fence = gl.fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0)?;
            // glFlush hands the queued commands, the fence among them, to
            // the card. It does not wait. Without it OpenGL may hold them
            // back: the card then idles until something else flushes, and
            // the specification lets a wait on the fence hang.
            if self.flush == Flush::Submit {
                gl.flush();
            }
            fence
        };
        // OpenGL reports nothing by return value: ask once for the lot.
        let made = check(gl, "queueing a submission");
        if made.is_err() || fence.0.is_null() {
            // SAFETY: as above. What was queued uses the slot's buffers, so
            // it is waited for before the error is returned: glFinish.
            unsafe {
                gl.finish();
                if !fence.0.is_null() {
                    gl.delete_sync(fence);
                }
            }
            return made.and(Err("glFenceSync gave no sync object".to_string()));
        }
        slot.fence = Some(fence);
        Ok(())
    }

    fn poll(&mut self, slot: &mut Slot) -> Result<bool, String> {
        match slot.fence {
            // A timeout of zero never blocks.
            Some(fence) => self.signalled(fence, 0),
            None => Ok(true),
        }
    }

    fn wait(&mut self, slot: &mut Slot, timeout: Duration) -> Result<bool, String> {
        if let (true, Some(fence)) = (self.spec.native_wait, slot.fence) {
            // glClientWaitSync takes the timeout in nanoseconds, and glow
            // takes it as an `i32`: at most 2.1 s, more than the loop asks.
            // It need not sleep. On NVIDIA's driver it spun: the device
            // thread used a whole core where the loop below used 0.15 of
            // one, for the same rate with kernels of 16 ms. Mesa's slept.
            return self.signalled(fence, i32::try_from(timeout.as_nanos()).unwrap_or(i32::MAX));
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

impl Backend for OpenGl {
    fn read(&mut self, slot: &mut Slot, words: usize, into: &mut Vec<u32>) -> Result<(), String> {
        let gl = &*self.gl;
        into.clear();
        let host = slot.download();
        if host.is_null() {
            into.reserve(words);
            // The fence has signalled, yet this call can still wait. On
            // NVIDIA's driver, with kernels of 16 ms, it took 3.4 ms with one
            // slot and 12 to 13 ms with two or three, the others' work being
            // queued behind this slot's, and the device thread spun for it.
            // Reading a mapping took 1.1 ms. On Mesa's it did not wait.
            // SAFETY: the context is current. glGetBufferSubData fills all of
            // the `words` words of spare room it is given, and only then are
            // they counted as the vector's.
            unsafe {
                gl.bind_buffer(glow::COPY_READ_BUFFER, Some(slot.output.id));
                gl.get_buffer_sub_data(glow::COPY_READ_BUFFER, 0, std::slice::from_raw_parts_mut(into.as_mut_ptr().cast(), words * 4));
                check(gl, "glGetBufferSubData")?;
                into.set_len(words);
            }
        } else {
            // SAFETY: the mapping is at least `words` long, and the slot's
            // fence has signalled, so the card has finished writing it.
            into.extend_from_slice(unsafe { std::slice::from_raw_parts(host, words) });
        }
        if let Some(fence) = slot.fence.take() {
            // A sync object is used once. SAFETY: it is this context's.
            unsafe { gl.delete_sync(fence) };
        }
        Ok(())
    }
}

fn main() -> std::process::ExitCode {
    // One display for the process, initialised before any device thread.
    let egl = Egl::open().map(Arc::new);
    if let Ok(egl) = &egl {
        println!("opengl: EGL device `{}`", egl.card);
    }
    let shared = egl.clone();
    let code = gpu_harness::main("opengl", move |spec: &Spec| OpenGl::open(shared.clone()?, spec));
    // The harness has joined the device threads, and each has released and
    // destroyed its context: now the display can be terminated (see `Egl`).
    drop(egl);
    code
}
