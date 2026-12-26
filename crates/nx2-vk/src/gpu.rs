//! The card: which one, what it must be able to do, and what its driver says.

use std::ffi::{CStr, c_char, c_void};
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use ash::{ext, khr, vk};
use nx2_shader::HostProfile;

use crate::format;

/// How long anything waits for the card. A longer wait means that it does not answer any more.
const LIMIT: Duration = Duration::from_secs(10);
/// The same for a card in software, which needs seconds for much work on a busy machine.
const SOFTWARE_LIMIT: Duration = Duration::from_secs(60);

/// Held while an instance or a device is made or destroyed. The Vulkan loader (1.4.309) looks through its list of instances
/// in `vkGetDeviceProcAddr` without a lock, and crashes when another thread destroys one meanwhile.
static OPENING: Mutex<()> = Mutex::new(());

/// The maker of cards that take a place between two texels as the console does.
const NVIDIA: u32 = 0x10de;
const VALIDATION: &CStr = c"VK_LAYER_KHRONOS_validation";

/// The extensions for pictures that others show.
const SHARING: [&CStr; 2] = [khr::external_memory_fd::NAME, khr::external_semaphore_fd::NAME];

/// The extensions that the renderer cannot do without.
const EXTENSIONS: [&CStr; 7] = [
    ext::depth_clip_control::NAME,
    ext::extended_dynamic_state3::NAME,
    ext::primitive_topology_list_restart::NAME,
    ext::provoking_vertex::NAME,
    ext::robustness2::NAME,
    ext::vertex_attribute_divisor::NAME,
    ext::vertex_input_dynamic_state::NAME,
];

/// Features that are looked for, and then turned on.
#[derive(Default)]
struct Features {
    core: vk::PhysicalDeviceFeatures,
    v11: vk::PhysicalDeviceVulkan11Features<'static>,
    v12: vk::PhysicalDeviceVulkan12Features<'static>,
    v13: vk::PhysicalDeviceVulkan13Features<'static>,
    clip: vk::PhysicalDeviceDepthClipControlFeaturesEXT<'static>,
    dynamic: vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'static>,
    restart: vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT<'static>,
    provoking: vk::PhysicalDeviceProvokingVertexFeaturesEXT<'static>,
    divisor: vk::PhysicalDeviceVertexAttributeDivisorFeaturesEXT<'static>,
    input: vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT<'static>,
    robust: vk::PhysicalDeviceRobustness2FeaturesEXT<'static>,
    /// Only with [`ext::mesh_shader`].
    mesh: vk::PhysicalDeviceMeshShaderFeaturesEXT<'static>,
    /// Only with [`ext::custom_border_color`].
    border: vk::PhysicalDeviceCustomBorderColorFeaturesEXT<'static>,
    /// Only with [`ext::border_color_swizzle`].
    border_swizzle: vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT<'static>,
}

impl Features {
    /// What images need that have memory only in parts.
    fn sparse(core: &mut vk::PhysicalDeviceFeatures) -> [&mut vk::Bool32; 3] {
        [
            &mut core.sparse_binding,
            &mut core.sparse_residency_image2_d,
            &mut core.sparse_residency_aliased,
        ]
    }

    /// Each feature that the renderer needs, by its name.
    fn needed(&mut self) -> [(&mut vk::Bool32, &'static str); 36] {
        let Self {
            core,
            v11,
            v12,
            v13,
            clip,
            dynamic,
            restart,
            provoking,
            divisor,
            input,
            robust,
            ..
        } = self;
        [
            (&mut core.depth_bias_clamp, "depthBiasClamp"),
            (&mut core.depth_clamp, "depthClamp"),
            (&mut core.dual_src_blend, "dualSrcBlend"),
            (&mut core.fill_mode_non_solid, "fillModeNonSolid"),
            (&mut core.full_draw_index_uint32, "fullDrawIndexUint32"),
            (&mut core.fragment_stores_and_atomics, "fragmentStoresAndAtomics"),
            (&mut core.image_cube_array, "imageCubeArray"),
            (&mut core.independent_blend, "independentBlend"),
            (&mut core.robust_buffer_access, "robustBufferAccess"),
            (&mut core.sampler_anisotropy, "samplerAnisotropy"),
            (
                &mut core.shader_storage_image_read_without_format,
                "shaderStorageImageReadWithoutFormat",
            ),
            (
                &mut core.shader_storage_image_write_without_format,
                "shaderStorageImageWriteWithoutFormat",
            ),
            (&mut core.texture_compression_bc, "textureCompressionBC"),
            (&mut core.vertex_pipeline_stores_and_atomics, "vertexPipelineStoresAndAtomics"),
            (&mut v12.sampler_mirror_clamp_to_edge, "samplerMirrorClampToEdge"),
            (&mut v13.compute_full_subgroups, "computeFullSubgroups"),
            (&mut v13.subgroup_size_control, "subgroupSizeControl"),
            (&mut v11.shader_draw_parameters, "shaderDrawParameters"),
            (&mut v12.timeline_semaphore, "timelineSemaphore"),
            (&mut v13.dynamic_rendering, "dynamicRendering"),
            (&mut v13.shader_demote_to_helper_invocation, "shaderDemoteToHelperInvocation"),
            (&mut v13.synchronization2, "synchronization2"),
            (&mut clip.depth_clip_control, "depthClipControl"),
            (&mut dynamic.extended_dynamic_state3_color_blend_enable, "dynamic blending"),
            (&mut dynamic.extended_dynamic_state3_color_blend_equation, "dynamic blend equations"),
            (&mut dynamic.extended_dynamic_state3_color_write_mask, "dynamic colour masks"),
            (&mut dynamic.extended_dynamic_state3_depth_clamp_enable, "dynamic depth clamping"),
            (
                &mut dynamic.extended_dynamic_state3_depth_clip_negative_one_to_one,
                "dynamic depth ranges",
            ),
            (&mut dynamic.extended_dynamic_state3_polygon_mode, "dynamic polygon modes"),
            (
                &mut dynamic.extended_dynamic_state3_provoking_vertex_mode,
                "dynamic provoking vertices",
            ),
            (&mut restart.primitive_topology_list_restart, "primitiveTopologyListRestart"),
            (&mut provoking.provoking_vertex_last, "provokingVertexLast"),
            (
                &mut divisor.vertex_attribute_instance_rate_divisor,
                "vertexAttributeInstanceRateDivisor",
            ),
            (
                &mut divisor.vertex_attribute_instance_rate_zero_divisor,
                "vertexAttributeInstanceRateZeroDivisor",
            ),
            (&mut input.vertex_input_dynamic_state, "vertexInputDynamicState"),
            (&mut robust.null_descriptor, "nullDescriptor"),
        ]
    }
}

/// How the renderer is started.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Part of the name of the card to use. Without it: a card of its own, then one in the processor, then software.
    pub card: Option<String>,
    /// Khronos' validation layer checks each call. It is slow, and it has to be installed.
    pub validation: bool,
    /// Textures that the card cannot read keep the exact colours of their pixels, whatever memory that takes. For comparing
    /// pictures.
    pub exact_textures: bool,
    /// A folder for what makes the next start faster: translated programs, and the driver's pipelines. It is made when it is
    /// not there, and can be deleted. One for each title is best, as all pipelines in it are made when the renderer starts.
    pub cache: Option<PathBuf>,
}

/// What went wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// There is no Vulkan driver to load.
    NoVulkan(String),
    /// Validation was asked for, and its layer is not installed.
    NoValidation,
    /// No card fits. Each one's name with what it lacks.
    NoCard {
        /// The name that was asked for.
        wanted: Option<String>,
        /// The cards there are, and what is missing on each.
        cards: Vec<(String, Vec<String>)>,
    },
    /// A call failed.
    Call(&'static str, vk::Result),
    /// Only an image has what these bytes should be. They have to be written back first, and then it goes on from the start.
    Drawn(u64, u64),
    /// The pipeline is not made yet, and the draw did not want to wait for it.
    Waits,
    /// The card did not finish in time.
    NoAnswer(&'static str, Duration),
    /// There is no memory of the kind that is needed.
    NoMemoryType(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoVulkan(why) => write!(f, "there is no Vulkan, which nx2emu draws with: {why}"),
            Self::NoValidation => {
                write!(
                    f,
                    "validation was asked for, and VK_LAYER_KHRONOS_validation is not installed"
                )
            }
            Self::NoCard { wanted, cards } => {
                match wanted {
                    Some(name) => write!(f, "no graphics card named \"{name}\" can be used.")?,
                    None => write!(
                        f,
                        "no graphics card can be used. nx2emu needs one with Vulkan 1.3."
                    )?,
                }
                if cards.is_empty() {
                    write!(f, " No driver knows a card here.")?;
                }
                for (name, missing) in cards {
                    if missing.is_empty() {
                        write!(f, " {name}: has another name.")?;
                    } else {
                        write!(f, " {name}: lacks {}.", missing.join(", "))?;
                    }
                }
                Ok(())
            }
            Self::Waits => write!(f, "a pipeline is not made yet"),
            Self::Call(what, why) => write!(f, "{what} failed: {why}"),
            Self::Drawn(from, to) => write!(f, "only an image has the bytes {from:#x} to {to:#x}"),
            Self::NoAnswer(what, limit) => {
                write!(f, "the graphics card did not answer in {} s ({what})", limit.as_secs())
            }
            Self::NoMemoryType(what) => write!(f, "the graphics card has no memory for {what}"),
        }
    }
}

impl std::error::Error for Error {}

/// Names a failed call.
pub trait Named<T> {
    /// The value, or the error with the call's name.
    fn named(self, what: &'static str) -> Result<T, Error>;
}

impl<T> Named<T> for Result<T, vk::Result> {
    fn named(self, what: &'static str) -> Result<T, Error> {
        self.map_err(|why| Error::Call(what, why))
    }
}

/// What the validation layer said. It can be read after the renderer is gone, for what was not cleaned up.
#[derive(Debug, Default)]
pub struct Messages(Mutex<Vec<String>>);

impl Messages {
    /// Takes them.
    pub fn take(&self) -> Vec<String> {
        std::mem::take(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

/// What a card can do for images that have memory only in parts.
#[derive(Clone, Copy, Debug)]
pub struct SparseLimits {
    /// Where an image has no memory, reads give zeros and writes go nowhere.
    pub is_strict: bool,
    /// Bytes of all such images together, those without memory included.
    pub space: u64,
}

/// What a card can do for borders of any colour.
#[derive(Clone, Copy, Debug)]
pub struct Borders {
    /// A sampler does not have to say which format it is for, but for a few formats of 16 bits.
    pub without_format: bool,
    /// The order of the channels in a view can be told to the sampler.
    pub swizzles: bool,
    /// The sampler finds that out by itself.
    pub from_image: bool,
    /// How many of these samplers there can be.
    pub most: usize,
}

/// What a card can do for task and mesh programs.
#[derive(Clone, Copy, Debug)]
pub struct MeshLimits {
    /// What these programs are translated for.
    pub host: HostProfile,
    /// The most workgroups of a draw.
    pub groups: u32,
    /// Mesa's compiler for Intel (25.0.7 and 26.1.6) crashes when a pixel program behind a mesh program reads `PointCoord`.
    pub loses_points: bool,
}

/// Programs that the driver compiles or that are translated for it, for whoever shows that there is work.
#[derive(Default)]
pub struct Making {
    done: AtomicU64,
    /// How many are begun and not ended, and since when there is one.
    begun: Mutex<(u32, Option<Instant>)>,
}

impl Making {
    /// Until [`Making::end`], one is made.
    pub fn start(&self) {
        let mut begun = self.begun.lock().unwrap_or_else(PoisonError::into_inner);
        begun.0 += 1;
        begun.1.get_or_insert_with(Instant::now);
    }

    pub fn end(&self) {
        self.done.fetch_add(1, Ordering::Relaxed);
        let mut begun = self.begun.lock().unwrap_or_else(PoisonError::into_inner);
        begun.0 -= 1;
        if begun.0 == 0 {
            begun.1 = None;
        }
    }

    /// One is made until the result is dropped.
    pub fn begin(&self) -> impl Drop + '_ {
        struct End<'a>(&'a Making);
        impl Drop for End<'_> {
            fn drop(&mut self) {
                self.0.end();
            }
        }
        self.start();
        End(self)
    }

    /// How many were made, and for how long the one that is made now is in work.
    pub fn now(&self) -> (u64, Option<Duration>) {
        let (_, since) = *self.begun.lock().unwrap_or_else(PoisonError::into_inner);
        (self.done.load(Ordering::Relaxed), since.map(|since| since.elapsed()))
    }
}

/// The card, open for use.
pub struct Gpu {
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub family: u32,
    /// The card's name and its driver.
    pub name: String,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub limits: vk::PhysicalDeviceLimits,
    /// The bits of a time stamp that count. 0 when there are none.
    pub clock_bits: u32,
    /// How long anything waits for the card.
    pub patience: Duration,
    /// The largest buffer.
    pub max_buffer: u64,
    /// What shaders are translated for.
    pub host: HostProfile,
    pub dynamic: ext::extended_dynamic_state3::Device,
    pub input: ext::vertex_input_dynamic_state::Device,
    /// For task and mesh programs, when the card can.
    pub meshes: Option<(ext::mesh_shader::Device, MeshLimits)>,
    /// For pictures that others show, when the card can.
    pub outside: Option<crate::share::Outside>,
    /// For images that have memory only in parts, when the card can.
    pub sparse: Option<SparseLimits>,
    /// Samplers can take the least or the most of the texels in place of their average.
    pub reduces: bool,
    /// For samplers with any border colour, when the card can.
    pub borders: Option<Borders>,
    /// Behind a uniform buffer programs read zeros, from the next multiple of this on. `None` when the card does not promise it.
    pub ends: Option<u64>,
    /// [`Options::exact_textures`].
    pub exact_textures: bool,
    has_budget: bool,
    physical: vk::PhysicalDevice,
    instance: ash::Instance,
    debug: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    /// The messenger has its address, so it outlives the instance.
    pub messages: Arc<Messages>,
    /// Why the card is not used any more.
    failure: OnceLock<Error>,
    pub making: Making,
    _entry: ash::Entry,
}

/// Keeps a message of the validation layer.
unsafe extern "system" fn message(
    _severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: Vulkan gives a valid structure with texts that end in 0, and `user` is the `Messages` of `Gpu`, which
    // lives until the instance is gone.
    let (text, messages) = unsafe {
        // Programs may give colours that no target takes. Vulkan drops them, and the layer warns.
        let name = (*data).p_message_id_name;
        let unused = c"Undefined-Value-ShaderOutputNotConsumed-DynamicRendering";
        if !name.is_null() && CStr::from_ptr(name) == unused {
            return vk::FALSE;
        }
        let text = (*data).p_message;
        let text = if text.is_null() {
            String::new()
        } else {
            CStr::from_ptr(text).to_string_lossy().into_owned()
        };
        (text, &*user.cast::<Messages>())
    };
    messages.0.lock().unwrap_or_else(PoisonError::into_inner).push(text);
    vk::FALSE
}

fn text(chars: &[c_char]) -> String {
    let bytes: Vec<u8> =
        chars.iter().take_while(|&&c| c != 0).map(|&c| c.to_ne_bytes()[0]).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Undoes the start when a later step of it fails.
struct Opening {
    instance: ash::Instance,
    debug: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    messages: Arc<Messages>,
}

impl Opening {
    fn close(&mut self) {
        // SAFETY: called once, by whoever owns these last, when nothing made from the instance is left. The
        // messenger goes before the instance, and the messages are dropped after both.
        unsafe {
            if let Some((debug, messenger)) = self.debug.take() {
                debug.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// Whether buffers and semaphores can go to other programs as opaque file descriptors. The card has [`SHARING`].
fn can_share(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    let buffer = vk::PhysicalDeviceExternalBufferInfo::default()
        .usage(crate::share::USAGE)
        .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
    let semaphore = vk::PhysicalDeviceExternalSemaphoreInfo::default()
        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
    let mut buffers = vk::ExternalBufferProperties::default();
    let mut semaphores = vk::ExternalSemaphoreProperties::default();
    // SAFETY: `physical` is of this instance, and the structures live until the calls return.
    unsafe {
        instance.get_physical_device_external_buffer_properties(physical, &buffer, &mut buffers);
        instance.get_physical_device_external_semaphore_properties(
            physical,
            &semaphore,
            &mut semaphores,
        );
    }
    let buffers = buffers.external_memory_properties.external_memory_features;
    buffers.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
        && semaphores
            .external_semaphore_features
            .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
}

struct Card {
    physical: vk::PhysicalDevice,
    kind: vk::PhysicalDeviceType,
    name: String,
    driver: String,
    family: Option<u32>,
    limits: vk::PhysicalDeviceLimits,
    /// The bits of a time stamp that count. 0 when there are none.
    clock_bits: u32,
    max_buffer: u64,
    host: HostProfile,
    has_budget: bool,
    /// The UUIDs of the device and the driver, when it can share.
    shares: Option<[[u8; 16]; 2]>,
    sparse: Option<SparseLimits>,
    reduces: bool,
    borders: Option<Borders>,
    ends: Option<u64>,
    meshes: Option<MeshLimits>,
    missing: Vec<String>,
}

impl Card {
    fn look(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Result<Self, Error> {
        let mut maintenance = vk::PhysicalDeviceMaintenance4Properties::default();
        let mut floats = vk::PhysicalDeviceFloatControlsProperties::default();
        let mut lanes = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut ids = vk::PhysicalDeviceIDProperties::default();
        let mut properties =
            vk::PhysicalDeviceProperties2::default().push_next(&mut driver).push_next(&mut ids);
        // SAFETY: `physical` is of this instance, and the instance is of Vulkan 1.3 (as are the calls below).
        let version = unsafe { instance.get_physical_device_properties(physical) }.api_version;
        let new = version >= vk::API_VERSION_1_3;
        if new {
            properties = properties.push_next(&mut maintenance).push_next(&mut floats);
            properties = properties.push_next(&mut lanes);
        }
        // SAFETY: as above. The chain has only structures that this version knows.
        unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
        let base = properties.properties;
        let uuids = [ids.device_uuid, ids.driver_uuid];
        let mut missing = Vec::new();
        if !new {
            missing.push(format!(
                "Vulkan 1.3 (it has {}.{})",
                vk::api_version_major(version),
                vk::api_version_minor(version)
            ));
        }

        let mut extensions = Vec::new();
        if new {
            // SAFETY: as above.
            extensions = unsafe { instance.enumerate_device_extension_properties(physical) }
                .named("vkEnumerateDeviceExtensionProperties")?;
        }
        let has = |name: &CStr| extensions.iter().any(|e| e.extension_name_as_c_str() == Ok(name));
        let lacks = EXTENSIONS.iter().filter(|name| new && !has(name));
        missing.extend(lacks.map(|name| name.to_string_lossy().into_owned()));
        let has_border = has(ext::custom_border_color::NAME);
        let has_swizzle = has_border && has(ext::border_color_swizzle::NAME);
        let has_mesh = has(ext::mesh_shader::NAME);
        let (mut parts, mut reduces, mut borders) = (false, false, None);
        let (mut can_mesh, mut has_addresses, mut has_ends) = (false, false, false);
        if missing.is_empty() {
            let mut all = Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut all.v11)
                .push_next(&mut all.v12)
                .push_next(&mut all.v13)
                .push_next(&mut all.clip)
                .push_next(&mut all.dynamic)
                .push_next(&mut all.restart)
                .push_next(&mut all.provoking)
                .push_next(&mut all.divisor)
                .push_next(&mut all.input)
                .push_next(&mut all.robust);
            if has_border {
                features = features.push_next(&mut all.border);
            }
            if has_swizzle {
                features = features.push_next(&mut all.border_swizzle);
            }
            if has_mesh {
                features = features.push_next(&mut all.mesh);
            }
            // SAFETY: as above. The card has the extensions whose structures are in the chain.
            unsafe { instance.get_physical_device_features2(physical, &mut features) };
            all.core = features.features;
            parts = Features::sparse(&mut all.core).iter().all(|has| **has != vk::FALSE);
            reduces = all.v12.sampler_filter_minmax != vk::FALSE;
            can_mesh = all.mesh.task_shader != vk::FALSE && all.mesh.mesh_shader != vk::FALSE;
            has_addresses = all.v12.buffer_device_address != vk::FALSE;
            has_ends = all.robust.robust_buffer_access2 != vk::FALSE;
            borders = (all.border.custom_border_colors != vk::FALSE).then_some(Borders {
                without_format: all.border.custom_border_color_without_format != vk::FALSE,
                swizzles: all.border_swizzle.border_color_swizzle != vk::FALSE,
                from_image: all.border_swizzle.border_color_swizzle_from_image != vk::FALSE,
                most: 0,
            });
            for (has, feature) in all.needed() {
                if *has == vk::FALSE {
                    missing.push(feature.to_owned());
                }
            }
        }

        if let Some(borders) = &mut borders {
            let mut most = vk::PhysicalDeviceCustomBorderColorPropertiesEXT::default();
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut most);
            // SAFETY: as above. The card has the extension whose structure is in the chain.
            unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
            borders.most = most.max_custom_border_color_samplers as usize;
        }

        let mut ends = None;
        if has_ends {
            let mut steps = vk::PhysicalDeviceRobustness2PropertiesEXT::default();
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut steps);
            // SAFETY: as above. The card has the extension whose structure is in the chain.
            unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
            ends = Some(steps.robust_uniform_buffer_access_size_alignment.max(1));
        }

        // What the console's 3D class allows.
        let limits = base.limits;
        for (has, needed, limit) in [
            (limits.max_image_dimension2_d, 16384, "maxImageDimension2D"),
            (limits.max_image_dimension3_d, 2048, "maxImageDimension3D"),
            (limits.max_image_array_layers, 2048, "maxImageArrayLayers"),
            (limits.max_framebuffer_layers, 2048, "maxFramebufferLayers"),
            (limits.max_color_attachments, 8, "maxColorAttachments"),
        ] {
            if has < needed {
                missing.push(format!("{limit} of {needed} (it has {has})"));
            }
        }

        // SAFETY: as above.
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let all = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        let family = families.iter().position(|family| family.queue_flags.contains(all));
        if family.is_none() {
            missing.push("a queue for graphics and compute".to_owned());
        }
        let binds =
            |family: usize| families[family].queue_flags.contains(vk::QueueFlags::SPARSE_BINDING);
        let sparse = (parts && family.is_some_and(binds)).then_some(SparseLimits {
            is_strict: base.sparse_properties.residency_non_resident_strict != vk::FALSE,
            space: limits.sparse_address_space_size,
        });
        let host = HostProfile {
            subgroup32: (lanes.min_subgroup_size..=lanes.max_subgroup_size).contains(&32)
                && lanes.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE),
            blurred_edges: base.vendor_id != NVIDIA,
            // The renderer needs the feature.
            formatless_reads: true,
            denormals_kept: floats.shader_denorm_preserve_float32 != 0,
            denormals_flushed: floats.shader_denorm_flush_to_zero_float32 != 0,
            special_floats_kept: floats.shader_signed_zero_inf_nan_preserve_float32 != 0,
            storage_alignment: limits.min_storage_buffer_offset_alignment as u32,
            ..HostProfile::default()
        };
        let mut meshes = None;
        if can_mesh {
            let mut most = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
            let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut most);
            // SAFETY: as above. The card has the extension whose structure is in the chain.
            unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
            let is_intel = driver.driver_id == vk::DriverId::INTEL_OPEN_SOURCE_MESA;
            // Mesa before 25.1 takes the address of these stages' descriptor sets from a wrong register.
            let by_address = is_intel && base.driver_version < vk::make_api_version(0, 25, 1, 0);
            let both = vk::ShaderStageFlags::TASK_EXT | vk::ShaderStageFlags::MESH_EXT;
            let has_lanes = lanes.required_subgroup_size_stages.contains(both);
            meshes = (has_addresses || !by_address).then_some(MeshLimits {
                host: HostProfile {
                    subgroup32: host.subgroup32 && has_lanes,
                    meshes_by_address: by_address,
                    ..host
                },
                groups: [
                    most.max_task_work_group_count[0],
                    most.max_task_work_group_total_count,
                    most.max_mesh_work_group_count[0],
                    most.max_mesh_work_group_total_count,
                ]
                .into_iter()
                .fold(u32::MAX, u32::min),
                loses_points: is_intel,
            });
        }
        Ok(Self {
            physical,
            kind: base.device_type,
            name: text(&base.device_name),
            driver: format!("{} {}", text(&driver.driver_name), text(&driver.driver_info)),
            family: family.map(|family| family as u32),
            limits,
            clock_bits: family.map_or(0, |index| families[index].timestamp_valid_bits),
            max_buffer: maintenance.max_buffer_size,
            host,
            has_budget: has(ext::memory_budget::NAME),
            shares: (SHARING.iter().all(|name| has(name)) && can_share(instance, physical))
                .then_some(uuids),
            sparse,
            reduces,
            borders,
            ends,
            meshes,
            missing,
        })
    }

    fn rank(&self) -> u32 {
        match self.kind {
            vk::PhysicalDeviceType::DISCRETE_GPU => 0,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
            _ => 3,
        }
    }
}

/// Memory of the card, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryUse {
    /// What the renderer holds, also the parts that are free for the next image or buffer.
    pub held: u64,
    /// What of it is in use.
    pub used: u64,
    /// What of that is in use by buffers. The rest is images.
    pub buffers: u64,
    /// Memory that the processor sees, for uploads and for reading back.
    pub staging: u64,
    /// What this program uses, as the driver counts it. `None` when the driver does not say.
    pub driver: Option<u64>,
    /// What this program can use before things get slow, as the driver estimates it.
    pub budget: Option<u64>,
    /// How much the card has.
    pub size: u64,
}

impl Gpu {
    /// Opens a card.
    pub fn open(options: &Options) -> Result<Self, Error> {
        let _one_at_a_time = OPENING.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: loading the system's Vulkan loader runs its start code, which is what every Vulkan program relies on.
        let entry =
            unsafe { ash::Entry::load() }.map_err(|why| Error::NoVulkan(why.to_string()))?;
        let mut layers = Vec::new();
        let mut extensions = Vec::new();
        if options.validation {
            // SAFETY: the entry is loaded.
            let there = unsafe { entry.enumerate_instance_layer_properties() }
                .named("vkEnumerateInstanceLayerProperties")?;
            if !there.iter().any(|layer| layer.layer_name_as_c_str() == Ok(VALIDATION)) {
                return Err(Error::NoValidation);
            }
            layers.push(VALIDATION.as_ptr());
            extensions.push(ext::debug_utils::NAME.as_ptr());
        }
        let about = vk::ApplicationInfo::default()
            .application_name(c"nx2emu")
            .api_version(vk::API_VERSION_1_3);
        let checks = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut features =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&checks);
        let mut info = vk::InstanceCreateInfo::default()
            .application_info(&about)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions);
        if options.validation {
            info = info.push_next(&mut features);
        }
        // SAFETY: the names are texts of the program, and the layer was found above.
        let instance = match unsafe { entry.create_instance(&info, None) } {
            Err(vk::Result::ERROR_INCOMPATIBLE_DRIVER) => {
                return Err(Error::NoVulkan("no driver for a graphics card is installed".into()));
            }
            made => made.named("vkCreateInstance")?,
        };
        let mut opening = Opening { instance, debug: None, messages: Arc::default() };
        match Self::with_instance(&entry, &mut opening, options) {
            Ok((card, device, family)) => {
                // SAFETY: the family was given one queue, and `physical` is of this instance.
                let (queue, memory) = unsafe {
                    (
                        device.get_device_queue(family, 0),
                        opening.instance.get_physical_device_memory_properties(card.physical),
                    )
                };
                #[cfg(unix)]
                let outside = card.shares.map(|uuids| crate::share::Outside {
                    memory: khr::external_memory_fd::Device::new(&opening.instance, &device),
                    semaphore: khr::external_semaphore_fd::Device::new(&opening.instance, &device),
                    uuids,
                });
                #[cfg(not(unix))]
                let outside: Option<crate::share::Outside> = {
                    let _ = card.shares;
                    None
                };
                Ok(Self {
                    outside,
                    sparse: card.sparse,
                    reduces: card.reduces,
                    borders: card.borders,
                    ends: card.ends,
                    exact_textures: options.exact_textures,
                    dynamic: ext::extended_dynamic_state3::Device::new(&opening.instance, &device),
                    input: ext::vertex_input_dynamic_state::Device::new(&opening.instance, &device),
                    meshes: card.meshes.map(|limits| {
                        (ext::mesh_shader::Device::new(&opening.instance, &device), limits)
                    }),
                    host: card.host,
                    device,
                    queue,
                    family,
                    name: format!("{} ({})", card.name, card.driver.trim()),
                    memory,
                    limits: card.limits,
                    clock_bits: card.clock_bits,
                    patience: if card.kind == vk::PhysicalDeviceType::CPU {
                        SOFTWARE_LIMIT
                    } else {
                        LIMIT
                    },
                    max_buffer: card.max_buffer,
                    has_budget: card.has_budget,
                    physical: card.physical,
                    instance: opening.instance,
                    debug: opening.debug,
                    messages: opening.messages,
                    failure: OnceLock::new(),
                    making: Making::default(),
                    _entry: entry,
                })
            }
            Err(error) => {
                opening.close();
                Err(error)
            }
        }
    }

    fn with_instance(
        entry: &ash::Entry,
        opening: &mut Opening,
        options: &Options,
    ) -> Result<(Card, ash::Device, u32), Error> {
        let instance = opening.instance.clone();
        if options.validation {
            let debug = ext::debug_utils::Instance::new(entry, &instance);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION)
                .pfn_user_callback(Some(message))
                .user_data(Arc::as_ptr(&opening.messages).cast_mut().cast());
            // SAFETY: the extension is on, and `messages` outlives the instance.
            let messenger = unsafe { debug.create_debug_utils_messenger(&info, None) }
                .named("vkCreateDebugUtilsMessengerEXT")?;
            opening.debug = Some((debug, messenger));
        }
        // SAFETY: the instance is open.
        let physical = match unsafe { instance.enumerate_physical_devices() } {
            // What the loader says when there are only drivers for other cards.
            Err(vk::Result::ERROR_INITIALIZATION_FAILED) => Vec::new(),
            physical => physical.named("vkEnumeratePhysicalDevices")?,
        };
        let mut cards = physical
            .into_iter()
            .map(|physical| Card::look(&instance, physical))
            .collect::<Result<Vec<_>, _>>()?;
        cards.sort_by_key(Card::rank);
        let fits = |card: &Card| {
            card.missing.is_empty()
                && options
                    .card
                    .as_ref()
                    .is_none_or(|wanted| card.name.to_lowercase().contains(&wanted.to_lowercase()))
        };
        let Some(index) = cards.iter().position(fits) else {
            let cards = cards.into_iter().map(|card| (card.name, card.missing)).collect();
            return Err(Error::NoCard { wanted: options.card.clone(), cards });
        };
        let card = cards.swap_remove(index);
        let family = card.family.expect("a card without a queue lacks something");

        let priorities = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let budget = card.has_budget.then_some(ext::memory_budget::NAME);
        let sharing = card.shares.iter().flat_map(|_| SHARING);
        let border = card.borders.map(|_| ext::custom_border_color::NAME);
        let swizzle = card.borders.filter(|borders| borders.swizzles);
        let swizzle = swizzle.map(|_| ext::border_color_swizzle::NAME);
        let mesh = card.meshes.map(|_| ext::mesh_shader::NAME);
        let more = budget.into_iter().chain(sharing).chain(border).chain(swizzle).chain(mesh);
        let names: Vec<_> = EXTENSIONS.into_iter().chain(more).map(CStr::as_ptr).collect();
        let mut on = Features::default();
        on.v12.sampler_filter_minmax = card.reduces.into();
        let by_address = card.meshes.is_some_and(|limits| limits.host.meshes_by_address);
        on.v12.buffer_device_address = by_address.into();
        for (feature, _) in on.needed() {
            *feature = vk::TRUE;
        }
        on.robust.robust_buffer_access2 = card.ends.is_some().into();
        if card.sparse.is_some() {
            Features::sparse(&mut on.core).into_iter().for_each(|feature| *feature = vk::TRUE);
        }
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&names)
            .enabled_features(&on.core)
            .push_next(&mut on.v11)
            .push_next(&mut on.v12)
            .push_next(&mut on.v13)
            .push_next(&mut on.clip)
            .push_next(&mut on.dynamic)
            .push_next(&mut on.restart)
            .push_next(&mut on.provoking)
            .push_next(&mut on.divisor)
            .push_next(&mut on.input)
            .push_next(&mut on.robust);
        if let Some(borders) = card.borders {
            on.border.custom_border_colors = vk::TRUE;
            on.border.custom_border_color_without_format = borders.without_format.into();
            info = info.push_next(&mut on.border);
            if borders.swizzles {
                on.border_swizzle.border_color_swizzle = vk::TRUE;
                on.border_swizzle.border_color_swizzle_from_image = borders.from_image.into();
                info = info.push_next(&mut on.border_swizzle);
            }
        }
        if card.meshes.is_some() {
            on.mesh.task_shader = vk::TRUE;
            on.mesh.mesh_shader = vk::TRUE;
            info = info.push_next(&mut on.mesh);
        }
        // SAFETY: the card has the queue family, the features and the extensions, as was checked above.
        let device = unsafe { instance.create_device(card.physical, &info, None) }
            .named("vkCreateDevice")?;
        Ok((card, device, family))
    }

    /// Whether task and mesh programs read their buffers by address, so that all buffers have one.
    pub fn has_addresses(&self) -> bool {
        self.meshes.as_ref().is_some_and(|(_, limits)| limits.host.meshes_by_address)
    }

    /// Whether images of `format` can be `features` with the driver's own layout.
    pub fn supports(&self, format: vk::Format, features: vk::FormatFeatureFlags) -> bool {
        // SAFETY: `physical` is of this instance.
        unsafe { self.instance.get_physical_device_format_properties(self.physical, format) }
            .optimal_tiling_features
            .contains(features)
    }

    /// Whether an image with this format and these uses can have memory only in parts.
    pub fn can_be_sparse(&self, format: vk::Format, usage: vk::ImageUsageFlags) -> bool {
        let info = vk::PhysicalDeviceSparseImageFormatInfo2::default()
            .format(format)
            .ty(vk::ImageType::TYPE_2D)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(usage)
            .tiling(vk::ImageTiling::OPTIMAL);
        // SAFETY: `physical` is of this instance.
        let count = unsafe {
            self.instance
                .get_physical_device_sparse_image_format_properties2_len(self.physical, &info)
        };
        self.sparse.is_some() && count != 0
    }

    /// Whether vertices can be read in `format`.
    pub fn has_attribute(&self, format: vk::Format) -> bool {
        // SAFETY: `physical` is of this instance.
        unsafe { self.instance.get_physical_device_format_properties(self.physical, format) }
            .buffer_features
            .contains(vk::FormatFeatureFlags::VERTEX_BUFFER)
    }

    /// The first format for a depth target that this card has.
    pub fn depth_format(&self, number: u32) -> Option<vk::Format> {
        let needed = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
        format::depth(number).iter().copied().find(|&format| self.supports(format, needed))
    }

    /// The driver's numbers for the card's own memory.
    pub fn memory_use(&self) -> MemoryUse {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default();
        if self.has_budget {
            properties = properties.push_next(&mut budget);
        }
        // SAFETY: `physical` is of this instance, and the budget is only asked for when the extension is there.
        unsafe {
            self.instance.get_physical_device_memory_properties2(self.physical, &mut properties);
        };
        let mut out = MemoryUse::default();
        if self.has_budget {
            (out.driver, out.budget) = (Some(0), Some(0));
        }
        for (index, heap) in self.memory.memory_heaps_as_slice().iter().enumerate() {
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                out.size += heap.size;
                out.driver = out.driver.map(|sum| sum + budget.heap_usage[index]);
                out.budget = out.budget.map(|sum| sum + budget.heap_budget[index]);
            }
        }
        out
    }

    /// Notes that the card cannot be used any more, when `error` means that. The first reason stays.
    pub fn check(&self, error: &Error) {
        if matches!(error, Error::NoAnswer(..) | Error::Call(_, vk::Result::ERROR_DEVICE_LOST)) {
            let _ = self.failure.set(error.clone());
        }
    }

    /// The card cannot be used any more, whatever the reason.
    pub fn fail(&self, error: &Error) {
        // The first reason stays.
        let _ = self.failure.set(error.clone());
    }

    /// Why the card is not used any more.
    pub fn failure(&self) -> Option<&Error> {
        self.failure.get()
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        if matches!(self.failure(), Some(Error::NoAnswer(..))) {
            // The card may still be at work. To take its memory away now is not allowed, and to wait could last forever.
            // The messenger stays too, and it has the address of the messages.
            std::mem::forget(self.messages.clone());
            return;
        }
        let _one_at_a_time = OPENING.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: whoever made something with the device has destroyed it, as each holds this in an `Arc`.
        unsafe { self.device.destroy_device(None) };
        Opening {
            instance: self.instance.clone(),
            debug: self.debug.take(),
            messages: self.messages.clone(),
        }
        .close();
    }
}
