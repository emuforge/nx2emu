//! `video_core/host_shaders` (upstream reference): the shaders that `blit_image` and `vk_compute_pass` use. The GLSL sources beside this
//! file are the reference, unchanged, each with its own license header.
//!
//! `build.sh` compiles them to the `.spv` files that are included here, with glslangValidator and the flags (upstream reference)'s
//! `CMakeLists.txt`: `-V -DUseUniformBlock=1 --target-env spirv1.3`. It has to be run before the crate is built, and again after
//! a source has changed. `build.sh --check` compares the files with what the sources give.

/// The little-endian words of a SPIR-V file.
const fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    let mut words = [0; N];
    let mut index = 0;
    while index < N {
        words[index] = u32::from_le_bytes([
            bytes[index * 4],
            bytes[index * 4 + 1],
            bytes[index * 4 + 2],
            bytes[index * 4 + 3],
        ]);
        index += 1;
    }
    words
}

macro_rules! shaders {
    ($($name:ident = $file:literal;)*) => {
        $(pub static $name: &[u32] = {
            const BYTES: &[u8] = include_bytes!($file);
            static WORDS: [u32; BYTES.len() / 4] = words(BYTES);
            &WORDS
        };)*
    };
}

shaders! {
    ASTC_BC_COMP_SPV = "astc_bc.comp.spv";
    ASTC_DECODER_COMP_SPV = "astc_decoder.comp.spv";
    BC_ENCODER_COMP_SPV = "bc_encoder.comp.spv";
    BLIT_COLOR_FLOAT_FRAG_SPV = "blit_color_float.frag.spv";
    BLIT_COLOR_MSAA_FRAG_SPV = "blit_color_msaa.frag.spv";
    BLIT_COLOR_SRGB_TO_LINEAR_FRAG_SPV = "blit_color_srgb_to_linear.frag.spv";
    BLIT_DEPTH_FRAG_SPV = "blit_depth.frag.spv";
    BLIT_DEPTH_MSAA_FRAG_SPV = "blit_depth_msaa.frag.spv";
    BLIT_DEPTH_STENCIL_MSAA_FRAG_SPV = "blit_depth_stencil_msaa.frag.spv";
    BLOCK_LINEAR_UNSWIZZLE_2D_COMP_SPV = "block_linear_unswizzle_2d.comp.spv";
    BLOCK_LINEAR_UNSWIZZLE_3D_BCN_COMP_SPV = "block_linear_unswizzle_3d_bcn.comp.spv";
    CONVERT_ABGR8_TO_D24S8_FRAG_SPV = "convert_abgr8_to_d24s8.frag.spv";
    CONVERT_ABGR8_TO_D32F_FRAG_SPV = "convert_abgr8_to_d32f.frag.spv";
    CONVERT_ABGR8_TO_X8D24_FRAG_SPV = "convert_abgr8_to_x8d24.frag.spv";
    CONVERT_D24S8_TO_ABGR8_FRAG_SPV = "convert_d24s8_to_abgr8.frag.spv";
    CONVERT_D32F_TO_ABGR8_FRAG_SPV = "convert_d32f_to_abgr8.frag.spv";
    CONVERT_DEPTH_TO_FLOAT_FRAG_SPV = "convert_depth_to_float.frag.spv";
    CONVERT_FLOAT_TO_DEPTH_FRAG_SPV = "convert_float_to_depth.frag.spv";
    CONVERT_MSAA_TO_NON_MSAA_FRAG_SPV = "convert_msaa_to_non_msaa.frag.spv";
    CONVERT_MSAA_TO_NON_MSAA_DEPTH_FRAG_SPV = "convert_msaa_to_non_msaa_depth.frag.spv";
    CONVERT_MSAA_TO_NON_MSAA_DEPTH_STENCIL_FRAG_SPV = "convert_msaa_to_non_msaa_depth_stencil.frag.spv";
    CONVERT_MSAA_TO_NON_MSAA_SINT_FRAG_SPV = "convert_msaa_to_non_msaa_sint.frag.spv";
    CONVERT_MSAA_TO_NON_MSAA_UINT_FRAG_SPV = "convert_msaa_to_non_msaa_uint.frag.spv";
    CONVERT_NON_MSAA_TO_MSAA_FRAG_SPV = "convert_non_msaa_to_msaa.frag.spv";
    CONVERT_NON_MSAA_TO_MSAA_DEPTH_FRAG_SPV = "convert_non_msaa_to_msaa_depth.frag.spv";
    CONVERT_NON_MSAA_TO_MSAA_DEPTH_STENCIL_FRAG_SPV = "convert_non_msaa_to_msaa_depth_stencil.frag.spv";
    CONVERT_NON_MSAA_TO_MSAA_SINT_FRAG_SPV = "convert_non_msaa_to_msaa_sint.frag.spv";
    CONVERT_NON_MSAA_TO_MSAA_UINT_FRAG_SPV = "convert_non_msaa_to_msaa_uint.frag.spv";
    CONVERT_S8D24_TO_ABGR8_FRAG_SPV = "convert_s8d24_to_abgr8.frag.spv";
    CONVERT_X8D24_TO_ABGR8_FRAG_SPV = "convert_x8d24_to_abgr8.frag.spv";
    FULL_SCREEN_TRIANGLE_VERT_SPV = "full_screen_triangle.vert.spv";
    QUERIES_PREFIX_SCAN_SUM_COMP_SPV = "queries_prefix_scan_sum.comp.spv";
    QUERIES_PREFIX_SCAN_SUM_NOSUBGROUPS_COMP_SPV = "queries_prefix_scan_sum_nosubgroups.comp.spv";
    RESOLVE_CONDITIONAL_RENDER_COMP_SPV = "resolve_conditional_render.comp.spv";
    VULKAN_BLIT_DEPTH_STENCIL_FRAG_SPV = "vulkan_blit_depth_stencil.frag.spv";
    VULKAN_BLOCK_LINEAR_SWIZZLE_2D_COMP_SPV = "vulkan_block_linear_swizzle_2d.comp.spv";
    VULKAN_COLOR_CLEAR_FRAG_SPV = "vulkan_color_clear.frag.spv";
    VULKAN_COLOR_CLEAR_VERT_SPV = "vulkan_color_clear.vert.spv";
    VULKAN_DEPTH_STENCIL_PACK_COMP_SPV = "vulkan_depth_stencil_pack.comp.spv";
    VULKAN_DEPTHSTENCIL_CLEAR_FRAG_SPV = "vulkan_depthstencil_clear.frag.spv";
    VULKAN_QUAD_INDEXED_COMP_SPV = "vulkan_quad_indexed.comp.spv";
    VULKAN_UINT8_COMP_SPV = "vulkan_uint8.comp.spv";
    VULKAN_VERTEX_REPACK_COMP_SPV = "vulkan_vertex_repack.comp.spv";
}
