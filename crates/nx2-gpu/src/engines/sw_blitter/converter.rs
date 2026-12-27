//! `video_core/engines/sw_blitter/converter` (.h,.cpp) (upstream reference): pixels of each format of a render target to four floats and
//! back.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use ComponentType::*;
use Swizzle::*;

use crate::formats::RenderTargetFormat;

/// `Swizzle`: the place of a component among the four floats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Swizzle {
    R = 0,
    G = 1,
    B = 2,
    A = 3,
    None,
}

/// `ComponentType`. The forced ones (5 and 6) are in no format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::upper_case_acronyms)]
enum ComponentType {
    SNORM,
    UNORM,
    SINT,
    UINT,
    FLOAT,
    SRGB,
}

#[rustfmt::skip]
#[allow(clippy::excessive_precision, clippy::unreadable_literal)]
const SRGB_TO_RGB_LUT: [f32; 256] = [
    0.000000e+00, 3.035270e-04, 6.070540e-04, 9.105810e-04, 1.214108e-03, 1.517635e-03,
    1.821162e-03, 2.124689e-03, 2.428216e-03, 2.731743e-03, 3.035270e-03, 3.346536e-03,
    3.676507e-03, 4.024717e-03, 4.391442e-03, 4.776953e-03, 5.181517e-03, 5.605392e-03,
    6.048833e-03, 6.512091e-03, 6.995410e-03, 7.499032e-03, 8.023193e-03, 8.568126e-03,
    9.134059e-03, 9.721218e-03, 1.032982e-02, 1.096009e-02, 1.161224e-02, 1.228649e-02,
    1.298303e-02, 1.370208e-02, 1.444384e-02, 1.520851e-02, 1.599629e-02, 1.680738e-02,
    1.764195e-02, 1.850022e-02, 1.938236e-02, 2.028856e-02, 2.121901e-02, 2.217389e-02,
    2.315337e-02, 2.415763e-02, 2.518686e-02, 2.624122e-02, 2.732089e-02, 2.842604e-02,
    2.955684e-02, 3.071344e-02, 3.189603e-02, 3.310477e-02, 3.433981e-02, 3.560131e-02,
    3.688945e-02, 3.820437e-02, 3.954624e-02, 4.091520e-02, 4.231141e-02, 4.373503e-02,
    4.518620e-02, 4.666509e-02, 4.817183e-02, 4.970657e-02, 5.126946e-02, 5.286065e-02,
    5.448028e-02, 5.612849e-02, 5.780543e-02, 5.951124e-02, 6.124605e-02, 6.301001e-02,
    6.480327e-02, 6.662594e-02, 6.847817e-02, 7.036009e-02, 7.227185e-02, 7.421357e-02,
    7.618538e-02, 7.818742e-02, 8.021982e-02, 8.228271e-02, 8.437621e-02, 8.650046e-02,
    8.865558e-02, 9.084171e-02, 9.305897e-02, 9.530747e-02, 9.758735e-02, 9.989873e-02,
    1.022417e-01, 1.046165e-01, 1.070231e-01, 1.094617e-01, 1.119324e-01, 1.144354e-01,
    1.169707e-01, 1.195384e-01, 1.221388e-01, 1.247718e-01, 1.274377e-01, 1.301365e-01,
    1.328683e-01, 1.356333e-01, 1.384316e-01, 1.412633e-01, 1.441285e-01, 1.470273e-01,
    1.499598e-01, 1.529261e-01, 1.559265e-01, 1.589608e-01, 1.620294e-01, 1.651322e-01,
    1.682694e-01, 1.714411e-01, 1.746474e-01, 1.778884e-01, 1.811642e-01, 1.844750e-01,
    1.878208e-01, 1.912017e-01, 1.946178e-01, 1.980693e-01, 2.015563e-01, 2.050787e-01,
    2.086369e-01, 2.122308e-01, 2.158605e-01, 2.195262e-01, 2.232280e-01, 2.269659e-01,
    2.307401e-01, 2.345506e-01, 2.383976e-01, 2.422811e-01, 2.462013e-01, 2.501583e-01,
    2.541521e-01, 2.581829e-01, 2.622507e-01, 2.663556e-01, 2.704978e-01, 2.746773e-01,
    2.788943e-01, 2.831487e-01, 2.874408e-01, 2.917706e-01, 2.961383e-01, 3.005438e-01,
    3.049873e-01, 3.094689e-01, 3.139887e-01, 3.185468e-01, 3.231432e-01, 3.277781e-01,
    3.324515e-01, 3.371636e-01, 3.419144e-01, 3.467041e-01, 3.515326e-01, 3.564001e-01,
    3.613068e-01, 3.662526e-01, 3.712377e-01, 3.762621e-01, 3.813260e-01, 3.864294e-01,
    3.915725e-01, 3.967552e-01, 4.019778e-01, 4.072402e-01, 4.125426e-01, 4.178851e-01,
    4.232677e-01, 4.286905e-01, 4.341536e-01, 4.396572e-01, 4.452012e-01, 4.507858e-01,
    4.564110e-01, 4.620770e-01, 4.677838e-01, 4.735315e-01, 4.793202e-01, 4.851499e-01,
    4.910209e-01, 4.969330e-01, 5.028865e-01, 5.088813e-01, 5.149177e-01, 5.209956e-01,
    5.271151e-01, 5.332764e-01, 5.394795e-01, 5.457245e-01, 5.520114e-01, 5.583404e-01,
    5.647115e-01, 5.711249e-01, 5.775805e-01, 5.840784e-01, 5.906188e-01, 5.972018e-01,
    6.038274e-01, 6.104956e-01, 6.172066e-01, 6.239604e-01, 6.307572e-01, 6.375968e-01,
    6.444797e-01, 6.514056e-01, 6.583748e-01, 6.653873e-01, 6.724432e-01, 6.795425e-01,
    6.866853e-01, 6.938717e-01, 7.011019e-01, 7.083758e-01, 7.156935e-01, 7.230551e-01,
    7.304608e-01, 7.379104e-01, 7.454042e-01, 7.529422e-01, 7.605245e-01, 7.681512e-01,
    7.758222e-01, 7.835378e-01, 7.912979e-01, 7.991027e-01, 8.069522e-01, 8.148466e-01,
    8.227857e-01, 8.307699e-01, 8.387990e-01, 8.468732e-01, 8.549926e-01, 8.631572e-01,
    8.713671e-01, 8.796224e-01, 8.879231e-01, 8.962694e-01, 9.046612e-01, 9.130986e-01,
    9.215819e-01, 9.301109e-01, 9.386857e-01, 9.473065e-01, 9.559733e-01, 9.646863e-01,
    9.734453e-01, 9.822506e-01, 9.911021e-01, 1.000000e+00,
];

#[rustfmt::skip]
#[allow(clippy::excessive_precision, clippy::unreadable_literal)]
const RGB_TO_SRGB_LUT: [f32; 256] = [
    0.000000e+00, 4.984009e-02, 8.494473e-02, 1.107021e-01, 1.318038e-01, 1.500052e-01,
    1.661857e-01, 1.808585e-01, 1.943532e-01, 2.068957e-01, 2.186491e-01, 2.297351e-01,
    2.402475e-01, 2.502604e-01, 2.598334e-01, 2.690152e-01, 2.778465e-01, 2.863614e-01,
    2.945889e-01, 3.025538e-01, 3.102778e-01, 3.177796e-01, 3.250757e-01, 3.321809e-01,
    3.391081e-01, 3.458689e-01, 3.524737e-01, 3.589320e-01, 3.652521e-01, 3.714419e-01,
    3.775084e-01, 3.834581e-01, 3.892968e-01, 3.950301e-01, 4.006628e-01, 4.061998e-01,
    4.116451e-01, 4.170030e-01, 4.222770e-01, 4.274707e-01, 4.325873e-01, 4.376298e-01,
    4.426010e-01, 4.475037e-01, 4.523403e-01, 4.571131e-01, 4.618246e-01, 4.664766e-01,
    4.710712e-01, 4.756104e-01, 4.800958e-01, 4.845292e-01, 4.889122e-01, 4.932462e-01,
    4.975329e-01, 5.017734e-01, 5.059693e-01, 5.101216e-01, 5.142317e-01, 5.183006e-01,
    5.223295e-01, 5.263194e-01, 5.302714e-01, 5.341862e-01, 5.380651e-01, 5.419087e-01,
    5.457181e-01, 5.494938e-01, 5.532369e-01, 5.569480e-01, 5.606278e-01, 5.642771e-01,
    5.678965e-01, 5.714868e-01, 5.750484e-01, 5.785821e-01, 5.820884e-01, 5.855680e-01,
    5.890211e-01, 5.924487e-01, 5.958509e-01, 5.992285e-01, 6.025819e-01, 6.059114e-01,
    6.092176e-01, 6.125010e-01, 6.157619e-01, 6.190008e-01, 6.222180e-01, 6.254140e-01,
    6.285890e-01, 6.317436e-01, 6.348780e-01, 6.379926e-01, 6.410878e-01, 6.441637e-01,
    6.472208e-01, 6.502595e-01, 6.532799e-01, 6.562824e-01, 6.592672e-01, 6.622347e-01,
    6.651851e-01, 6.681187e-01, 6.710356e-01, 6.739363e-01, 6.768209e-01, 6.796897e-01,
    6.825429e-01, 6.853807e-01, 6.882034e-01, 6.910111e-01, 6.938041e-01, 6.965826e-01,
    6.993468e-01, 7.020969e-01, 7.048331e-01, 7.075556e-01, 7.102645e-01, 7.129600e-01,
    7.156424e-01, 7.183118e-01, 7.209683e-01, 7.236121e-01, 7.262435e-01, 7.288625e-01,
    7.314693e-01, 7.340640e-01, 7.366470e-01, 7.392181e-01, 7.417776e-01, 7.443256e-01,
    7.468624e-01, 7.493880e-01, 7.519025e-01, 7.544061e-01, 7.568989e-01, 7.593810e-01,
    7.618526e-01, 7.643137e-01, 7.667645e-01, 7.692052e-01, 7.716358e-01, 7.740564e-01,
    7.764671e-01, 7.788681e-01, 7.812595e-01, 7.836413e-01, 7.860138e-01, 7.883768e-01,
    7.907307e-01, 7.930754e-01, 7.954110e-01, 7.977377e-01, 8.000556e-01, 8.023647e-01,
    8.046651e-01, 8.069569e-01, 8.092403e-01, 8.115152e-01, 8.137818e-01, 8.160402e-01,
    8.182903e-01, 8.205324e-01, 8.227665e-01, 8.249926e-01, 8.272109e-01, 8.294214e-01,
    8.316242e-01, 8.338194e-01, 8.360070e-01, 8.381871e-01, 8.403597e-01, 8.425251e-01,
    8.446831e-01, 8.468339e-01, 8.489776e-01, 8.511142e-01, 8.532437e-01, 8.553662e-01,
    8.574819e-01, 8.595907e-01, 8.616927e-01, 8.637881e-01, 8.658767e-01, 8.679587e-01,
    8.700342e-01, 8.721032e-01, 8.741657e-01, 8.762218e-01, 8.782716e-01, 8.803151e-01,
    8.823524e-01, 8.843835e-01, 8.864085e-01, 8.884274e-01, 8.904402e-01, 8.924471e-01,
    8.944480e-01, 8.964431e-01, 8.984324e-01, 9.004158e-01, 9.023935e-01, 9.043654e-01,
    9.063318e-01, 9.082925e-01, 9.102476e-01, 9.121972e-01, 9.141413e-01, 9.160800e-01,
    9.180133e-01, 9.199412e-01, 9.218637e-01, 9.237810e-01, 9.256931e-01, 9.276000e-01,
    9.295017e-01, 9.313982e-01, 9.332896e-01, 9.351761e-01, 9.370575e-01, 9.389339e-01,
    9.408054e-01, 9.426719e-01, 9.445336e-01, 9.463905e-01, 9.482424e-01, 9.500897e-01,
    9.519322e-01, 9.537700e-01, 9.556032e-01, 9.574316e-01, 9.592555e-01, 9.610748e-01,
    9.628896e-01, 9.646998e-01, 9.665055e-01, 9.683068e-01, 9.701037e-01, 9.718961e-01,
    9.736842e-01, 9.754679e-01, 9.772474e-01, 9.790225e-01, 9.807934e-01, 9.825601e-01,
    9.843225e-01, 9.860808e-01, 9.878350e-01, 9.895850e-01, 9.913309e-01, 9.930727e-01,
    9.948106e-01, 9.965444e-01, 9.982741e-01, 1.000000e+00,
];

/// The `Traits` of each format: the type of its components, their sizes in bits, and which each is.
#[rustfmt::skip]
const fn traits(
    format: RenderTargetFormat,
) -> Option<(ComponentType, &'static [usize], &'static [Swizzle])> {
    Some(match format {
        RenderTargetFormat::R32G32B32A32_FLOAT => (FLOAT, &[32, 32, 32, 32], &[R, G, B, A]),
        RenderTargetFormat::R32G32B32A32_SINT => (SINT, &[32, 32, 32, 32], &[R, G, B, A]),
        RenderTargetFormat::R32G32B32A32_UINT => (UINT, &[32, 32, 32, 32], &[R, G, B, A]),
        RenderTargetFormat::R32G32B32X32_FLOAT => (FLOAT, &[32, 32, 32, 32], &[R, G, B, None]),
        RenderTargetFormat::R32G32B32X32_SINT => (SINT, &[32, 32, 32, 32], &[R, G, B, None]),
        RenderTargetFormat::R32G32B32X32_UINT => (UINT, &[32, 32, 32, 32], &[R, G, B, None]),
        RenderTargetFormat::R16G16B16A16_UNORM => (UNORM, &[16, 16, 16, 16], &[R, G, B, A]),
        RenderTargetFormat::R16G16B16A16_SNORM => (SNORM, &[16, 16, 16, 16], &[R, G, B, A]),
        RenderTargetFormat::R16G16B16A16_SINT => (SINT, &[16, 16, 16, 16], &[R, G, B, A]),
        RenderTargetFormat::R16G16B16A16_UINT => (UINT, &[16, 16, 16, 16], &[R, G, B, A]),
        RenderTargetFormat::R16G16B16A16_FLOAT => (FLOAT, &[16, 16, 16, 16], &[R, G, B, A]),
        RenderTargetFormat::R32G32_FLOAT => (FLOAT, &[32, 32], &[R, G]),
        RenderTargetFormat::R32G32_SINT => (SINT, &[32, 32], &[R, G]),
        RenderTargetFormat::R32G32_UINT => (UINT, &[32, 32], &[R, G]),
        RenderTargetFormat::R16G16B16X16_FLOAT => (FLOAT, &[16, 16, 16, 16], &[R, G, B, None]),
        RenderTargetFormat::A8R8G8B8_UNORM => (UNORM, &[8, 8, 8, 8], &[A, R, G, B]),
        RenderTargetFormat::A8R8G8B8_SRGB => (SRGB, &[8, 8, 8, 8], &[A, R, G, B]),
        RenderTargetFormat::A2B10G10R10_UNORM => (UNORM, &[2, 10, 10, 10], &[A, B, G, R]),
        RenderTargetFormat::A2B10G10R10_UINT => (UINT, &[2, 10, 10, 10], &[A, B, G, R]),
        RenderTargetFormat::A2R10G10B10_UNORM => (UNORM, &[2, 10, 10, 10], &[A, R, G, B]),
        RenderTargetFormat::A8B8G8R8_UNORM => (UNORM, &[8, 8, 8, 8], &[A, B, G, R]),
        RenderTargetFormat::A8B8G8R8_SRGB => (SRGB, &[8, 8, 8, 8], &[A, B, G, R]),
        RenderTargetFormat::A8B8G8R8_SNORM => (SNORM, &[8, 8, 8, 8], &[A, B, G, R]),
        RenderTargetFormat::A8B8G8R8_SINT => (SINT, &[8, 8, 8, 8], &[A, B, G, R]),
        RenderTargetFormat::A8B8G8R8_UINT => (UINT, &[8, 8, 8, 8], &[A, B, G, R]),
        RenderTargetFormat::R16G16_UNORM => (UNORM, &[16, 16], &[R, G]),
        RenderTargetFormat::R16G16_SNORM => (SNORM, &[16, 16], &[R, G]),
        RenderTargetFormat::R16G16_SINT => (SINT, &[16, 16], &[R, G]),
        RenderTargetFormat::R16G16_UINT => (UINT, &[16, 16], &[R, G]),
        RenderTargetFormat::R16G16_FLOAT => (FLOAT, &[16, 16], &[R, G]),
        RenderTargetFormat::B10G11R11_FLOAT => (FLOAT, &[10, 11, 11], &[B, G, R]),
        RenderTargetFormat::R32_SINT => (SINT, &[32], &[R]),
        RenderTargetFormat::R32_UINT => (UINT, &[32], &[R]),
        RenderTargetFormat::R32_FLOAT => (FLOAT, &[32], &[R]),
        RenderTargetFormat::X8R8G8B8_UNORM => (UNORM, &[8, 8, 8, 8], &[None, R, G, B]),
        RenderTargetFormat::X8R8G8B8_SRGB => (SRGB, &[8, 8, 8, 8], &[None, R, G, B]),
        RenderTargetFormat::R5G6B5_UNORM => (UNORM, &[5, 6, 5], &[R, G, B]),
        RenderTargetFormat::A1R5G5B5_UNORM => (UNORM, &[1, 5, 5, 5], &[A, R, G, B]),
        RenderTargetFormat::R8G8_UNORM => (UNORM, &[8, 8], &[R, G]),
        RenderTargetFormat::R8G8_SNORM => (SNORM, &[8, 8], &[R, G]),
        RenderTargetFormat::R8G8_SINT => (SINT, &[8, 8], &[R, G]),
        RenderTargetFormat::R8G8_UINT => (UINT, &[8, 8], &[R, G]),
        RenderTargetFormat::R16_UNORM => (UNORM, &[16], &[R]),
        RenderTargetFormat::R16_SNORM => (SNORM, &[16], &[R]),
        RenderTargetFormat::R16_SINT => (SINT, &[16], &[R]),
        RenderTargetFormat::R16_UINT => (UINT, &[16], &[R]),
        RenderTargetFormat::R16_FLOAT => (FLOAT, &[16], &[R]),
        RenderTargetFormat::R8_UNORM => (UNORM, &[8], &[R]),
        RenderTargetFormat::R8_SNORM => (SNORM, &[8], &[R]),
        RenderTargetFormat::R8_SINT => (SINT, &[8], &[R]),
        RenderTargetFormat::R8_UINT => (UINT, &[8], &[R]),
        RenderTargetFormat::X1R5G5B5_UNORM => (UNORM, &[1, 5, 5, 5], &[None, R, G, B]),
        RenderTargetFormat::X8B8G8R8_UNORM => (UNORM, &[8, 8, 8, 8], &[None, B, G, R]),
        RenderTargetFormat::X8B8G8R8_SRGB => (SRGB, &[8, 8, 8, 8], &[None, B, G, R]),
        _ => return Option::None,
    })
}

const COMPONENTS_PER_IR_REP: usize = 4;

#[derive(Clone, Copy, Debug)]
struct Component {
    kind: ComponentType,
    size: usize,
    swizzle: Swizzle,
    /// `bound_words`.
    word: usize,
    /// `bound_offsets`.
    offset: usize,
}

/// `ConverterImpl`, or `NullConverter` for a format that has none.
pub(super) struct Converter {
    components: Vec<Component>,
    total_bytes_per_pixel: usize,
}

const fn sign_extend(value: u32, bits: usize) -> i32 {
    let shift_amount = 32 - bits;
    ((value << shift_amount) as i32) >> shift_amount
}

impl Component {
    const fn mask(&self) -> u32 {
        (u32::MAX >> (32 - self.size)) << self.offset
    }

    /// The largest value of `bits` bits.
    const fn largest(bits: usize) -> f32 {
        ((1u64 << bits) - 1) as f32
    }

    /// `ConvertToComponent`.
    fn convert_to(&self, which_word: u32) -> f32 {
        let size = self.size;
        let value = (which_word >> self.offset) & ((1u64 << size) - 1) as u32;
        let unorm = value as f32 / Self::largest(size);
        match self.kind {
            SNORM => sign_extend(value, size) as f32 / Self::largest(size - 1),
            UNORM => unorm,
            SINT | UINT => sign_extend(value, size) as f32,
            FLOAT if size == 32 => f32::from_bits(value),
            // The mask of the mantissa is the one that the upstream reference has.
            FLOAT if size == 16 => f32::from_bits(
                ((value & 0x8000) << 16)
                    | (((value & 0x7c00) + 0x1c000) << 13)
                    | ((value & 0x8000) << 13),
            ),
            FLOAT => {
                let shift_towards = 23 - (size - 5);
                f32::from_bits((sign_extend(value, size) << shift_towards) as u32 & !(1 << 31))
            }
            SRGB if self.swizzle == A => unorm,
            SRGB => SRGB_TO_RGB_LUT[value as usize],
        }
    }

    /// `ConvertFromComponent`: the bits of a component in its word.
    fn convert_from(&self, component: f32) -> u32 {
        let size = self.size;
        let unorm = |value: f32| (value * Self::largest(size)) as u32;
        let word = match self.kind {
            SNORM => (component * Self::largest(size - 1)) as i32 as u32,
            UNORM => unorm(component),
            SINT => component as i32 as u32,
            UINT => component as u32,
            FLOAT if size == 32 => component.to_bits(),
            FLOAT if size == 16 => {
                let word = component.to_bits();
                ((word >> 16) & 0x8000)
                    | (((word & 0x7f80_0000).wrapping_sub(0x3800_0000) >> 13) & 0x7c00)
                    | ((word >> 13) & 0x03ff)
            }
            FLOAT => component.max(0.0).to_bits() >> (23 - (size - 5)),
            SRGB if self.swizzle == A => unorm(component),
            SRGB => unorm(RGB_TO_SRGB_LUT[(unorm(component) as usize).min(255)]),
        };
        (word << self.offset) & self.mask()
    }
}

impl Converter {
    /// `ConverterFactory::GetFormatConverter`.
    pub fn of(format: RenderTargetFormat) -> Self {
        let Some((kind, sizes, swizzles)) = traits(format) else {
            crate::log::error(format_args!(
                "This format {:#x} converter is not implemented",
                format.0
            ));
            return Self { components: Vec::new(), total_bytes_per_pixel: 0 };
        };
        let (mut accumulated_size, mut count) = (0, 0);
        let mut components = Vec::new();
        for (&size, &swizzle) in sizes.iter().zip(swizzles) {
            let (mut word, mut offset) = (count, accumulated_size);
            accumulated_size += size;
            if accumulated_size > 32 {
                offset = 0;
                word += 1;
                count += 1;
                accumulated_size = size;
            }
            components.push(Component { kind, size, swizzle, word, offset });
        }
        let size: usize = sizes.iter().sum();
        Self { components, total_bytes_per_pixel: size.next_power_of_two() / 8 }
    }

    /// `ConvertTo`.
    pub fn convert_to(&self, input: &[u8], output: &mut [f32]) {
        output.fill(0.0);
        if self.components.is_empty() {
            return;
        }
        let pixels = output.as_chunks_mut::<COMPONENTS_PER_IR_REP>().0;
        for (pixel, new_components) in input.chunks_exact(self.total_bytes_per_pixel).zip(pixels) {
            let mut words = [0; 4];
            bytemuck::bytes_of_mut(&mut words)[..pixel.len()].copy_from_slice(pixel);
            for component in &self.components {
                if component.swizzle != None {
                    new_components[component.swizzle as usize] =
                        component.convert_to(words[component.word]);
                }
            }
        }
    }

    /// `ConvertFrom`.
    pub fn convert_from(&self, input: &[f32], output: &mut [u8]) {
        if self.components.is_empty() {
            return output.fill(0);
        }
        let pixels = output.chunks_exact_mut(self.total_bytes_per_pixel);
        let old_pixels = input.as_chunks::<COMPONENTS_PER_IR_REP>().0;
        for (old_components, pixel) in old_pixels.iter().zip(pixels) {
            let mut words = [0u32; 4];
            for component in &self.components {
                if component.swizzle != None {
                    words[component.word] |=
                        component.convert_from(old_components[component.swizzle as usize]);
                }
            }
            pixel.copy_from_slice(&bytemuck::bytes_of(&words)[..pixel.len()]);
        }
    }
}

/// `BytesPerBlock(TryPixelFormatFromRenderTargetFormat(format))` of `video_core/surface`: `None` for a format that is not known.
pub(crate) fn bytes_per_pixel(format: RenderTargetFormat) -> Option<u32> {
    let (_, sizes, _) = traits(format)?;
    Some((sizes.iter().sum::<usize>().next_power_of_two() / 8) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn there_and_back(format: RenderTargetFormat, pixel: &[u8]) -> Vec<u8> {
        let converter = Converter::of(format);
        let mut floats = [0.0; 4];
        converter.convert_to(pixel, &mut floats);
        let mut out = vec![0; pixel.len()];
        converter.convert_from(&floats, &mut out);
        out
    }

    #[test]
    fn whole_words_come_back() {
        let pixel: Vec<u8> =
            [1.5f32, -2.0, 0.25, 8.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(there_and_back(RenderTargetFormat::R32G32B32A32_FLOAT, &pixel), pixel);
        assert_eq!(there_and_back(RenderTargetFormat::R8_UNORM, &[255]), [255]);
        assert_eq!(
            there_and_back(RenderTargetFormat::A8B8G8R8_UNORM, &[0, 255, 0, 255]),
            [0, 255, 0, 255]
        );
    }

    #[test]
    fn a_format_has_its_size() {
        assert_eq!(bytes_per_pixel(RenderTargetFormat::R5G6B5_UNORM), Some(2));
        assert_eq!(bytes_per_pixel(RenderTargetFormat::B10G11R11_FLOAT), Some(4));
        assert_eq!(bytes_per_pixel(RenderTargetFormat::R32G32B32X32_FLOAT), Some(16));
        assert_eq!(bytes_per_pixel(RenderTargetFormat(1)), Option::None);
    }
}
