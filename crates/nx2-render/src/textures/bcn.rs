//! `video_core/textures/bcn` (.h and.cpp) (upstream reference), with the part of `externals/stb/stb_dxt` (.h and.cpp) that it
//! calls.
//!
//! SPDX-FileCopyrightText: fabian "ryg" giesen
//! SPDX-License-Identifier: GPL-2.0-or-later AND MIT

use crate::common::alignment::divide_up;
use crate::textures::workers::{WaitForRequests, get_thread_workers, queue_borrowed};

/// `externals/stb/stb_dxt`: stb_dxt.h - v1.12 - DXT1/DXT5 compressor
///
/// MIT License
///
/// Copyright (c) fabian "ryg" giesen
///
/// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
/// documentation files (the "Software"), to deal in the Software without restriction, including without limitation
/// the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
/// to permit persons to whom the Software is furnished to do so, subject to the following conditions:
///
/// The above copyright notice and this permission notice shall be included in all copies or substantial portions of
/// the Software.
///
/// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
/// THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
/// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
/// CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
/// DEALINGS IN THE SOFTWARE.
mod stb_dxt {
    pub const STB_DXT_NORMAL: i32 = 0;
    pub const STB_DXT_HIGHQUAL: i32 = 2; // high quality mode, does two refinement steps instead of 1. ~30-40% slower.

    #[rustfmt::skip]
    static O_MATCH5: [[u8; 2]; 256] = [
        [0, 0], [0, 0], [0, 1], [0, 1], [1, 0], [1, 0], [1, 0], [1, 1],
        [1, 1], [1, 1], [1, 2], [0, 4], [2, 1], [2, 1], [2, 1], [2, 2],
        [2, 2], [2, 2], [2, 3], [1, 5], [3, 2], [3, 2], [4, 0], [3, 3],
        [3, 3], [3, 3], [3, 4], [3, 4], [3, 4], [3, 5], [4, 3], [4, 3],
        [5, 2], [4, 4], [4, 4], [4, 5], [4, 5], [5, 4], [5, 4], [5, 4],
        [6, 3], [5, 5], [5, 5], [5, 6], [4, 8], [6, 5], [6, 5], [6, 5],
        [6, 6], [6, 6], [6, 6], [6, 7], [5, 9], [7, 6], [7, 6], [8, 4],
        [7, 7], [7, 7], [7, 7], [7, 8], [7, 8], [7, 8], [7, 9], [8, 7],
        [8, 7], [9, 6], [8, 8], [8, 8], [8, 9], [8, 9], [9, 8], [9, 8],
        [9, 8], [10, 7], [9, 9], [9, 9], [9, 10], [8, 12], [10, 9], [10, 9],
        [10, 9], [10, 10], [10, 10], [10, 10], [10, 11], [9, 13], [11, 10], [11, 10],
        [12, 8], [11, 11], [11, 11], [11, 11], [11, 12], [11, 12], [11, 12], [11, 13],
        [12, 11], [12, 11], [13, 10], [12, 12], [12, 12], [12, 13], [12, 13], [13, 12],
        [13, 12], [13, 12], [14, 11], [13, 13], [13, 13], [13, 14], [12, 16], [14, 13],
        [14, 13], [14, 13], [14, 14], [14, 14], [14, 14], [14, 15], [13, 17], [15, 14],
        [15, 14], [16, 12], [15, 15], [15, 15], [15, 15], [15, 16], [15, 16], [15, 16],
        [15, 17], [16, 15], [16, 15], [17, 14], [16, 16], [16, 16], [16, 17], [16, 17],
        [17, 16], [17, 16], [17, 16], [18, 15], [17, 17], [17, 17], [17, 18], [16, 20],
        [18, 17], [18, 17], [18, 17], [18, 18], [18, 18], [18, 18], [18, 19], [17, 21],
        [19, 18], [19, 18], [20, 16], [19, 19], [19, 19], [19, 19], [19, 20], [19, 20],
        [19, 20], [19, 21], [20, 19], [20, 19], [21, 18], [20, 20], [20, 20], [20, 21],
        [20, 21], [21, 20], [21, 20], [21, 20], [22, 19], [21, 21], [21, 21], [21, 22],
        [20, 24], [22, 21], [22, 21], [22, 21], [22, 22], [22, 22], [22, 22], [22, 23],
        [21, 25], [23, 22], [23, 22], [24, 20], [23, 23], [23, 23], [23, 23], [23, 24],
        [23, 24], [23, 24], [23, 25], [24, 23], [24, 23], [25, 22], [24, 24], [24, 24],
        [24, 25], [24, 25], [25, 24], [25, 24], [25, 24], [26, 23], [25, 25], [25, 25],
        [25, 26], [24, 28], [26, 25], [26, 25], [26, 25], [26, 26], [26, 26], [26, 26],
        [26, 27], [25, 29], [27, 26], [27, 26], [28, 24], [27, 27], [27, 27], [27, 27],
        [27, 28], [27, 28], [27, 28], [27, 29], [28, 27], [28, 27], [29, 26], [28, 28],
        [28, 28], [28, 29], [28, 29], [29, 28], [29, 28], [29, 28], [30, 27], [29, 29],
        [29, 29], [29, 30], [29, 30], [30, 29], [30, 29], [30, 29], [30, 30], [30, 30],
        [30, 30], [30, 31], [30, 31], [31, 30], [31, 30], [31, 30], [31, 31], [31, 31],
    ];
    #[rustfmt::skip]
    static O_MATCH6: [[u8; 2]; 256] = [
        [0, 0], [0, 1], [1, 0], [1, 1], [1, 1], [1, 2], [2, 1], [2, 2],
        [2, 2], [2, 3], [3, 2], [3, 3], [3, 3], [3, 4], [4, 3], [4, 4],
        [4, 4], [4, 5], [5, 4], [5, 5], [5, 5], [5, 6], [6, 5], [6, 6],
        [6, 6], [6, 7], [7, 6], [7, 7], [7, 7], [7, 8], [8, 7], [8, 8],
        [8, 8], [8, 9], [9, 8], [9, 9], [9, 9], [9, 10], [10, 9], [10, 10],
        [10, 10], [10, 11], [11, 10], [8, 16], [11, 11], [11, 12], [12, 11], [9, 17],
        [12, 12], [12, 13], [13, 12], [11, 16], [13, 13], [13, 14], [14, 13], [12, 17],
        [14, 14], [14, 15], [15, 14], [14, 16], [15, 15], [15, 16], [16, 14], [16, 15],
        [17, 14], [16, 16], [16, 17], [17, 16], [18, 15], [17, 17], [17, 18], [18, 17],
        [20, 14], [18, 18], [18, 19], [19, 18], [21, 15], [19, 19], [19, 20], [20, 19],
        [20, 20], [20, 20], [20, 21], [21, 20], [21, 21], [21, 21], [21, 22], [22, 21],
        [22, 22], [22, 22], [22, 23], [23, 22], [23, 23], [23, 23], [23, 24], [24, 23],
        [24, 24], [24, 24], [24, 25], [25, 24], [25, 25], [25, 25], [25, 26], [26, 25],
        [26, 26], [26, 26], [26, 27], [27, 26], [24, 32], [27, 27], [27, 28], [28, 27],
        [25, 33], [28, 28], [28, 29], [29, 28], [27, 32], [29, 29], [29, 30], [30, 29],
        [28, 33], [30, 30], [30, 31], [31, 30], [30, 32], [31, 31], [31, 32], [32, 30],
        [32, 31], [33, 30], [32, 32], [32, 33], [33, 32], [34, 31], [33, 33], [33, 34],
        [34, 33], [36, 30], [34, 34], [34, 35], [35, 34], [37, 31], [35, 35], [35, 36],
        [36, 35], [36, 36], [36, 36], [36, 37], [37, 36], [37, 37], [37, 37], [37, 38],
        [38, 37], [38, 38], [38, 38], [38, 39], [39, 38], [39, 39], [39, 39], [39, 40],
        [40, 39], [40, 40], [40, 40], [40, 41], [41, 40], [41, 41], [41, 41], [41, 42],
        [42, 41], [42, 42], [42, 42], [42, 43], [43, 42], [40, 48], [43, 43], [43, 44],
        [44, 43], [41, 49], [44, 44], [44, 45], [45, 44], [43, 48], [45, 45], [45, 46],
        [46, 45], [44, 49], [46, 46], [46, 47], [47, 46], [46, 48], [47, 47], [47, 48],
        [48, 46], [48, 47], [49, 46], [48, 48], [48, 49], [49, 48], [50, 47], [49, 49],
        [49, 50], [50, 49], [52, 46], [50, 50], [50, 51], [51, 50], [53, 47], [51, 51],
        [51, 52], [52, 51], [52, 52], [52, 52], [52, 53], [53, 52], [53, 53], [53, 53],
        [53, 54], [54, 53], [54, 54], [54, 54], [54, 55], [55, 54], [55, 55], [55, 55],
        [55, 56], [56, 55], [56, 56], [56, 56], [56, 57], [57, 56], [57, 57], [57, 57],
        [57, 58], [58, 57], [58, 58], [58, 58], [58, 59], [59, 58], [59, 59], [59, 59],
        [59, 60], [60, 59], [60, 60], [60, 60], [60, 61], [61, 60], [61, 61], [61, 61],
        [61, 62], [62, 61], [62, 62], [62, 62], [62, 63], [63, 62], [63, 63], [63, 63],
    ];

    const fn mul8_bit(a: i32, b: i32) -> i32 {
        let t = a * b + 128;
        (t + (t >> 8)) >> 8
    }

    fn from16_bit(out: &mut [u8], v: u16) {
        let v = i32::from(v);
        let rv = (v & 0xf800) >> 11;
        let gv = (v & 0x07e0) >> 5;
        let bv = v & 0x001f;

        // expand to 8 bits via bit replication
        out[0] = ((rv * 33) >> 2) as u8;
        out[1] = ((gv * 65) >> 4) as u8;
        out[2] = ((bv * 33) >> 2) as u8;
        out[3] = 0;
    }

    fn as16_bit(color: &[u8]) -> u16 {
        let [r, g, b] = [color[0], color[1], color[2]].map(i32::from);
        ((mul8_bit(r, 31) << 11) + (mul8_bit(g, 63) << 5) + mul8_bit(b, 31)) as u16
    }

    /// linear interpolation at 1/3 point between a and b, using desired rounding
    /// type
    const fn lerp13(a: i32, b: i32) -> i32 {
        // without rounding bias
        (2 * a + b) / 3
    }

    /// linear interpolation at 1/2 point between a and b
    const fn lerp12(a: i32, b: i32) -> i32 {
        (a + b) / 2
    }

    /// lerp RGB color. `out`, `p1` and `p2` are offsets into `color`.
    fn lerp13_rgb(color: &mut [u8; 16], out: usize, p1: usize, p2: usize) {
        for c in 0..3 {
            color[out + c] = lerp13(i32::from(color[p1 + c]), i32::from(color[p2 + c])) as u8;
        }
    }

    fn lerp12_rgb(color: &mut [u8; 16], out: usize, p1: usize, p2: usize) {
        for c in 0..3 {
            color[out + c] = lerp12(i32::from(color[p1 + c]), i32::from(color[p2 + c])) as u8;
        }
    }

    fn eval4_colors(color: &mut [u8; 16], c0: u16, c1: u16) {
        from16_bit(&mut color[0..], c0);
        from16_bit(&mut color[4..], c1);
        lerp13_rgb(color, 8, 0, 4);
        lerp13_rgb(color, 12, 4, 0);
    }

    fn eval3_colors(color: &mut [u8; 16], c0: u16, c1: u16) {
        from16_bit(&mut color[0..], c0);
        from16_bit(&mut color[4..], c1);
        lerp12_rgb(color, 8, 0, 4);
    }

    /// The products of the block's pixels and of the palette with the direction between the first two colors.
    fn dots_and_stops(block: &[u8; 64], color: &[u8; 16]) -> ([i32; 16], [i32; 4]) {
        let dir: [i32; 3] = std::array::from_fn(|c| i32::from(color[c]) - i32::from(color[4 + c]));
        let dot = |p: &[u8]| {
            i32::from(p[0]) * dir[0] + i32::from(p[1]) * dir[1] + i32::from(p[2]) * dir[2]
        };
        (
            std::array::from_fn(|i| dot(&block[i * 4..])),
            std::array::from_fn(|i| dot(&color[i * 4..])),
        )
    }

    /// The color matching function
    fn match_colors_block(block: &[u8; 64], color: &[u8; 16]) -> u32 {
        let mut mask = 0u32;
        let (dots, stops) = dots_and_stops(block, color);

        // think of the colors as arranged on a line; project point onto that line,
        // then choose next color out of available ones. we compute the crossover
        // points for "best color in top half"/"best in bottom half" and then the same
        // inside that subinterval.
        //
        // relying on this 1d approximation isn't always optimal in terms of euclidean
        // distance, but it's very close and a lot faster.
        // http://cbloomrants.blogspot.com/2008/12/12-08-08-dxtc-summary.html

        let c0_point = stops[1] + stops[3];
        let half_point = stops[3] + stops[2];
        let c3_point = stops[2] + stops[0];

        for i in (0..16).rev() {
            let dot = dots[i] * 2;
            mask <<= 2;

            if dot < half_point {
                mask |= if dot < c0_point { 1 } else { 3 };
            } else {
                mask |= if dot < c3_point { 2 } else { 0 };
            }
        }

        mask
    }

    /// The fourth color is not set here, and its stop is not read.
    fn match_colors_alpha_block(block: &[u8; 64], color: &[u8; 16]) -> u32 {
        let mut mask = 0u32;
        let (dots, stops) = dots_and_stops(block, color);

        let c0_point = stops[1] + stops[2];
        let c2_point = stops[2] + stops[0];

        for i in (0..16).rev() {
            let dot = dots[i] * 2;
            mask <<= 2;

            if block[i * 4 + 3] == 0 {
                mask |= 3;
            } else if dot < c2_point {
                mask |= if dot < c0_point { 0 } else { 2 };
            } else {
                mask |= if dot < c0_point { 1 } else { 0 };
            }
        }

        mask
    }

    fn reorder_colors(pmax16: &mut u16, pmin16: &mut u16) {
        if *pmin16 < *pmax16 {
            std::mem::swap(pmin16, pmax16);
        }
    }

    fn finalize_colors(pmax16: &mut u16, pmin16: &mut u16, pmask: &mut u32) {
        if *pmax16 < *pmin16 {
            std::mem::swap(pmin16, pmax16);
            *pmask ^= 0x5555_5555;
        }
    }

    /// The lines from the covariance matrix to the axis, which the two functions below share. Finds the principal
    /// axis via power iter.
    fn principal_axis(cov: [i32; 6], min: [i32; 3], max: [i32; 3]) -> [i32; 3] {
        const ITER_POWER: i32 = 4;
        // convert covariance matrix to float
        let covf = cov.map(|v| v as f32 / 255.0);

        let mut vfr = (max[0] - min[0]) as f32;
        let mut vfg = (max[1] - min[1]) as f32;
        let mut vfb = (max[2] - min[2]) as f32;

        for _ in 0..ITER_POWER {
            let r = vfr * covf[0] + vfg * covf[1] + vfb * covf[2];
            let g = vfr * covf[1] + vfg * covf[3] + vfb * covf[4];
            let b = vfr * covf[2] + vfg * covf[4] + vfb * covf[5];

            vfr = r;
            vfg = g;
            vfb = b;
        }

        let mut magn = f64::from(vfr).abs();
        if f64::from(vfg).abs() > magn {
            magn = f64::from(vfg).abs();
        }
        if f64::from(vfb).abs() > magn {
            magn = f64::from(vfb).abs();
        }

        if magn < 4.0 {
            // too small, default to luminance
            // JPEG YCbCr luma coefs, scaled by 1000.
            [299, 587, 114]
        } else {
            magn = 512.0 / magn;
            [
                (f64::from(vfr) * magn) as i32,
                (f64::from(vfg) * magn) as i32,
                (f64::from(vfb) * magn) as i32,
            ]
        }
    }

    fn add_covariance(cov: &mut [i32; 6], pixel: &[u8], mu: &[i32; 3]) {
        let r = i32::from(pixel[0]) - mu[0];
        let g = i32::from(pixel[1]) - mu[1];
        let b = i32::from(pixel[2]) - mu[2];

        cov[0] += r * r;
        cov[1] += r * g;
        cov[2] += r * b;
        cov[3] += g * g;
        cov[4] += g * b;
        cov[5] += b * b;
    }

    fn axis_dot(pixel: &[u8], v: &[i32; 3]) -> i32 {
        i32::from(pixel[0]) * v[0] + i32::from(pixel[1]) * v[1] + i32::from(pixel[2]) * v[2]
    }

    /// The color optimization function. (Clever code, part 1)
    fn optimize_colors_block(block: &[u8; 64], pmax16: &mut u16, pmin16: &mut u16) {
        // determine color distribution
        let mut cov = [0i32; 6];
        let mut mu = [0i32; 3];
        let mut min = [0i32; 3];
        let mut max = [0i32; 3];

        for ch in 0..3 {
            let bp = &block[ch..];
            let mut muv = i32::from(bp[0]);
            let mut minv = muv;
            let mut maxv = muv;
            for i in (4..64).step_by(4) {
                let v = i32::from(block[ch + i]);
                muv += v;
                if v < minv {
                    minv = v;
                } else if v > maxv {
                    maxv = v;
                }
            }

            mu[ch] = (muv + 8) >> 4;
            min[ch] = minv;
            max[ch] = maxv;
        }

        // determine covariance matrix
        for i in 0..16 {
            add_covariance(&mut cov, &block[i * 4..], &mu);
        }

        let v = principal_axis(cov, min, max);

        let mut minp = 0;
        let mut maxp = 0;
        let mut mind = axis_dot(&block[0..], &v);
        let mut maxd = mind;
        // Pick colors at extreme points
        for i in 1..16 {
            let dot = axis_dot(&block[i * 4..], &v);

            if dot < mind {
                mind = dot;
                minp = i * 4;
            }

            if dot > maxd {
                maxd = dot;
                maxp = i * 4;
            }
        }

        *pmax16 = as16_bit(&block[maxp..]);
        *pmin16 = as16_bit(&block[minp..]);
        reorder_colors(pmax16, pmin16);
    }

    fn optimize_colors_alpha_block(block: &[u8; 64], pmax16: &mut u16, pmin16: &mut u16) {
        // determine color distribution
        let mut cov = [0i32; 6];
        let mut mu = [0i32; 3];
        let mut min = [0i32; 3];
        let mut max = [0i32; 3];

        for ch in 0..3 {
            let mut muv = 0;
            let mut minv = 256;
            let mut maxv = -1;
            let mut num = 0;

            for i in (0..64).step_by(4) {
                // As in C++: the alpha of the first pixel, each time.
                if block[3] == 0 {
                    continue;
                }

                let v = i32::from(block[ch + i]);
                muv += v;
                if v < minv {
                    minv = v;
                } else if v > maxv {
                    maxv = v;
                }

                num += 1;
            }

            mu[ch] = if num > 0 { (muv + 8) / num } else { 0 };
            min[ch] = minv;
            max[ch] = maxv;
        }

        // determine covariance matrix
        for i in 0..16 {
            if block[i * 4 + 3] == 0 {
                continue;
            }
            add_covariance(&mut cov, &block[i * 4..], &mu);
        }

        let v = principal_axis(cov, min, max);

        let mut minp = 0;
        let mut maxp = None;
        let mut mind = i32::MAX;
        let mut maxd = i32::MIN;

        // Pick colors at extreme points
        for i in 0..16 {
            if block[i * 4 + 3] == 0 {
                continue;
            }

            let dot = axis_dot(&block[i * 4..], &v);

            if dot < mind {
                mind = dot;
                minp = i * 4;
            }

            if dot > maxd {
                maxd = dot;
                maxp = Some(i * 4);
            }
        }

        if let Some(maxp) = maxp {
            // endpoint colors found
            *pmax16 = as16_bit(&block[maxp..]);
            *pmin16 = as16_bit(&block[minp..]);

            if *pmax16 == *pmin16 {
                // modify the endpoints to indicate presence of an alpha block
                if *pmax16 > 0 {
                    *pmax16 -= 1;
                } else {
                    *pmin16 += 1;
                }
            }

            reorder_colors(pmax16, pmin16);
        } else {
            // all alpha, no color
            *pmin16 = 0xffff;
            *pmax16 = 0;
        }
    }

    pub static MIDPOINTS5: [f32; 32] = [
        0.015686, 0.047059, 0.078431, 0.111765, 0.145098, 0.176471, 0.207843, 0.241176, 0.274510,
        0.305882, 0.337255, 0.370588, 0.403922, 0.435294, 0.466667, 0.5, 0.533333, 0.564706,
        0.596078, 0.629412, 0.662745, 0.694118, 0.725490, 0.758824, 0.792157, 0.823529, 0.854902,
        0.888235, 0.921569, 0.952941, 0.984314, 1.0,
    ];

    pub static MIDPOINTS6: [f32; 64] = [
        0.007843, 0.023529, 0.039216, 0.054902, 0.070588, 0.086275, 0.101961, 0.117647, 0.133333,
        0.149020, 0.164706, 0.180392, 0.196078, 0.211765, 0.227451, 0.245098, 0.262745, 0.278431,
        0.294118, 0.309804, 0.325490, 0.341176, 0.356863, 0.372549, 0.388235, 0.403922, 0.419608,
        0.435294, 0.450980, 0.466667, 0.482353, 0.500000, 0.517647, 0.533333, 0.549020, 0.564706,
        0.580392, 0.596078, 0.611765, 0.627451, 0.643137, 0.658824, 0.674510, 0.690196, 0.705882,
        0.721569, 0.737255, 0.754902, 0.772549, 0.788235, 0.803922, 0.819608, 0.835294, 0.850980,
        0.866667, 0.882353, 0.898039, 0.913725, 0.929412, 0.945098, 0.960784, 0.976471, 0.992157,
        1.0,
    ];

    fn saturate(x: f32) -> f32 {
        if x < 0.0 {
            0.0
        } else if x > 1.0 {
            1.0
        } else {
            x
        }
    }

    fn quantize5(x: f32) -> u16 {
        let x = saturate(x);
        let q = (x * 31.0) as u16;
        q + u16::from(x > MIDPOINTS5[usize::from(q)])
    }

    fn quantize6(x: f32) -> u16 {
        let x = saturate(x);
        let q = (x * 63.0) as u16;
        q + u16::from(x > MIDPOINTS6[usize::from(q)])
    }

    /// The best endpoint `end` for one color, from the tables above.
    fn o_match(r: usize, g: usize, b: usize, end: usize) -> u16 {
        (u16::from(O_MATCH5[r][end]) << 11)
            | (u16::from(O_MATCH6[g][end]) << 5)
            | u16::from(O_MATCH5[b][end])
    }

    /// The refinement function. (Clever code, part 2)
    /// Tries to optimize colors to suit block contents better.
    /// (By solving a least squares system via normal equations+Cramer's rule)
    fn refine_block(block: &[u8; 64], pmax16: &mut u16, pmin16: &mut u16, mask: u32) -> bool {
        const W1_TAB: [i32; 4] = [3, 0, 2, 1];
        const PRODS: [i32; 4] = [0x090000, 0x000900, 0x040102, 0x010402];
        // ^some magic to save a lot of multiplies in the accumulating loop...
        // (precomputed products of weights for least squares system, accumulated
        // inside one 32-bit register)

        let mut akku = 0i32;
        let mut cm = mask;
        let mut min16;
        let mut max16;

        let old_min = *pmin16;
        let old_max = *pmax16;

        // all pixels have the same index?
        if (mask ^ (mask << 2)) < 4 {
            // yes, linear system would be singular; solve using optimal
            // single-color match on average color
            let mut r = 8usize;
            let mut g = 8usize;
            let mut b = 8usize;
            for i in 0..16 {
                r += usize::from(block[i * 4]);
                g += usize::from(block[i * 4 + 1]);
                b += usize::from(block[i * 4 + 2]);
            }

            r >>= 4;
            g >>= 4;
            b >>= 4;

            max16 = o_match(r, g, b, 0);
            min16 = o_match(r, g, b, 1);
        } else {
            let mut at1 = [0i32; 3];
            let mut at2 = [0i32; 3];
            for i in 0..16 {
                let step = (cm & 3) as usize;
                let w1 = W1_TAB[step];

                akku += PRODS[step];
                for c in 0..3 {
                    let v = i32::from(block[i * 4 + c]);
                    at1[c] += w1 * v;
                    at2[c] += v;
                }
                cm >>= 2;
            }

            for c in 0..3 {
                at2[c] = 3 * at2[c] - at1[c];
            }

            // extract solutions and decide solvability
            let xx = akku >> 16;
            let yy = (akku >> 8) & 0xff;
            let xy = akku & 0xff;

            let f = 3.0f32 / 255.0 / (xx * yy - xy * xy) as f32;

            let max = |c: usize| (at1[c] * yy - at2[c] * xy) as f32 * f;
            max16 = quantize5(max(0)) << 11;
            max16 |= quantize6(max(1)) << 5;
            max16 |= quantize5(max(2));

            let min = |c: usize| (at2[c] * xx - at1[c] * xy) as f32 * f;
            min16 = quantize5(min(0)) << 11;
            min16 |= quantize6(min(1)) << 5;
            min16 |= quantize5(min(2));
        }

        *pmin16 = min16;
        *pmax16 = max16;
        reorder_colors(pmax16, pmin16);

        old_min != min16 || old_max != max16
    }

    /// Color block compression
    fn compress_color_block(dest: &mut [u8], block: &[u8; 64], alpha: bool, mode: i32) {
        let mut mask;
        let mut max16 = 0u16;
        let mut min16 = 0u16;
        let mut color = [0u8; 4 * 4];

        let refinecount = if (mode & STB_DXT_HIGHQUAL) != 0 { 2 } else { 1 };

        // check if block is constant
        let constant = block.chunks_exact(4).all(|pixel| pixel == &block[..4]);

        if constant && block[3] == 0 && alpha {
            // constant alpha
            mask = 0xffff_ffff;
            max16 = 0;
            min16 = 0xffff;
        } else if constant {
            // constant color
            let (r, g, b) = (usize::from(block[0]), usize::from(block[1]), usize::from(block[2]));
            mask = 0xaaaa_aaaa;
            max16 = o_match(r, g, b, 0);
            min16 = o_match(r, g, b, 1);
        } else if alpha {
            optimize_colors_alpha_block(block, &mut max16, &mut min16);
            eval3_colors(&mut color, max16, min16);
            mask = match_colors_alpha_block(block, &color);
        } else {
            // first step: PCA+map along principal axis
            optimize_colors_block(block, &mut max16, &mut min16);
            if max16 != min16 {
                eval4_colors(&mut color, max16, min16);
                mask = match_colors_block(block, &color);
            } else {
                mask = 0;
            }

            // third step: refine (multiple times if requested)
            for _ in 0..refinecount {
                let lastmask = mask;

                if refine_block(block, &mut max16, &mut min16, mask) {
                    if max16 != min16 {
                        eval4_colors(&mut color, max16, min16);
                        mask = match_colors_block(block, &color);
                    } else {
                        mask = 0;
                        break;
                    }
                }

                if mask == lastmask {
                    break;
                }
            }
        }

        // write the color block
        if !alpha {
            finalize_colors(&mut max16, &mut min16, &mut mask);
        }

        dest[0..2].copy_from_slice(&max16.to_le_bytes());
        dest[2..4].copy_from_slice(&min16.to_le_bytes());
        dest[4..8].copy_from_slice(&mask.to_le_bytes());
    }

    /// Alpha block compression (this is easy for a change)
    fn compress_alpha_block(dest: &mut [u8], src: &[u8], stride: usize) {
        // find min/max color
        let mut mn = i32::from(src[0]);
        let mut mx = mn;

        for i in 1..16 {
            let v = i32::from(src[i * stride]);
            if v < mn {
                mn = v;
            } else if v > mx {
                mx = v;
            }
        }

        // encode them
        dest[0] = mx as u8;
        dest[1] = mn as u8;
        let mut at = 2;

        // determine bias and emit color indices
        // given the choice of mx/mn, these indices are optimal:
        // http://fgiesen.wordpress.com/2009/12/15/dxt5-alpha-block-index-determination/
        let dist = mx - mn;
        let dist4 = dist * 4;
        let dist2 = dist * 2;
        let mut bias = if dist < 8 { dist - 1 } else { dist / 2 + 2 };
        bias -= mn * 7;
        let mut bits = 0;
        let mut mask = 0i32;

        for i in 0..16 {
            let mut a = i32::from(src[i * stride]) * 7 + bias;

            // select index. this is a "linear scale" lerp factor between 0 (val=min)
            // and 7 (val=max).
            let mut t = if a >= dist4 { -1 } else { 0 };
            let mut ind = t & 4;
            a -= dist4 & t;
            t = if a >= dist2 { -1 } else { 0 };
            ind += t & 2;
            a -= dist2 & t;
            ind += i32::from(a >= dist);

            // turn linear scale into DXT index (0/1 are extremal pts)
            ind = -ind & 7;
            ind ^= i32::from(2 > ind);

            // write index
            mask |= ind << bits;
            bits += 3;
            if bits >= 8 {
                dest[at] = mask as u8;
                at += 1;
                mask >>= 8;
                bits -= 8;
            }
        }
    }

    pub fn stb_compress_bc1_block(dest: &mut [u8], src: &[u8; 64], alpha: bool, mode: i32) {
        compress_color_block(dest, src, alpha, mode);
    }

    pub fn stb_compress_bc3_block(dest: &mut [u8], src: &[u8; 64], mode: i32) {
        compress_alpha_block(dest, &src[3..], 4);
        // make a new copy of the data in which alpha is opaque,
        // because code uses a fast test for color constancy
        let mut data = *src;
        for i in 0..16 {
            data[i * 4 + 3] = 255;
        }

        compress_color_block(&mut dest[8..], &data, false, mode);
    }
}

use stb_dxt::{STB_DXT_NORMAL, stb_compress_bc1_block, stb_compress_bc3_block};

/// SSE4.1 form of stb_dxt v1.12 (fabian "ryg" giesen, MIT) at STB_DXT_NORMAL quality, for full
/// blocks without BC1 transparency. The same integer and float steps in the same order, so it
/// gives the same bytes as stb_compress_bc1_block and stb_compress_bc3_block.
#[cfg(target_arch = "x86_64")]
mod fast_bc {
    use std::arch::x86_64::*;
    use std::sync::LazyLock;

    use super::stb_dxt::{MIDPOINTS5, MIDPOINTS6, STB_DXT_NORMAL, stb_compress_bc1_block};

    /// `_MM_SHUFFLE`
    const fn mm_shuffle(z: i32, y: i32, x: i32, w: i32) -> i32 {
        (z << 6) | (y << 4) | (x << 2) | w
    }

    /// Best endpoint pair for a single colour, read back from the encoder's own solid blocks.
    struct SolidColors {
        five: [[u16; 2]; 256],
        six: [[u16; 2]; 256],
    }
    static SOLID: LazyLock<SolidColors> = LazyLock::new(|| {
        let mut table = SolidColors { five: [[0; 2]; 256], six: [[0; 2]; 256] };
        for v in 0..256usize {
            let mut pixels = [v as u8; 64];
            for i in (3..64).step_by(4) {
                pixels[i] = 255;
            }
            let mut block = [0u8; 8];
            stb_compress_bc1_block(&mut block, &pixels, false, STB_DXT_NORMAL);
            let mut ends = [
                u16::from_le_bytes([block[0], block[1]]),
                u16::from_le_bytes([block[2], block[3]]),
            ];
            if block[4] == 0xFF {
                // The encoder swapped them: index 3 instead of 2
                ends.swap(0, 1);
            }
            for i in 0..2 {
                table.five[v][i] = ends[i] & 0x1F;
                table.six[v][i] = (ends[i] >> 5) & 0x3F;
            }
        }
        table
    });

    fn solid(r: u32, g: u32, b: u32, end: usize) -> u32 {
        (u32::from(SOLID.five[r as usize][end]) << 11)
            | (u32::from(SOLID.six[g as usize][end]) << 5)
            | u32::from(SOLID.five[b as usize][end])
    }

    #[target_feature(enable = "sse4.1")]
    fn horizontal_min(mut v: __m128i) -> i32 {
        v = _mm_min_epi32(v, _mm_shuffle_epi32::<{ mm_shuffle(1, 0, 3, 2) }>(v));
        v = _mm_min_epi32(v, _mm_shuffle_epi32::<{ mm_shuffle(2, 3, 0, 1) }>(v));
        _mm_cvtsi128_si32(v)
    }

    /// The four 32-bit lanes.
    #[target_feature(enable = "sse4.1")]
    fn lanes(v: __m128i) -> [i32; 4] {
        let mut out = [0; 4];
        // SAFETY: `out` has 16 bytes.
        unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), v) };
        out
    }

    struct Block {
        rows: [__m128i; 4],   // R G B A bytes
        wide: [__m128i; 8],   // The same as 16-bit values, two pixels each
        planes: [__m128i; 3], // R, G and B bytes
        sums: [i32; 3],
    }

    impl Block {
        /// r * x + g * y + b * z for each row of pixels
        #[target_feature(enable = "sse4.1")]
        fn dots(&self, x: i32, y: i32, z: i32) -> [__m128i; 4] {
            let axis = _mm_set1_epi64x(
                (u64::from(x as u16) | (u64::from(y as u16) << 16) | (u64::from(z as u16) << 32))
                    as i64,
            );
            let mut out = [_mm_setzero_si128(); 4];
            for i in 0..4 {
                out[i] = _mm_hadd_epi32(
                    _mm_madd_epi16(self.wide[i * 2], axis),
                    _mm_madd_epi16(self.wide[i * 2 + 1], axis),
                );
            }
            out
        }
    }

    /// 16 palette indices as bytes. The endpoints must differ.
    #[target_feature(enable = "sse4.1")]
    fn match_(block: &Block, max16: u32, min16: u32) -> __m128i {
        let mut color = [[0i32; 3]; 4];
        let expand = |v: u32| {
            [
                (((v >> 11) * 33) >> 2) as i32,
                ((((v >> 5) & 0x3F) * 65) >> 4) as i32,
                (((v & 0x1F) * 33) >> 2) as i32,
            ]
        };
        color[0] = expand(max16);
        color[1] = expand(min16);
        let mut dir = [0i32; 3];
        let mut stops = [0i32; 4];
        for c in 0..3 {
            color[2][c] = (2 * color[0][c] + color[1][c]) / 3;
            color[3][c] = (2 * color[1][c] + color[0][c]) / 3;
            dir[c] = color[0][c] - color[1][c];
            for i in 0..4 {
                stops[i] += color[i][c] * dir[c];
            }
        }
        let c0_point = _mm_set1_epi32(stops[1] + stops[3]);
        let half_point = _mm_set1_epi32(stops[3] + stops[2]);
        let c3_point = _mm_set1_epi32(stops[2] + stops[0]);
        let dots = block.dots(dir[0], dir[1], dir[2]);
        let mut index = [_mm_setzero_si128(); 4];
        for i in 0..4 {
            let dot = _mm_slli_epi32::<1>(dots[i]);
            let low_half = _mm_cmplt_epi32(dot, half_point);
            // Lower half: 1 or 3. Upper half: 2 or 0.
            let high_bit = _mm_blendv_epi8(
                _mm_cmplt_epi32(dot, c3_point),
                _mm_andnot_si128(_mm_cmplt_epi32(dot, c0_point), low_half),
                low_half,
            );
            index[i] = _mm_or_si128(
                _mm_srli_epi32::<31>(low_half),
                _mm_slli_epi32::<1>(_mm_srli_epi32::<31>(high_bit)),
            );
        }
        _mm_packus_epi16(_mm_packs_epi32(index[0], index[1]), _mm_packs_epi32(index[2], index[3]))
    }

    #[target_feature(enable = "sse4.1")]
    fn pack_indices(mut index: __m128i) -> u32 {
        index = _mm_maddubs_epi16(index, _mm_set1_epi16(0x0401));
        index = _mm_madd_epi16(index, _mm_set1_epi32(0x0010_0001));
        index = _mm_packs_epi32(index, index);
        _mm_cvtsi128_si32(_mm_packus_epi16(index, index)) as u32
    }

    /// First colours: the pixels furthest apart along the principal axis. Returns the larger and the smaller one.
    #[target_feature(enable = "sse4.1")]
    fn endpoints(block: &Block, low: __m128i, high: __m128i) -> (u32, u32) {
        let zero = _mm_setzero_si128();
        let mut lo = [zero; 3];
        let mut hi = [zero; 3];
        for c in 0..3 {
            let mean = _mm_set1_epi16(((block.sums[c] + 8) >> 4) as i16);
            lo[c] = _mm_sub_epi16(_mm_unpacklo_epi8(block.planes[c], zero), mean);
            hi[c] = _mm_sub_epi16(_mm_unpackhi_epi8(block.planes[c], zero), mean);
        }
        let product = |a: usize, b: usize| {
            _mm_add_epi32(_mm_madd_epi16(lo[a], lo[b]), _mm_madd_epi16(hi[a], hi[b]))
        };
        let rg = product(0, 1);
        let rb = product(0, 2);
        let gb = product(1, 2);
        let scale = _mm_set1_ps(255.0);
        // Columns of the symmetric covariance matrix. The last lane is not used.
        let column = |a: __m128i, b: __m128i, c: __m128i| {
            _mm_div_ps(
                _mm_cvtepi32_ps(_mm_hadd_epi32(_mm_hadd_epi32(a, b), _mm_hadd_epi32(c, c))),
                scale,
            )
        };
        let cov_r = column(product(0, 0), rg, rb);
        let cov_g = column(rg, product(1, 1), gb);
        let cov_b = column(rb, gb, product(2, 2));
        let mut axis =
            _mm_cvtepi32_ps(_mm_sub_epi32(_mm_cvtepu8_epi32(high), _mm_cvtepu8_epi32(low)));
        for _ in 0..4 {
            let r = _mm_mul_ps(_mm_shuffle_ps::<{ mm_shuffle(0, 0, 0, 0) }>(axis, axis), cov_r);
            let g = _mm_mul_ps(_mm_shuffle_ps::<{ mm_shuffle(1, 1, 1, 1) }>(axis, axis), cov_g);
            let b = _mm_mul_ps(_mm_shuffle_ps::<{ mm_shuffle(2, 2, 2, 2) }>(axis, axis), cov_b);
            axis = _mm_add_ps(_mm_add_ps(r, g), b);
        }
        let mut v = [0f32; 4];
        // SAFETY: `v` has 16 bytes.
        unsafe { _mm_storeu_ps(v.as_mut_ptr(), axis) };
        let mut magnitude = f64::from(v[0].abs());
        magnitude = magnitude.max(f64::from(v[1].abs()));
        magnitude = magnitude.max(f64::from(v[2].abs()));
        let mut x = 299; // Nearly flat: use luminance
        let mut y = 587;
        let mut z = 114;
        if !(magnitude < 4.0) {
            magnitude = 512.0 / magnitude;
            x = (f64::from(v[0]) * magnitude) as i32;
            y = (f64::from(v[1]) * magnitude) as i32;
            z = (f64::from(v[2]) * magnitude) as i32;
        }
        let dots = block.dots(x, y, z);
        // The first pixel wins a tie.
        let find = |value: __m128i| {
            let a =
                _mm_packs_epi32(_mm_cmpeq_epi32(dots[0], value), _mm_cmpeq_epi32(dots[1], value));
            let b =
                _mm_packs_epi32(_mm_cmpeq_epi32(dots[2], value), _mm_cmpeq_epi32(dots[3], value));
            (_mm_movemask_epi8(_mm_packs_epi16(a, b)) as u32).trailing_zeros() as usize
        };
        let smallest = horizontal_min(_mm_min_epi32(
            _mm_min_epi32(dots[0], dots[1]),
            _mm_min_epi32(dots[2], dots[3]),
        ));
        let top = _mm_max_epi32(_mm_max_epi32(dots[0], dots[1]), _mm_max_epi32(dots[2], dots[3]));
        let largest = -horizontal_min(_mm_sub_epi32(zero, top));
        let pack = |i: usize| {
            let pixel = lanes(block.rows[i / 4])[i % 4] as u32;
            let scaled = |a: u32, b: u32| {
                let t = a * b + 128;
                (t + (t >> 8)) >> 8
            };
            (scaled(pixel & 0xFF, 31) << 11)
                + (scaled((pixel >> 8) & 0xFF, 63) << 5)
                + scaled((pixel >> 16) & 0xFF, 31)
        };
        let mut max16 = pack(find(_mm_set1_epi32(largest)));
        let mut min16 = pack(find(_mm_set1_epi32(smallest)));
        if min16 < max16 {
            std::mem::swap(&mut min16, &mut max16);
        }
        (max16, min16)
    }

    /// Least squares fit of both colours to the chosen indices. Returns whether they changed.
    #[target_feature(enable = "sse4.1")]
    fn refine(block: &Block, index: __m128i, max16: &mut u32, min16: &mut u32) -> bool {
        let old_max = *max16;
        let old_min = *min16;
        if _mm_movemask_epi8(_mm_cmpeq_epi8(index, _mm_shuffle_epi8(index, _mm_setzero_si128())))
            == 0xFFFF
        {
            let mean = block.sums.map(|sum| ((sum + 8) as u32) >> 4);
            *max16 = solid(mean[0], mean[1], mean[2], 0);
            *min16 = solid(mean[0], mean[1], mean[2], 1);
        } else {
            let ones = _mm_set1_epi16(1);
            // Thirds of the first colour: 3, 0, 2, 1
            let weight = _mm_shuffle_epi8(
                _mm_setr_epi8(3, 0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                index,
            );
            let weighted = |v: __m128i| _mm_madd_epi16(_mm_maddubs_epi16(v, weight), ones);
            let sums = lanes(_mm_hadd_epi32(
                _mm_hadd_epi32(weighted(block.planes[0]), weighted(block.planes[1])),
                _mm_hadd_epi32(weighted(block.planes[2]), weighted(weight)),
            ));
            let total = _mm_sad_epu8(weight, _mm_setzero_si128());
            let w = _mm_cvtsi128_si32(total) + _mm_extract_epi16::<4>(total);
            let xx = sums[3];
            let xy = 3 * w - xx;
            let yy = 144 - 6 * w + xx;
            let f = 3.0f32 / 255.0 / (xx * yy - xy * xy) as f32;
            let quantize = |x: f32, steps: i32, midpoints: &[f32]| {
                let x = if x < 0.0 {
                    0.0
                } else if x > 1.0 {
                    1.0
                } else {
                    x
                };
                let q = (x * steps as f32) as i32 as u32;
                q + u32::from(x > midpoints[q as usize])
            };
            *max16 = 0;
            *min16 = 0;
            for c in 0..3 {
                let at1 = sums[c];
                let at2 = 3 * block.sums[c] - at1;
                let a = (at1 * yy - at2 * xy) as f32 * f;
                let b = (at2 * xx - at1 * xy) as f32 * f;
                if c == 1 {
                    *max16 |= quantize(a, 63, &MIDPOINTS6) << 5;
                    *min16 |= quantize(b, 63, &MIDPOINTS6) << 5;
                } else {
                    let shift = if c == 0 { 11 } else { 0 };
                    *max16 |= quantize(a, 31, &MIDPOINTS5) << shift;
                    *min16 |= quantize(b, 31, &MIDPOINTS5) << shift;
                }
            }
        }
        let changed = old_min != *min16 || old_max != *max16;
        if *min16 < *max16 {
            std::mem::swap(min16, max16);
        }
        changed
    }

    #[target_feature(enable = "sse4.1")]
    fn compress_color(dest: &mut [u8], rows: &[__m128i; 4], low: __m128i, high: __m128i) {
        let mut max16;
        let mut min16;
        let mut mask;
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(low, high)) & 7) == 7 {
            let color = _mm_cvtsi128_si32(low) as u32;
            max16 = solid(color & 0xFF, (color >> 8) & 0xFF, (color >> 16) & 0xFF, 0);
            min16 = solid(color & 0xFF, (color >> 8) & 0xFF, (color >> 16) & 0xFF, 1);
            mask = 0xAAAA_AAAA;
        } else {
            let zero = _mm_setzero_si128();
            let mut block = Block { rows: *rows, wide: [zero; 8], planes: [zero; 3], sums: [0; 3] };
            let split = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
            let mut planar = [zero; 4];
            for i in 0..4 {
                block.wide[i * 2] = _mm_unpacklo_epi8(rows[i], zero);
                block.wide[i * 2 + 1] = _mm_unpackhi_epi8(rows[i], zero);
                planar[i] = _mm_shuffle_epi8(rows[i], split);
            }
            let rg0 = _mm_unpacklo_epi32(planar[0], planar[1]);
            let rg1 = _mm_unpacklo_epi32(planar[2], planar[3]);
            block.planes[0] = _mm_unpacklo_epi64(rg0, rg1);
            block.planes[1] = _mm_unpackhi_epi64(rg0, rg1);
            block.planes[2] = _mm_unpacklo_epi64(
                _mm_unpackhi_epi32(planar[0], planar[1]),
                _mm_unpackhi_epi32(planar[2], planar[3]),
            );
            for c in 0..3 {
                let sum = _mm_sad_epu8(block.planes[c], zero);
                block.sums[c] = _mm_cvtsi128_si32(sum) + _mm_extract_epi16::<4>(sum);
            }
            (max16, min16) = endpoints(&block, low, high);
            let mut index = if max16 != min16 { match_(&block, max16, min16) } else { zero };
            if refine(&block, index, &mut max16, &mut min16) {
                index = if max16 != min16 { match_(&block, max16, min16) } else { zero };
            }
            mask = pack_indices(index);
        }
        if max16 < min16 {
            std::mem::swap(&mut max16, &mut min16);
            mask ^= 0x5555_5555;
        }
        let ends = max16 | (min16 << 16);
        dest[..4].copy_from_slice(&ends.to_le_bytes());
        dest[4..8].copy_from_slice(&mask.to_le_bytes());
    }

    #[target_feature(enable = "sse4.1")]
    fn compress_alpha(dest: &mut [u8], rows: &[__m128i; 4], smallest: u32, largest: u32) {
        let mn = smallest as i32;
        let mx = largest as i32;
        let dist = mx - mn;
        let bias = (if dist < 8 { dist - 1 } else { dist / 2 + 2 }) - mn * 7;
        let lo = _mm_packs_epi32(_mm_srli_epi32::<24>(rows[0]), _mm_srli_epi32::<24>(rows[1]));
        let hi = _mm_packs_epi32(_mm_srli_epi32::<24>(rows[2]), _mm_srli_epi32::<24>(rows[3]));
        let indices = |alpha: __m128i| {
            let set = |v: i32| _mm_set1_epi16(v as i16);
            let mut a = _mm_add_epi16(_mm_mullo_epi16(alpha, set(7)), set(bias));
            // Linear position 0 to 7 between the smallest and largest value
            let t4 = _mm_cmpgt_epi16(a, set(dist * 4 - 1));
            a = _mm_sub_epi16(a, _mm_and_si128(t4, set(dist * 4)));
            let t2 = _mm_cmpgt_epi16(a, set(dist * 2 - 1));
            a = _mm_sub_epi16(a, _mm_and_si128(t2, set(dist * 2)));
            let t1 = _mm_cmpgt_epi16(a, set(dist - 1));
            let negative = _mm_add_epi16(
                _mm_add_epi16(_mm_and_si128(t4, set(-4)), _mm_and_si128(t2, set(-2))),
                t1,
            );
            let index = _mm_and_si128(negative, set(7));
            _mm_xor_si128(index, _mm_srli_epi16::<15>(_mm_cmplt_epi16(index, set(2))))
        };
        let mut packed = _mm_packus_epi16(indices(lo), indices(hi));
        packed = _mm_maddubs_epi16(packed, _mm_set1_epi16(0x0801)); // 6 bits per pair
        packed = _mm_madd_epi16(packed, _mm_set1_epi32(0x0040_0001)); // 12 bits per row
        let row = lanes(packed).map(|row| u64::from(row as u32));
        let bits = u64::from(largest)
            | (u64::from(smallest) << 8)
            | (row[0] << 16)
            | (row[1] << 28)
            | (row[2] << 40)
            | (row[3] << 52);
        dest[..8].copy_from_slice(&bits.to_le_bytes());
    }

    /// pitch is in bytes. Returns false for a BC1 block with transparent pixels.
    #[target_feature(enable = "sse4.1")]
    pub fn compress<const BC1: bool>(dest: &mut [u8], src: &[u8], pitch: usize) -> bool {
        let mut rows = [_mm_setzero_si128(); 4];
        for i in 0..4 {
            let row = &src[i * pitch..i * pitch + 16];
            // SAFETY: `row` has 16 bytes.
            rows[i] = unsafe { _mm_loadu_si128(row.as_ptr().cast()) };
        }
        let mut low = _mm_min_epu8(_mm_min_epu8(rows[0], rows[1]), _mm_min_epu8(rows[2], rows[3]));
        let mut high = _mm_max_epu8(_mm_max_epu8(rows[0], rows[1]), _mm_max_epu8(rows[2], rows[3]));
        low = _mm_min_epu8(low, _mm_shuffle_epi32::<{ mm_shuffle(1, 0, 3, 2) }>(low));
        low = _mm_min_epu8(low, _mm_shuffle_epi32::<{ mm_shuffle(2, 3, 0, 1) }>(low));
        high = _mm_max_epu8(high, _mm_shuffle_epi32::<{ mm_shuffle(1, 0, 3, 2) }>(high));
        high = _mm_max_epu8(high, _mm_shuffle_epi32::<{ mm_shuffle(2, 3, 0, 1) }>(high));
        let smallest = _mm_cvtsi128_si32(low) as u32 >> 24;
        if BC1 {
            if smallest < 128 {
                return false;
            }
            compress_color(dest, &rows, low, high);
        } else {
            compress_alpha(dest, &rows, smallest, _mm_cvtsi128_si32(high) as u32 >> 24);
            compress_color(&mut dest[8..], &rows, low, high);
        }
        true
    }
}

type BCNCompressor = fn(block_output: &mut [u8], block_input: &[u8; 64], any_alpha: bool);

fn compress_bcn<const BYTES_PER_BLOCK: usize, const THRESHOLD_ALPHA: bool>(
    data: &[u8],
    width: u32,
    height: u32,
    depth: u32,
    output: &mut [u8],
    f: BCNCompressor,
) {
    const ALPHA_THRESHOLD: u8 = 128;
    const BYTES_PER_PX: usize = 4;
    let bytes_per_row = BYTES_PER_BLOCK * divide_up(width, 4) as usize;
    let bytes_per_plane = bytes_per_row * divide_up(height, 4) as usize;
    let (width, height, depth) = (width as usize, height as usize, depth as usize);
    let plane_dim = width * height;
    if plane_dim == 0 || depth == 0 {
        return;
    }
    // A short span ends here and not on a worker.
    let data = &data[..plane_dim * depth * BYTES_PER_PX];
    let output = &mut output[..bytes_per_plane * depth];

    let workers = get_thread_workers();

    for (z, plane) in output.chunks_exact_mut(bytes_per_plane).enumerate() {
        // Also when queueing a row panics: the rows already queued use the caller's buffers.
        let _wait = WaitForRequests(workers);
        for (row, row_output) in plane.chunks_exact_mut(bytes_per_row).enumerate() {
            let y = row * 4;
            let compress_row = move || {
                for x in (0..width).step_by(4) {
                    let block_output =
                        &mut row_output[(x / 4) * BYTES_PER_BLOCK..][..BYTES_PER_BLOCK];
                    #[cfg(target_arch = "x86_64")]
                    if width - x >= 4 && height - y >= 4 && is_x86_feature_detected!("sse4.1") {
                        let coord = (z * plane_dim + y * width + x) * BYTES_PER_PX;
                        // SAFETY: the CPU has SSE4.1.
                        if unsafe {
                            fast_bc::compress::<THRESHOLD_ALPHA>(
                                block_output,
                                &data[coord..],
                                width * BYTES_PER_PX,
                            )
                        } {
                            continue;
                        }
                    }
                    // Gather 4x4 block of RGBA texels
                    let mut input_colors = [0u8; 4 * 4 * 4];
                    let mut any_alpha = false;

                    for j in 0..4 {
                        for i in 0..4 {
                            if (x + i < width) && (y + j < height) {
                                let coord =
                                    (z * plane_dim + (y + j) * width + (x + i)) * BYTES_PER_PX;
                                let color = &mut input_colors[(j * 4 + i) * BYTES_PER_PX..][..4];
                                if THRESHOLD_ALPHA {
                                    if data[coord + 3] >= ALPHA_THRESHOLD {
                                        color[..3].copy_from_slice(&data[coord..coord + 3]);
                                        color[3] = 255;
                                    } else {
                                        any_alpha = true;
                                    }
                                } else {
                                    color.copy_from_slice(&data[coord..coord + BYTES_PER_PX]);
                                }
                            }
                        }
                    }

                    f(block_output, &input_colors, any_alpha);
                }
            };
            // SAFETY: `_wait` waits for the rows while `data` and `output` are borrowed here.
            unsafe { queue_borrowed(workers, compress_row) };
        }
    }
}

pub fn compress_bc1(data: &[u8], width: u32, height: u32, depth: u32, output: &mut [u8]) {
    compress_bcn::<8, true>(
        data,
        width,
        height,
        depth,
        output,
        |block_output, block_input, any_alpha| {
            stb_compress_bc1_block(block_output, block_input, any_alpha, STB_DXT_NORMAL);
        },
    );
}

pub fn compress_bc3(data: &[u8], width: u32, height: u32, depth: u32, output: &mut [u8]) {
    compress_bcn::<16, false>(
        data,
        width,
        height,
        depth,
        output,
        |block_output, block_input, _any_alpha| {
            stb_compress_bc3_block(block_output, block_input, STB_DXT_NORMAL);
        },
    );
}
