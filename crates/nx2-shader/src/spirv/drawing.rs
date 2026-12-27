//! What the state adds to a vertex or a pixel program, before it and behind it. after the reference.

use super::{Id, Writer, op};
use crate::ir::{Between, Op, Output};
use crate::{Comparison, Stage};

/// The position's w, and in a pixel program 1/w.
const W: u8 = 31;
/// The alpha of the first colour.
const ALPHA: (u32, u32) = (2, 3);

impl Writer<'_> {
    /// Outputs that are there whether the program writes them or not. What is in them at first is their value then.
    pub(super) fn declare_outputs(&mut self) {
        let used = self.used;
        if self.stage == Stage::Vertex
            && let Some(size) = self.kinds.point_size
        {
            let (variable, float) = self.output(Output::Attribute(27));
            if self.host.rescaling.is_some() {
                let bits = self.number(size);
                let bits = self.rescaled_point_size(bits);
                let val = self.emit(op::Bitcast, float, &[bits]);
                self.plain(op::Store, &[variable, val]);
            }
        }
        if self.kinds.has_two_sources {
            for place in 0..8 {
                self.output(Output::Color(place));
            }
        }
        self.used = used;
    }

    pub(super) fn has_drawing_epilogue(&self) -> bool {
        self.kinds.times_w != 0
            || self.kinds.alpha_test.is_some()
            || (self.stage == Stage::Vertex && self.kinds.converts_depth && !self.host.native_ndc)
    }

    pub(super) fn drawing_epilogue(&mut self) {
        self.convert_vertex_depth();
        self.scale_outputs();
        self.test_alpha();
    }

    /// `ConvertDepthMode`: converts OpenGL `[-1, 1]` NDC `Position.z` to Vulkan `[0, 1]` via
    /// `(z + w) * 0.5` when `VK_EXT_depth_clip_control` is unavailable.
    fn convert_vertex_depth(&mut self) {
        if self.stage != Stage::Vertex || !self.kinds.converts_depth || self.host.native_ndc {
            return;
        }
        let float = self.float();
        let (z_ptr, _) = self.output(Output::Attribute(30));
        let (w_ptr, _) = self.output(Output::Attribute(31));
        let z = self.emit(op::Load, float, &[z_ptr]);
        let w = self.emit(op::Load, float, &[w_ptr]);
        let half = self.float_constant(0.5);
        let sum = self.emit(op::FAdd, float, &[z, w]);
        let depth = self.emit(op::FMul, float, &[sum, half]);
        self.plain(op::Store, &[z_ptr, depth]);
    }

    /// `ScaleNoPerspectiveOutputs`
    fn scale_outputs(&mut self) {
        let scaled = self.kinds.times_w;
        if scaled == 0 {
            return;
        }
        let float = self.float();
        let (w, _) = self.output(Output::Attribute(W));
        let w = self.emit(op::Load, float, &[w]);
        let outputs: Vec<Id> = self
            .outputs
            .iter()
            .filter(|((kind, place), _)| *kind == 2 && scaled >> (place / 4) & 1 == 1)
            .map(|(_, (variable, _))| *variable)
            .collect();
        for variable in outputs {
            let value = self.emit(op::Load, float, &[variable]);
            let value = self.emit(op::FMul, float, &[value, w]);
            self.plain(op::Store, &[variable, value]);
        }
    }

    /// The bits of an input that the stage before wrote times w.
    pub(super) fn without_w(&mut self, value: Id) -> Id {
        let float = self.float();
        let what = Op::Attribute { place: W, between: Between::Flat, centroid: false };
        let bits = self.attribute(W, what);
        let by = self.emit(op::Bitcast, float, &[bits]);
        let value = self.emit(op::FMul, float, &[value, by]);
        self.on_ints(op::Bitcast, &[value])
    }

    /// `AlphaTest`. An alpha that the program does not write is 1.
    fn test_alpha(&mut self) {
        let Some(test) = self.kinds.alpha_test else { return };
        let (float, truth) = (self.float(), self.truth());
        let alpha = match self.outputs.get(&ALPHA) {
            Some(&(variable, _)) => self.emit(op::Load, float, &[variable]),
            None => self.global(op::Constant, &[float, 1.0_f32.to_bits()]),
        };
        let with = self.global(op::Constant, &[float, test.with]);
        let code = match test.how {
            Comparison::Never => None,
            Comparison::Less => Some(op::FOrdLessThan),
            Comparison::Equal => Some(op::FOrdEqual),
            Comparison::LessEqual => Some(op::FOrdLessThanEqual),
            Comparison::Greater => Some(op::FOrdGreaterThan),
            Comparison::NotEqual => Some(op::FUnordNotEqual),
            Comparison::GreaterEqual => Some(op::FOrdGreaterThanEqual),
        };
        let passes = match code {
            Some(code) => self.on_truths(code, &[alpha, with]),
            None => self.global(op::ConstantFalse, &[truth]),
        };
        let [drawn, dropped] = [self.id(), self.id()];
        self.plain(op::SelectionMerge, &[drawn, 0]);
        self.plain(op::BranchConditional, &[passes, drawn, dropped]);
        self.start(dropped);
        self.plain(op::Kill, &[]);
        self.start(drawn);
    }
}
