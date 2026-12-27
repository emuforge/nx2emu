//! Combined predicate and flow-test condition (ported from upstream `frontend/ir/condition.{h,cpp}`).

use std::fmt;

use crate::frontend::ir::flow_test::FlowTest;
use crate::frontend::ir::pred::Pred;

/// Guard condition pairing a [`FlowTest`] with a possibly negated [`Pred`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Condition {
    flow_test: FlowTest,
    pred: Pred,
    pred_negated: bool,
}

impl Default for Condition {
    fn default() -> Self {
        Self::from_bool(true)
    }
}

impl Condition {
    /// Creates a condition with explicit flow test, predicate, and negation.
    #[must_use]
    pub const fn new(flow_test: FlowTest, pred: Pred, pred_negated: bool) -> Self {
        Self { flow_test, pred, pred_negated }
    }

    /// Creates a condition testing only a predicate (`FlowTest::T`).
    #[must_use]
    pub const fn from_pred(pred: Pred, pred_negated: bool) -> Self {
        Self::new(FlowTest::T, pred, pred_negated)
    }

    /// Creates a constant true or false condition using `Pred::PT`.
    #[must_use]
    pub const fn from_bool(value: bool) -> Self {
        Self::from_pred(Pred::PT, !value)
    }

    #[must_use]
    pub const fn flow_test(self) -> FlowTest {
        self.flow_test
    }

    #[must_use]
    pub const fn pred(self) -> (Pred, bool) {
        (self.pred, self.pred_negated)
    }
}

impl fmt::Display for Condition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut need_amp = false;
        if self.flow_test != FlowTest::T {
            write!(f, "{}", self.flow_test)?;
            need_amp = true;
        }
        if need_amp {
            f.write_str("&")?;
        }
        if self.pred_negated {
            f.write_str("!")?;
        }
        write!(f, "{}", self.pred)
    }
}
