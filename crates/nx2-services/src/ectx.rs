//! `ectx:aw`: what a game wants to have noted beside the errors that it gets. No report of an error is kept or sent, so
//! nothing is done with it.

use crate::framework::{Answer, Call, Command, Interface, Out, guess, named, real};

/// `ectx:aw`.
pub struct ErrorContexts;

impl ErrorContexts {
    fn create(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(ContextRegistrar)
    }
}

impl Interface for ErrorContexts {
    const NAME: &'static str = "ectx:aw";
    const CMIF: &'static [Command<Self>] =
        &[real(0, "CreateContextRegistrar", 0, 0, Self::create), named(1, "CommitContext")];
}

/// `IContextRegistrar`.
pub struct ContextRegistrar;

impl ContextRegistrar {
    /// The number that it answers is not known, and 0 is the reference.
    fn complete(&mut self, call: &mut Call<'_>) -> Answer {
        call.journal.once("the context of an error is not kept".into());
        Out::new().u32(0).reply()
    }
}

impl Interface for ContextRegistrar {
    const NAME: &'static str = "IContextRegistrar";
    const CMIF: &'static [Command<Self>] = &[guess(0, "Complete", 4, 4, Self::complete)];
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{FakeKernel, Probe};

    #[test]
    fn a_context_is_taken_and_said_in_the_log() {
        let kernel = &mut FakeKernel::new();
        let mut service = Probe::new(ErrorContexts);
        let mut context: Probe<ContextRegistrar> = service.opens(kernel, 0, &[]);
        context.gives(kernel, 0, &[0; 4], &[0; 4]);
        assert!(!context.journal.take_lines().is_empty());
        service.all_tried(kernel);
        context.all_tried(kernel);
    }
}
