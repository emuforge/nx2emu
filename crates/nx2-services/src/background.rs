//! Work that games ask for and wait for, such as from a server. It is over when it is asked for, as there is no network.

use std::marker::PhantomData;

use nx2_kernel::ipc::KernelCalls;

use crate::framework::{Answer, Call, Events, Out, done, event};

/// Work of the kind `K`, which is over.
pub struct Finished<K> {
    kind: PhantomData<K>,
    events: Events<()>,
}

impl<K> Default for Finished<K> {
    fn default() -> Self {
        Self { kind: PhantomData, events: Events::default() }
    }
}

impl<K> Finished<K> {
    pub(crate) fn event(&mut self, call: &mut Call<'_>) -> Answer {
        let (over, _) = self.events.get((), call.kernel);
        call.kernel.signal(over);
        event(over)
    }
    pub(crate) fn cancel(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    pub(crate) fn one(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(1).reply()
    }
    pub(crate) fn yes(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(true).reply()
    }
    pub(crate) fn end(&mut self, kernel: &mut dyn KernelCalls) {
        self.events.close(kernel);
    }
}
