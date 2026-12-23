//! The console's services, and the graphics server.
//!
//! Each interface is a table of its commands with number, name and handler, so that the log and the documentation come from
//! the same place as the code. A command that is not in it is logged once with its name and number, and answered with an error.
#![forbid(unsafe_code)]

use std::sync::Arc;

use nx2_formats::FileTree;
use nx2_gpu::GpuPort;
use nx2_kernel::ipc::{KernelCalls, Services, Session};
use nx2_types::ResultCode;

/// What the services are made of.
pub struct Config {
    /// The graphics processor.
    pub gpu: Arc<dyn GpuPort>,
    /// The game's data.
    pub romfs: FileTree,
    /// Its control data.
    pub control: FileTree,
    /// The folder for saves. It is made when the game first needs it.
    pub saves: std::path::PathBuf,
    /// Stop at the first command that is unknown.
    pub strict: bool,
}

/// All services.
pub struct Console {
    #[expect(dead_code, reason = "no service is written yet")]
    config: Config,
}

impl Console {
    /// The services of a console that is just switched on.
    #[must_use]
    pub fn new(config: Config) -> Self {
        Self { config }
    }
}

impl Services for Console {
    fn connect(
        &mut self,
        _port: &str,
        _kernel: &mut dyn KernelCalls,
    ) -> Result<Box<dyn Session>, ResultCode> {
        // The kernel's "not found".
        Err(ResultCode::new(1, 121))
    }
}
