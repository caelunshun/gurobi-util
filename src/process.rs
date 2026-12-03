use std::{
    io::{self, Read},
    process::{Child, Output},
    sync::Mutex,
    thread,
};

/// A running `gurobi_cl` that can be interrupted until it is reaped.
#[derive(Debug)]
pub(crate) struct Process {
    #[cfg(unix)]
    pid: rustix::process::Pid,
    reaped: Mutex<bool>,
}
impl Process {
    pub fn new(#[allow(unused_variables)] child: &Child) -> Self {
        Self {
            #[cfg(unix)]
            pid: rustix::process::Pid::from_child(child),
            reaped: Mutex::new(false),
        }
    }

    /// Sends SIGINT, as Ctrl-C would. Returns whether the signal was sent.
    pub fn interrupt(&self) -> bool {
        #[cfg(unix)]
        {
            let reaped = self.reaped.lock().unwrap();
            !*reaped
                && rustix::process::kill_process(self.pid, rustix::process::Signal::INT).is_ok()
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    /// Like [`Child::wait_with_output`], but without reaping the child while
    /// [`Self::interrupt`] could still signal its PID.
    pub fn wait(&self, mut child: Child) -> io::Result<Output> {
        let (stdout, stderr) = (child.stdout.take(), child.stderr.take());
        let (stdout, stderr) = thread::scope(|scope| {
            let stdout = scope.spawn(|| read_all(stdout));
            let stderr = read_all(stderr);
            (stdout.join().unwrap(), stderr)
        });
        #[cfg(unix)]
        {
            use rustix::process::{WaitId, WaitIdOptions, waitid};
            let options = WaitIdOptions::EXITED | WaitIdOptions::NOWAIT;
            loop {
                match waitid(WaitId::Pid(self.pid), options) {
                    Err(rustix::io::Errno::INTR) => continue,
                    result => {
                        result?;
                        break;
                    }
                }
            }
        }
        *self.reaped.lock().unwrap() = true;
        let status = child.wait()?;
        Ok(Output {
            status,
            stdout: stdout?,
            stderr: stderr?,
        })
    }
}

fn read_all(pipe: Option<impl Read>) -> io::Result<Vec<u8>> {
    let mut buffer = vec![];
    if let Some(mut pipe) = pipe {
        pipe.read_to_end(&mut buffer)?;
    }
    Ok(buffer)
}
