fn main() {
    #[cfg(target_os = "linux")]
    {
        if let Err(err) = orangeagent_sandbox::linux::run_trampoline_from_env() {
            eprintln!("orangeagent-sandbox-exec: {err}");
            std::process::exit(125);
        }
    }

    #[cfg(not(target_os = "linux"))]
    {
        eprintln!("orangeagent-sandbox-exec is only supported on Linux");
        std::process::exit(125);
    }
}
