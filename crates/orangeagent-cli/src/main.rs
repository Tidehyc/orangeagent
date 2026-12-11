use std::process::ExitCode;

use clap::Parser as _;
use orangeagent_cli::{
    Cli, Commands, execute_run, exit_code_for_outcome, format_doctor_report, run_acp, run_doctor,
    run_serve, run_sessions_command, tui,
};
use tokio_util::sync::CancellationToken;

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();

    match cli.command {
        Some(Commands::Run(args)) => {
            let cancel = CancellationToken::new();
            let cancel_for_signal = cancel.clone();
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    cancel_for_signal.cancel();
                }
            });

            match execute_run(&args, std::io::stdout(), std::io::stderr(), cancel).await {
                Ok(report) => exit_code_for_outcome(&report.outcome),
                Err(err) => {
                    eprintln!("orangeagent error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(Commands::Serve(args)) => {
            let cancel = CancellationToken::new();
            let cancel_for_signal = cancel.clone();
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    cancel_for_signal.cancel();
                }
            });

            match run_serve(&args, cancel).await {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("orangeagent serve error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(Commands::Attach(args)) => match tui::run_attached_tui(&args).await {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("orangeagent attach error: {err}");
                ExitCode::FAILURE
            }
        },
        Some(Commands::Acp(args)) => {
            let cancel = CancellationToken::new();
            let cancel_for_signal = cancel.clone();
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    cancel_for_signal.cancel();
                }
            });

            match run_acp(&args, cancel).await {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("orangeagent acp error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(Commands::Doctor(args)) => {
            let cancel = CancellationToken::new();
            let cancel_for_signal = cancel.clone();
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    cancel_for_signal.cancel();
                }
            });

            let report = run_doctor(&args, cancel).await;
            print!("{}", format_doctor_report(&report, args.json));
            if report.ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Some(Commands::Sessions(args)) => match run_sessions_command(&args) {
            Ok(output) => {
                println!("{output}");
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("orangeagent sessions error: {err}");
                ExitCode::FAILURE
            }
        },
        None => match tui::run_tui(&cli.tui).await {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("orangeagent tui error: {err}");
                ExitCode::FAILURE
            }
        },
    }
}
