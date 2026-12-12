use std::{env, fs::File, io::Read, path::Path, process::ExitCode};

use dexter_rs::{
    checkpoint::{CheckpointIndex, sha256_file},
    config::{DexterConfig, MODEL_BYTES, MODEL_REVISION, MODEL_SHA256, SOURCE_REVISION},
};
use serde_json::json;

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let result = match args.as_slice() {
        [command, path] if command == "check-config" => {
            let config = DexterConfig::from_json(&read_config(path)?)?;
            json!({"supported":true,"config":config,"source_revision":SOURCE_REVISION,"model_revision":MODEL_REVISION})
        }
        [command, path] if command == "weight-schema" => schema(path, 256)?,
        [command, path, flag, hidden]
            if command == "weight-schema" && flag == "--pointer-hidden" =>
        {
            schema(path, hidden.parse()?)?
        }
        [command, path] if command == "inspect-checkpoint" => inspect(Path::new(path), false)?,
        [command, path, flag] if command == "inspect-checkpoint" && flag == "--verify-sha256" => {
            inspect(Path::new(path), true)?
        }
        #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
        [command] if command == "gpu-smoke" => dexter_rs::gpu::smoke_test()?,
        #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
        [command, path] if command == "model-smoke" => dexter_rs::model::smoke(Path::new(path))?,
        #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
        [command, snapshot, image, instruction, x, y] if command == "predict-image" => {
            dexter_rs::observation::predict_image(
                Path::new(snapshot),
                Path::new(image),
                instruction,
                [x.parse()?, y.parse()?],
            )?
        }
        #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
        [command, snapshot, directory, instruction] if command == "predict-observation" => {
            dexter_rs::observation::predict_observation(
                Path::new(snapshot),
                Path::new(directory),
                instruction,
                mlx_rs::Dtype::Bfloat16,
            )?
        }
        #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
        [command, snapshot, directory, instruction, flag]
            if command == "predict-observation" && flag == "--f32" =>
        {
            dexter_rs::observation::predict_observation(
                Path::new(snapshot),
                Path::new(directory),
                instruction,
                mlx_rs::Dtype::Float32,
            )?
        }
        #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
        [command, snapshot, directory, instruction, flag, dump]
            if command == "predict-observation" && flag == "--dump-inputs" =>
        {
            dexter_rs::observation::predict_observation_with_dump(
                Path::new(snapshot),
                Path::new(directory),
                instruction,
                mlx_rs::Dtype::Bfloat16,
                Some(Path::new(dump)),
            )?
        }
        #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
        [command, snapshot] if command == "worker" => {
            dexter_rs::observation::worker(Path::new(snapshot))?;
            return Ok(());
        }
        #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
        [command, snapshot, instruction, flag]
            if command == "live"
                && (flag == "--confirm-moves-only" || flag == "--confirm-left-clicks") =>
        {
            let report = dexter_rs::live::run(
                Path::new(snapshot),
                instruction,
                flag == "--confirm-left-clicks",
            )?;
            json!({"backend":"rust-mlx", "run_directory":report["run_directory"],
                "button_events":report["button_events"], "stop_reason":report["stop_reason"]})
        }
        #[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
        [command, rest @ ..] if command == "serve" => {
            serve(rest)?;
            return Ok(());
        }
        [command, path, text] if command == "tokenize-ascii" || command == "tokenize" => {
            json!({"ids": dexter_rs::tokenizer::Tokenizer::load(Path::new(path))?.encode(text)?})
        }
        [] => {
            print_help();
            return Ok(());
        }
        [flag] if flag == "--help" || flag == "-h" => {
            print_help();
            return Ok(());
        }
        _ => return Err("unknown command or arguments; use --help".into()),
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
fn serve(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use dexter_rs::server::{DEFAULT_LISTEN, ServeOptions};
    let mut options = ServeOptions {
        snapshot: dexter_rs::live::default_snapshot(),
        listen: DEFAULT_LISTEN.parse()?,
        token: std::env::var("DEXTER_TOKEN").ok().filter(|t| !t.is_empty()),
        allow_clicks: false,
        allow_keyboard: false,
        idle: std::time::Duration::from_secs(300),
    };
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--snapshot" => options.snapshot = value()?.into(),
            "--listen" => options.listen = value()?.parse()?,
            "--token" => options.token = Some(value()?.clone()),
            "--idle-seconds" => options.idle = std::time::Duration::from_secs(value()?.parse()?),
            "--allow-clicks" => options.allow_clicks = true,
            "--allow-keyboard" => options.allow_keyboard = true,
            other => return Err(format!("unknown serve flag {other}").into()),
        }
    }
    dexter_rs::server::serve(options)
}

fn read_config(path: &str) -> std::io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?.take(65_537).read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn schema(
    path: &str,
    pointer_hidden: usize,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let config = dexter_rs::architecture::Architecture::from_json(&read_config(path)?)?;
    Ok(serde_json::to_value(dexter_rs::weights::expected_shapes(
        &config,
        pointer_hidden,
    )?)?)
}

fn inspect(path: &Path, verify: bool) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let index = CheckpointIndex::open(path)?;
    let checksum = if verify {
        let actual = sha256_file(path)?;
        if actual != MODEL_SHA256 {
            return Err("checkpoint SHA-256 does not match the pinned model".into());
        }
        Some(actual)
    } else {
        None
    };
    Ok(json!({
        "file_bytes":index.file_bytes,"tensor_count":index.tensors.len(),
        "parameters":index.parameters,"dtype":"F32",
        "published_size_matches":index.file_bytes==MODEL_BYTES,
        "sha256_verified":verify,"sha256":checksum,"model_revision":MODEL_REVISION,
        "note":"Header validation is not full inference or proof of model safety"
    }))
}

fn print_help() {
    println!(
        "dexter-rs — offline Rust port, initial numerical building blocks\n\n\
Usage:\n  dexter-rs check-config <config.json>\n  dexter-rs weight-schema <processor-config.json> [--pointer-hidden N]\n  dexter-rs inspect-checkpoint <model.safetensors> [--verify-sha256]\n  dexter-rs gpu-smoke  (requires --features mlx on Apple Silicon)\n\n\
  dexter-rs model-smoke <model.safetensors>\n\
  dexter-rs predict-image <snapshot> <image.ppm> <instruction> <cursor-x> <cursor-y>\n\
  dexter-rs predict-observation <snapshot> <observation-directory> <instruction> [--f32 | --dump-inputs <new-directory>]\n\
  dexter-rs tokenize <tokenizer.json> <ASCII-or-Cyrillic-text>\n\
  dexter-rs worker <snapshot>  (local JSON lines; no events)\n\
  dexter-rs live <snapshot> <instruction> --confirm-moves-only\n\
  dexter-rs live <snapshot> <instruction> --confirm-left-clicks\n\
  dexter-rs serve [--listen 127.0.0.1:8765] [--token T | DEXTER_TOKEN] [--allow-clicks] [--allow-keyboard]\n\
                  [--idle-seconds 300] [--snapshot DIR]  (resident MCP server at /mcp; see src/server.rs)\n\n\
Inference requires --features mlx on Apple Silicon. Experimental GUI targeting; no full parity claim.\n\
Only explicit live commands can post desktop events through the native helper.\n\
No command downloads files. Only serve listens (loopback by default; other addresses need a token)."
    );
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("dexter-rs: {error}");
            ExitCode::FAILURE
        }
    }
}
