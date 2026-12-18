use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tinyllm::generate::{generate, prefill, GenerateOptions};
use tinyllm::sampler::SamplerConfig;
use tinyllm::{kernels, npy, Logits, Model, Tokenizer, WeightFormat};

/// A small transformer inference engine for Llama-family models.
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Args, Clone)]
struct ModelArgs {
    /// Directory with config.json, tokenizer.json and *.safetensors.
    #[arg(short, long)]
    model: PathBuf,
    /// Weight format for linear layers: f32, q8_0 or q4_0.
    #[arg(short = 'w', long, default_value = "f32")]
    weights: WeightFormat,
    /// Worker threads (default: all logical CPUs).
    #[arg(short, long)]
    threads: Option<usize>,
}

#[derive(Subcommand)]
enum Command {
    /// Generate text from a prompt.
    Generate {
        #[command(flatten)]
        model: ModelArgs,
        #[arg(short, long)]
        prompt: String,
        #[arg(short = 'n', long, default_value_t = 128)]
        max_tokens: usize,
        /// 0 for greedy decoding.
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0)]
        top_k: usize,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Print the generated token ids and timings as JSON instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Tokenize text. Reads one JSON string per line from stdin and writes
    /// one JSON array of ids per line, or tokenizes --text.
    Tokenize {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(long)]
        text: Option<String>,
        /// Apply the tokenizer's post-processor (for example add BOS).
        #[arg(long)]
        add_special_tokens: bool,
    },
    /// Decode token ids. Reads one JSON array of ids per line from stdin and
    /// writes one JSON string per line.
    Detokenize {
        #[arg(short, long)]
        model: PathBuf,
        #[arg(long)]
        skip_special_tokens: bool,
    },
    /// Write the logits for every position of a prompt to a .npy file.
    Logits {
        #[command(flatten)]
        model: ModelArgs,
        /// Comma-separated token ids. Overrides --prompt.
        #[arg(long)]
        ids: Option<String>,
        #[arg(short, long)]
        prompt: Option<String>,
        #[arg(short, long)]
        out: PathBuf,
        /// Feed tokens one at a time through the KV cache instead of as one
        /// batch. Both paths must give the same logits.
        #[arg(long)]
        incremental: bool,
    },
    /// Measure prompt processing and generation speed (llama-bench style).
    Bench {
        #[command(flatten)]
        model: ModelArgs,
        /// Prompt length for the prefill test.
        #[arg(short = 'p', long, default_value_t = 512)]
        prompt_tokens: usize,
        /// Tokens for the generation test.
        #[arg(short = 'n', long, default_value_t = 128)]
        gen_tokens: usize,
        #[arg(short, long, default_value_t = 5)]
        reps: usize,
        #[arg(long)]
        json: bool,
    },
    /// Print model and CPU information.
    Info {
        #[command(flatten)]
        model: ModelArgs,
    },
}

fn init_threads(threads: Option<usize>) -> Result<usize> {
    if threads == Some(0) {
        bail!("--threads must be at least 1");
    }
    Ok(tinyllm::threadpool::init(threads))
}

fn load(args: &ModelArgs) -> Result<(Model, usize)> {
    let threads = init_threads(args.threads)?;
    let t = Instant::now();
    let model = Model::load(&args.model, args.weights)
        .with_context(|| format!("loading model from {}", args.model.display()))?;
    eprintln!(
        "loaded {} ({} layers, {:.0} MB as {}) in {:.2}s, kernels: {}, threads: {}",
        args.model.display(),
        model.config.num_hidden_layers,
        model.nbytes() as f64 / 1e6,
        model.format,
        t.elapsed().as_secs_f64(),
        kernels::kernels().name,
        threads
    );
    Ok((model, threads))
}

fn tokenizer(dir: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file(&dir.join("tokenizer.json"))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Generate {
            model: margs,
            prompt,
            max_tokens,
            temperature,
            top_k,
            top_p,
            seed,
            json,
        } => {
            let (model, _) = load(&margs)?;
            let tok = tokenizer(&margs.model)?;
            let ids = tok.encode(&prompt, true)?;
            let opts = GenerateOptions {
                max_new_tokens: max_tokens,
                sampler: SamplerConfig {
                    temperature,
                    top_k,
                    top_p,
                    seed,
                },
                stop_ids: model.config.eos_ids(),
                prefill_batch: 512,
            };
            let mut stdout = std::io::stdout().lock();
            if !json {
                write!(stdout, "{prompt}")?;
                stdout.flush()?;
            }
            let (out, stats) = generate(&model, &tok, &ids, &opts, |s| {
                if !json {
                    let _ = write!(stdout, "{s}");
                    let _ = stdout.flush();
                }
            })?;
            if json {
                let v = serde_json::json!({
                    "prompt_ids": ids,
                    "generated_ids": out,
                    "text": tok.decode(&out, true),
                    "prefill_tok_per_s": stats.prefill_tok_per_s(),
                    "decode_tok_per_s": stats.decode_tok_per_s(),
                });
                writeln!(stdout, "{v}")?;
            } else {
                writeln!(stdout)?;
                eprintln!(
                    "prompt: {} tokens at {:.1} tok/s, generated: {} tokens at {:.1} tok/s",
                    stats.prompt_tokens,
                    stats.prefill_tok_per_s(),
                    stats.generated_tokens,
                    stats.decode_tok_per_s()
                );
            }
        }
        Command::Tokenize {
            model,
            text,
            add_special_tokens,
        } => {
            let tok = tokenizer(&model)?;
            let mut stdout = std::io::stdout().lock();
            if let Some(text) = text {
                let ids = tok.encode(&text, add_special_tokens)?;
                writeln!(stdout, "{}", serde_json::to_string(&ids)?)?;
            } else {
                for line in std::io::stdin().lock().lines() {
                    let s: String =
                        serde_json::from_str(&line?).context("each line must be a JSON string")?;
                    let ids = tok.encode(&s, add_special_tokens)?;
                    writeln!(stdout, "{}", serde_json::to_string(&ids)?)?;
                }
            }
        }
        Command::Detokenize {
            model,
            skip_special_tokens,
        } => {
            let tok = tokenizer(&model)?;
            let mut stdout = std::io::stdout().lock();
            for line in std::io::stdin().lock().lines() {
                let ids: Vec<u32> = serde_json::from_str(&line?)
                    .context("each line must be a JSON array of ids")?;
                writeln!(
                    stdout,
                    "{}",
                    serde_json::to_string(&tok.decode(&ids, skip_special_tokens))?
                )?;
            }
        }
        Command::Logits {
            model: margs,
            ids,
            prompt,
            out,
            incremental,
        } => {
            let (model, _) = load(&margs)?;
            let ids: Vec<u32> = match (ids, prompt) {
                (Some(s), _) => s
                    .split(',')
                    .map(|x| x.trim().parse::<u32>().context("bad token id"))
                    .collect::<Result<_>>()?,
                (None, Some(p)) => tokenizer(&margs.model)?.encode(&p, true)?,
                (None, None) => bail!("give --ids or --prompt"),
            };
            let mut cache = model.new_cache(ids.len());
            let logits = if incremental {
                let mut all = Vec::with_capacity(ids.len() * model.config.vocab_size);
                for &id in &ids {
                    all.extend(model.forward(&[id], &mut cache, Logits::All)?);
                }
                all
            } else {
                model.forward(&ids, &mut cache, Logits::All)?
            };
            let f = std::io::BufWriter::new(std::fs::File::create(&out)?);
            npy::write_f32(f, &[ids.len(), model.config.vocab_size], &logits)?;
            eprintln!(
                "wrote {} x {} logits to {}",
                ids.len(),
                model.config.vocab_size,
                out.display()
            );
        }
        Command::Bench {
            model: margs,
            prompt_tokens,
            gen_tokens,
            reps,
            json,
        } => {
            let (model, threads) = load(&margs)?;
            let vocab = model.config.vocab_size as u32;
            // Fixed pseudo-random tokens: speed does not depend on content.
            let prompt: Vec<u32> = (0..prompt_tokens as u32)
                .map(|i| (i * 2_654_435_761u32) % vocab)
                .collect();
            let mut cache = model.new_cache(prompt_tokens.max(gen_tokens));
            // Warm-up pass, not timed.
            prefill(&model, &mut cache, &prompt[..prompt_tokens.min(32)], 512)?;

            let mut pp = Vec::new();
            let mut tg = Vec::new();
            for _ in 0..reps {
                if prompt_tokens > 0 {
                    cache.clear();
                    let t = Instant::now();
                    prefill(&model, &mut cache, &prompt, 512)?;
                    pp.push(prompt_tokens as f64 / t.elapsed().as_secs_f64());
                }
                if gen_tokens > 0 {
                    cache.clear();
                    let t = Instant::now();
                    let mut tokid = 1u32;
                    for _ in 0..gen_tokens {
                        let l = model.forward(&[tokid], &mut cache, Logits::Last)?;
                        tokid = tinyllm::sampler::argmax(&l);
                    }
                    tg.push(gen_tokens as f64 / t.elapsed().as_secs_f64());
                }
            }
            if tinyllm::profile::enabled() {
                eprint!("{}", tinyllm::profile::report());
            }
            let (pp_mean, pp_sd) = mean_sd(&pp);
            let (tg_mean, tg_sd) = mean_sd(&tg);
            if json {
                let v = serde_json::json!({
                    "engine": "tinyllm",
                    "weights": margs.weights.to_string(),
                    "kernels": kernels::kernels().name,
                    "threads": threads,
                    "model_bytes": model.nbytes(),
                    "prompt_tokens": prompt_tokens,
                    "gen_tokens": gen_tokens,
                    "reps": reps,
                    "pp_tok_per_s": pp_mean, "pp_sd": pp_sd,
                    "tg_tok_per_s": tg_mean, "tg_sd": tg_sd,
                    "pp_samples": pp, "tg_samples": tg,
                });
                println!("{v}");
            } else {
                println!("| weights | kernels | threads | test | tok/s |");
                println!("|---|---|---|---|---|");
                let k = kernels::kernels().name;
                let w = margs.weights;
                if !pp.is_empty() {
                    println!(
                        "| {w} | {k} | {threads} | pp{prompt_tokens} | {pp_mean:.1} ± {pp_sd:.1} |"
                    );
                }
                if !tg.is_empty() {
                    println!(
                        "| {w} | {k} | {threads} | tg{gen_tokens} | {tg_mean:.1} ± {tg_sd:.1} |"
                    );
                }
            }
        }
        Command::Info { model: margs } => {
            let (model, _) = load(&margs)?;
            println!("{:#?}", model.config);
        }
    }
    Ok(())
}

fn mean_sd(v: &[f64]) -> (f64, f64) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64;
    (m, var.sqrt())
}
