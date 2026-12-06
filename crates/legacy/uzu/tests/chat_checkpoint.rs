#![cfg(not(target_family = "wasm"))]

use std::{
    env, fs,
    io::{Seek, SeekFrom, Write},
    path::PathBuf,
    process::Command,
    time::Instant,
};

use uzu::{
    engine::{Engine, EngineConfig},
    types::{
        basic::{ContextLength, ReasoningEffort, SamplingMethod, SamplingSeed},
        session::chat::{ChatConfig, ChatContentBlock, ChatMessage, ChatReplyConfig},
    },
};

/// Run with UZU_CHECKPOINT_MODEL pointing to an installed catalog model ID.
/// A fixture exceeding 2048 tokens also exercises sparse indexer block ranking on Qwen4.
#[test]
#[ignore = "requires a local model and inference device"]
fn restart_chat() {
    let directory = tempfile::tempdir().unwrap();
    for phase in ["live", "restore"] {
        let status = Command::new(env::current_exe().unwrap())
            .args(["--exact", "child", "--ignored", "--nocapture"])
            .env("UZU_CHECKPOINT_PHASE", phase)
            .env("UZU_CHECKPOINT_DIR", directory.path())
            .status()
            .unwrap();
        assert!(status.success(), "phase {phase}");
    }
    assert_eq!(fs::read(directory.path().join("live")).unwrap(), fs::read(directory.path().join("restore")).unwrap());
}

#[tokio::test]
#[ignore = "run through restart_chat"]
async fn child() {
    let Ok(phase) = env::var("UZU_CHECKPOINT_PHASE") else {
        return;
    };
    let dir = PathBuf::from(env::var_os("UZU_CHECKPOINT_DIR").unwrap());
    let path = dir.join("session.uzu");
    let mut engine_config = EngineConfig::default().with_measure_energy(false);
    if let Ok(cache) = env::var("UZU_CHECKPOINT_MODEL_CACHE") {
        engine_config = engine_config.with_base_path(Some(cache));
    }
    let engine = Engine::new(engine_config).await.unwrap();
    let model = engine.model(env::var("UZU_CHECKPOINT_MODEL").unwrap()).await.unwrap().unwrap();
    let repeats: usize = env::var("UZU_CHECKPOINT_REPEATS").map(|value| value.parse().unwrap()).unwrap_or(350);
    // Long-context clients can load the target weights through a temporary
    // directory without the shorter-context draft. Recreate it in each process.
    #[cfg(unix)]
    let (_view, model) = if env::var_os("UZU_CHECKPOINT_TARGET_ONLY").is_some() {
        use uzu::types::model::{ModelAccessibility, ModelSource};
        let view = tempfile::tempdir().unwrap();
        let directory = engine.model_path(&model).await.unwrap();
        for entry in fs::read_dir(directory).unwrap() {
            let entry = entry.unwrap();
            if entry.file_name() != "speculator" {
                std::os::unix::fs::symlink(entry.path(), view.path().join(entry.file_name())).unwrap();
            }
        }
        let mut model = model;
        model.accessibility = ModelAccessibility::OnDevice {
            source: ModelSource::Filesystem {
                path: view.path().to_string_lossy().into_owned(),
            },
        };
        (Some(view), model)
    } else {
        (None, model)
    };
    let config = ChatConfig::default()
        .with_context_length(ContextLength::Custom {
            length: i64::try_from((repeats * 10 + 1024).max(16384)).unwrap(),
        })
        .with_sampling_seed(SamplingSeed::Custom {
            seed: 31,
        });
    let session = engine.chat(model, config).await.unwrap();
    let generation =
        ChatReplyConfig::default().with_token_limit(Some(80)).with_sampling_method(SamplingMethod::Greedy {});
    if phase == "restore" {
        let start = Instant::now();
        session.restore_checkpoint(&path).await.unwrap();
        eprintln!("restore {:.3}s", start.elapsed().as_secs_f64());
        let history = session.messages().await;
        assert_eq!(serde_json::to_vec(&history).unwrap(), fs::read(dir.join("history")).unwrap());
        // Some GPU reductions can vary between executions. Separately from the
        // continuation check, compare every byte of the restored inference state.
        let roundtrip = dir.join("roundtrip");
        session.save_checkpoint(&roundtrip).await.unwrap();
        let digest = |path| -> blake3::Hash {
            let mut hash = blake3::Hasher::new();
            hash.update_reader(fs::File::open(path).unwrap()).unwrap();
            hash.finalize()
        };
        assert_eq!(digest(&path), digest(&roundtrip));
        fs::remove_file(roundtrip).unwrap();
        // Verify the full device state, including sparse-index tails, recurrent layers and
        // tile padding, independently of the model's sampled answer.
        let roundtrip = dir.join("roundtrip");
        session.save_checkpoint(&roundtrip).await.unwrap();
        let digest = |path| -> blake3::Hash {
            let mut h = blake3::Hasher::new();
            h.update_reader(fs::File::open(path).unwrap()).unwrap();
            h.finalize()
        };
        assert_eq!(digest(&path), digest(&roundtrip));
        fs::remove_file(roundtrip).unwrap();
    } else {
        let mut prompt = ChatMessage::user();
        if let Some(image) = env::var_os("UZU_CHECKPOINT_IMAGE") {
            prompt = prompt.with_block(ChatContentBlock::Image {
                bytes: fs::read(image).unwrap(),
            });
        }
        let padding = "The notes for this meeting were filed yesterday. ".repeat(repeats);
        prompt = prompt.with_text(format!(
            "{padding}\nRemember two values: the codeword MARIGOLD and the four-digit PIN 7319. Reply with exactly OK."
        ));
        let system = ChatMessage::system()
            .with_text("Follow the user's instructions exactly.".to_owned())
            .with_reasoning_effort(ReasoningEffort::Disabled);
        let reply = session.reply(vec![system, prompt], generation.clone()).await.unwrap().pop().unwrap();
        eprintln!("first {:?} TTFT {:.3}s", reply.message.text(), reply.stats.time_to_first_token.unwrap_or_default());
        fs::write(dir.join("history"), serde_json::to_vec(&session.messages().await).unwrap()).unwrap();
        let start = Instant::now();
        session.save_checkpoint(&path).await.unwrap();
        eprintln!("save {:.3}s, {} bytes", start.elapsed().as_secs_f64(), fs::metadata(&path).unwrap().len());
    }
    let mut responses = Vec::new();
    for prompt in [
        "What was the codeword? Return only the codeword.",
        "What was the four-digit PIN? Return only the four digits.",
    ] {
        let reply = session
            .reply(vec![ChatMessage::user().with_text(prompt.to_owned())], generation.clone())
            .await
            .unwrap()
            .pop()
            .unwrap();
        let stats = reply.stats;
        let cached = stats.tokens_count_input_cached.unwrap();
        let fresh = stats.tokens_count_input.unwrap();
        eprintln!(
            "{phase} cached={cached} new={fresh} TTFT={:.3}s text={:?}",
            stats.time_to_first_token.unwrap_or_default(),
            reply.message.text()
        );
        assert!(cached > 2048 && fresh < 80);
        if phase == "restore" && responses.is_empty() {
            let history = session.messages().await;
            // A late integrity failure must preserve the working session.
            let bad = dir.join("damaged");
            fs::copy(&path, &bad).unwrap();
            let mut file = fs::OpenOptions::new().write(true).open(&bad).unwrap();
            file.seek(SeekFrom::End(-32)).unwrap();
            file.write_all(&[0; 32]).unwrap();
            assert!(session.restore_checkpoint(&bad).await.is_err());
            assert_eq!(history, session.messages().await);
        }
        responses.push((
            reply.message.text(),
            reply.message.reasoning(),
            reply.finish_reason,
            stats.tokens_count_output,
            cached,
            fresh,
        ));
    }
    assert!(responses[0].0.as_ref().unwrap().to_uppercase().contains("MARIGOLD"));
    assert_eq!(responses[1].0.as_deref().map(str::trim), Some("7319"));
    fs::write(dir.join(phase), serde_json::to_vec(&responses).unwrap()).unwrap();
}
