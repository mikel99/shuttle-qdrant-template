use crate::{contents::File, errors::EmbeddingError, errors::SetupError};
use anyhow::Result;
use openai::{
    chat::{ChatCompletion, ChatCompletionBuilder, ChatCompletionDelta, ChatCompletionMessage},
    embeddings::{Embedding, Embeddings},
    Credentials,
};
use shuttle_runtime::SecretStore;
use std::sync::OnceLock;
use tokio::sync::mpsc::Receiver;

type Conversation = Receiver<ChatCompletionDelta>;

static CREDENTIALS: OnceLock<Credentials> = OnceLock::new();

pub fn setup(secrets: &SecretStore) -> Result<()> {
    let openai_key = secrets
        .get("OPENAI_API_KEY")
        .ok_or(SetupError("OPENAI Key not available"))?;
    CREDENTIALS.set(Credentials::new(openai_key, "")).ok();
    Ok(())
}

fn get_credentials() -> Credentials {
    CREDENTIALS.get().cloned().unwrap_or_else(|| Credentials::from_env())
}

pub async fn embed_file(file: &File) -> Result<Embeddings> {
    let sentence_as_str: Vec<&str> = file.sentences.iter().map(|s| s.as_str()).collect();
    Embeddings::create("text-embedding-ada-002", sentence_as_str, "stefan", get_credentials())
        .await
        .map_err(|_| EmbeddingError {}.into())
}

pub async fn embed_sentence(prompt: &str) -> Result<Embedding> {
    Embedding::create("text-embedding-ada-002", prompt, "stefan", get_credentials())
        .await
        .map_err(|_| EmbeddingError {}.into())
}

pub async fn chat_stream(prompt: &str, contents: &str) -> Result<Conversation> {
    let content = format!("{}\n Context: {}\n Be concise", prompt, contents);

    ChatCompletionBuilder::default()
        .model("gpt-3.5-turbo")
        .temperature(0.0)
        .user("stefan")
        .messages(vec![ChatCompletionMessage {
            role: openai::chat::ChatCompletionMessageRole::User,
            content: Some(content),
            name: Some("stefan".to_string()),
            function_call: None,
            tool_call_id: None,
            tool_calls: None,
        }])
        .create_stream()
        .await
        .map_err(|_| EmbeddingError {}.into())
}

pub async fn _chat(prompt: &str, contents: &str) -> Result<ChatCompletion> {
    let content = format!("{}\n Context: {}\n Be concise", prompt, contents);

    ChatCompletionBuilder::default()
        .model("gpt-3.5-turbo")
        .temperature(0.0)
        .user("stefan")
        .messages(vec![ChatCompletionMessage {
            role: openai::chat::ChatCompletionMessageRole::User,
            content: Some(content),
            name: Some("stefan".to_string()),
            function_call: None,
            tool_call_id: None,
            tool_calls: None,
        }])
        .create()
        .await
        .map_err(|_| EmbeddingError {}.into())
}
