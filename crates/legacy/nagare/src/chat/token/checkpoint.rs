use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Read, Write},
    path::Path,
};

use hanashi::{
    Encoding as _,
    chat::{Encoding, hanashi::ContinuationCheckpoint},
};
use serde::{Deserialize, Serialize};
use shoji::types::session::chat::ChatMessage;

use super::{ChatSessionError, ImageHash, Session};

const MAGIC: &[u8; 8] = b"UZUCHAT\x01";
const MAX_METADATA: u64 = 512 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
struct Metadata {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    application_data: Vec<u8>,
    encoding_identity: [u8; 32],
    encoding: ContinuationCheckpoint,
    history: Vec<ChatMessage>,
    images: Vec<ImageHash>,
    image_extra_tokens: usize,
}

struct Digest<T> {
    inner: T,
    hash: blake3::Hasher,
}

impl<T: Write> Write for Digest<T> {
    fn write(
        &mut self,
        bytes: &[u8],
    ) -> io::Result<usize> {
        let n = self.inner.write(bytes)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

impl<T: Read> Read for Digest<T> {
    fn read(
        &mut self,
        bytes: &mut [u8],
    ) -> io::Result<usize> {
        let n = self.inner.read(bytes)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }
}

impl Session {
    pub(crate) fn save_checkpoint(
        &mut self,
        history: &[ChatMessage],
        application_data: Vec<u8>,
        path: &Path,
    ) -> Result<(), ChatSessionError> {
        let Encoding::Hanashi(encoding) = &self.encoding else {
            return Err(ChatSessionError::backend("unsupported checkpoint encoding"));
        };
        if !self.prefix_valid || history.is_empty() {
            return Err(ChatSessionError::backend("no valid chat prefix to checkpoint"));
        }
        let metadata = serde_json::to_vec(&Metadata {
            application_data,
            encoding_identity: self.encoding_identity,
            encoding: encoding.continuation_checkpoint(),
            history: history.to_owned(),
            images: self.cached_image_ids.clone(),
            image_extra_tokens: self.image_extra_tokens,
        })
        .map_err(ChatSessionError::backend)?;
        if metadata.len() as u64 > MAX_METADATA {
            return Err(ChatSessionError::backend("chat checkpoint metadata too large"));
        }
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let mut temp = tempfile::NamedTempFile::new_in(parent).map_err(ChatSessionError::backend)?;
        let mut output = Digest {
            inner: BufWriter::new(temp.as_file_mut()),
            hash: blake3::Hasher::new(),
        };
        output.write_all(MAGIC).map_err(ChatSessionError::backend)?;
        output.write_all(&(metadata.len() as u64).to_le_bytes()).map_err(ChatSessionError::backend)?;
        output.write_all(&metadata).map_err(ChatSessionError::backend)?;
        let positions = encoding
            .state()
            .tokens
            .len()
            .checked_add(self.image_extra_tokens)
            .ok_or_else(|| ChatSessionError::backend("invalid checkpoint prefix length"))?;
        self.instance.write_checkpoint(&mut *self.state, positions, &mut output).map_err(ChatSessionError::from)?;
        output.inner.write_all(output.hash.finalize().as_bytes()).map_err(ChatSessionError::backend)?;
        output.flush().map_err(ChatSessionError::backend)?;
        drop(output);
        temp.as_file().sync_all().map_err(ChatSessionError::backend)?;
        temp.persist(path).map_err(ChatSessionError::backend)?;
        Ok(())
    }

    pub(crate) fn restore_checkpoint(
        &mut self,
        path: &Path,
    ) -> Result<(Vec<ChatMessage>, Vec<u8>), ChatSessionError> {
        let Encoding::Hanashi(encoding) = &self.encoding else {
            return Err(ChatSessionError::backend("unsupported checkpoint encoding"));
        };
        let file = File::open(path).map_err(ChatSessionError::backend)?;
        let mut input = Digest {
            inner: BufReader::new(file),
            hash: blake3::Hasher::new(),
        };
        let mut word = [0; 8];
        input.read_exact(&mut word).map_err(ChatSessionError::backend)?;
        if &word != MAGIC {
            return Err(ChatSessionError::backend("unsupported chat checkpoint format"));
        }
        input.read_exact(&mut word).map_err(ChatSessionError::backend)?;
        let size = u64::from_le_bytes(word);
        if size > MAX_METADATA {
            return Err(ChatSessionError::backend("invalid chat checkpoint metadata size"));
        }
        let mut limited = (&mut input).take(size);
        let mut bytes = Vec::new();
        limited.read_to_end(&mut bytes).map_err(ChatSessionError::backend)?;
        let meta: Metadata = serde_json::from_slice(&bytes).map_err(ChatSessionError::backend)?;
        if limited.limit() != 0 || meta.encoding_identity != self.encoding_identity {
            return Err(ChatSessionError::backend("checkpoint encoding or model identity mismatch"));
        }
        let positions = meta
            .encoding
            .token_count()
            .checked_add(meta.image_extra_tokens)
            .ok_or_else(|| ChatSessionError::backend("invalid checkpoint prefix length"))?;
        let state = self.instance.read_checkpoint(positions, &mut input).map_err(ChatSessionError::from)?;
        let mut digest = [0; 32];
        input.inner.read_exact(&mut digest).map_err(ChatSessionError::backend)?;
        if &digest != input.hash.finalize().as_bytes()
            || input.inner.read(&mut word).map_err(ChatSessionError::backend)? != 0
        {
            return Err(ChatSessionError::backend("invalid chat checkpoint checksum or trailing data"));
        }
        let encoding = encoding.resume_continuation(meta.encoding).map_err(ChatSessionError::backend)?;
        self.encoding = Encoding::Hanashi(encoding);
        self.state = state;
        self.cached_image_ids = meta.images;
        self.image_extra_tokens = meta.image_extra_tokens;
        self.input = Default::default();
        self.prefix_valid = true;
        Ok((meta.history, meta.application_data))
    }
}
