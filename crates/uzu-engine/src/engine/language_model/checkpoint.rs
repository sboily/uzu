//! Native session checkpoints contain only accepted rows and recurrent state.
//! Buffer layout is backend-specific. The SDK wraps this payload with the model
//! identity, tokenizer state, format version and an integrity check.
use std::{
    io::{self, Read, Write},
    ops::Range,
};

use futures::executor::block_on;

use super::{LanguageModel, state::LanguageModelState};
use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context,
        CpuBuffer, GpuBuffer,
    },
    encodable_block::mixer::attention::ATTENTION_SUFFIX_CAPACITY,
};

pub enum Transfer<'a> {
    Save(&'a mut dyn Write),
    Load(&'a mut dyn Read),
}

pub(crate) fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

impl Transfer<'_> {
    fn bytes(
        &mut self,
        bytes: &mut [u8],
    ) -> io::Result<()> {
        match self {
            Self::Save(writer) => writer.write_all(bytes),
            Self::Load(reader) => reader.read_exact(bytes),
        }
    }

    pub(crate) fn number(
        &mut self,
        value: u32,
    ) -> io::Result<u32> {
        let mut bytes = value.to_le_bytes();
        self.bytes(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    pub(crate) fn expect(
        &mut self,
        value: u32,
    ) -> io::Result<()> {
        if self.number(value)? != value {
            return Err(invalid("checkpoint layout does not match the loaded model"));
        }
        Ok(())
    }

    pub(crate) fn buffer<B: Backend>(
        &mut self,
        context: &B::Context,
        buffer: &mut dyn GpuBuffer<Backend = B>,
        range: Range<usize>,
    ) -> io::Result<()> {
        if range.start > range.end || range.end > buffer.size() {
            return Err(invalid("checkpoint range outside model buffer"));
        }
        const CHUNK: usize = 4 * 1024 * 1024;
        for start in (range.start..range.end).step_by(CHUNK) {
            let end = (start + CHUNK).min(range.end);
            let gpu_error = |e: B::Error| io::Error::other(e.to_string());
            let mut command = context.create_command_buffer(Some("session checkpoint"), None).map_err(gpu_error)?;
            match self {
                Self::Load(reader) => {
                    let mut staging = command.allocate_constant(end - start).map_err(gpu_error)?;
                    reader.read_exact(staging.as_slice_mut::<u8>())?;
                    command.encode_copy(&staging, buffer.subrange_mut(start..end));
                    drop(staging);
                    block_on(command.end_encoding().submit().wait_until_completed()).map_err(gpu_error)?;
                },
                Self::Save(writer) => {
                    let mut staging = context.create_buffer_gpu(end - start).map_err(gpu_error)?;
                    command.encode_copy((&*buffer).subrange(start..end), &mut staging);
                    block_on(command.end_encoding().submit().wait_until_completed()).map_err(gpu_error)?;
                    writer.write_all(&block_on(context.copyout::<u8>(&staging)).map_err(gpu_error)?)?;
                },
            }
        }
        Ok(())
    }
}

impl<B: Backend> LanguageModel<B> {
    pub fn checkpoint_device(&self) -> Option<&str> {
        self.engine.context.device_name()
    }

    /// Writes inference state at a closed stream boundary. The caller must bind
    /// the payload to this exact model revision and SDK build.
    pub fn write_checkpoint(
        &self,
        state: &mut LanguageModelState<B>,
        writer: &mut dyn Write,
    ) -> io::Result<()> {
        self.transfer_checkpoint(state, &mut Transfer::Save(writer))
    }

    /// Reads into newly allocated state so the caller can keep its live session on error.
    pub fn read_checkpoint(
        &self,
        capacity: Option<u32>,
        reader: &mut dyn Read,
    ) -> io::Result<LanguageModelState<B>> {
        let mut state = self.create_empty_state(capacity, 0).map_err(|e| io::Error::other(e.to_string()))?;
        self.transfer_checkpoint(&mut state, &mut Transfer::Load(reader))?;
        Ok(state)
    }

    fn transfer_checkpoint(
        &self,
        state: &mut LanguageModelState<B>,
        io: &mut Transfer<'_>,
    ) -> io::Result<()> {
        io.expect(state.max_context_length.unwrap_or(u32::MAX))?;
        let length = io.number(state.transformer_state.context_length())?;
        if length == 0
            || length > state.max_context_length.or(self.max_context_length()).unwrap_or(u32::MAX)
            || length > u32::MAX - 2 * ATTENTION_SUFFIX_CAPACITY
        {
            return Err(invalid("invalid checkpoint context length"));
        }
        let mut seed = state.prng.seed().to_le_bytes();
        io.bytes(&mut seed)?;
        state.set_sampling_seed(u64::from_le_bytes(seed));
        let tokens = io.number(state.tokens.len() as u32)?;
        // Image positions occupy the transformer cache without joining the sampler history.
        if tokens > length {
            return Err(invalid("invalid checkpoint token count"));
        }
        for i in 0..tokens as usize {
            let id = io.number(state.tokens.get(i).copied().unwrap_or(0) as u32)?;
            if id as usize >= self.vocab_size {
                return Err(invalid("invalid checkpoint token id"));
            }
            if matches!(io, Transfer::Load(_)) {
                state.tokens.push(u64::from(id));
            }
        }
        state.transformer_state.checkpoint(io, &self.engine.context, length)?;
        io.expect(u32::from(state.speculator_state.is_some()))?;
        if let Some(draft) = &mut state.speculator_state {
            draft.checkpoint(io, &self.engine.context, length)?;
        }
        Ok(())
    }
}
