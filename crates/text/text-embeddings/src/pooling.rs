//! Turning token-level model output into one vector.

use serde::{Deserialize, Serialize};
use text_core::Result;

use crate::{invalid_argument, DenseVector};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Variants describing pooling strategy.
pub enum PoolingStrategy {
    /// Use the first token.
    Cls,
    /// Mean-pool unmasked tokens.
    Mean,
    /// Use the last unmasked token (decoder embedding models such as Qwen3-Embedding).
    LastToken,
}

/// Returns pool embedding output.
pub fn pool_embedding_output(
    values: &[f32],
    shape: &[usize],
    attention_mask: &[i64],
    pooling: PoolingStrategy,
    normalize: bool,
) -> Result<DenseVector> {
    let (sequence, hidden) = match shape {
        [_hidden] => {
            let vector = DenseVector::new(values.to_vec())?;
            return if normalize {
                vector.l2_normalized()
            } else {
                Ok(vector)
            };
        }
        [sequence, hidden] => (*sequence, *hidden),
        [batch, sequence, hidden] if *batch == 1 => (*sequence, *hidden),
        _ => {
            return Err(invalid_argument(format!(
                "unsupported embedding output shape `{shape:?}`"
            )));
        }
    };
    if sequence == 0 || hidden == 0 || values.len() != sequence * hidden {
        return Err(invalid_argument(
            "embedding output shape does not match values",
        ));
    }

    let pooled = match pooling {
        PoolingStrategy::Cls => values[..hidden].to_vec(),
        PoolingStrategy::LastToken => {
            let last = (0..sequence)
                .rev()
                .find(|&index| attention_mask.get(index).copied().unwrap_or(1) != 0)
                .ok_or_else(|| {
                    invalid_argument("last-token pooling requires at least one unmasked token")
                })?;
            values[last * hidden..(last + 1) * hidden].to_vec()
        }
        PoolingStrategy::Mean => {
            let mut pooled = vec![0.0_f32; hidden];
            let mut count = 0.0_f32;
            for token_index in 0..sequence {
                if attention_mask.get(token_index).copied().unwrap_or(1) == 0 {
                    continue;
                }
                count += 1.0;
                let offset = token_index * hidden;
                for dimension in 0..hidden {
                    pooled[dimension] += values[offset + dimension];
                }
            }
            if count <= f32::EPSILON {
                return Err(invalid_argument(
                    "mean pooling requires at least one unmasked token",
                ));
            }
            for value in &mut pooled {
                *value /= count;
            }
            pooled
        }
    };
    let vector = DenseVector::new(pooled)?;
    if normalize {
        vector.l2_normalized()
    } else {
        Ok(vector)
    }
}

/// Returns softmax.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut values = logits
        .iter()
        .map(|value| (value - max).exp())
        .collect::<Vec<_>>();
    let total = values.iter().sum::<f32>();
    if total <= f32::EPSILON || !total.is_finite() {
        return vec![0.0; logits.len()];
    }
    for value in &mut values {
        *value /= total;
    }
    values
}
