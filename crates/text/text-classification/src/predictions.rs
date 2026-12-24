//! Ranking and score normalization of raw predictions.

use crate::{
    ImportedPrediction, RawPrediction, SentimentResponse, TextClassPrediction,
    TextClassificationRuntime,
};

pub(crate) fn class_predictions_from_raw(
    predictions: Vec<RawPrediction>,
    top_k: usize,
) -> Vec<TextClassPrediction> {
    let imported = predictions
        .into_iter()
        .filter_map(|prediction| {
            Some(ImportedPrediction {
                kind: prediction.kind,
                label: prediction.label?,
                text: prediction.text,
                score: prediction.score.unwrap_or(0.0),
                attributes: prediction.attributes,
            })
        })
        .collect::<Vec<_>>();
    normalize_predictions(imported, top_k)
}

pub(crate) fn normalize_predictions(
    predictions: Vec<ImportedPrediction>,
    top_k: usize,
) -> Vec<TextClassPrediction> {
    let mut predictions = predictions
        .into_iter()
        .map(|prediction| TextClassPrediction {
            label: prediction.label,
            score: prediction.score,
        })
        .collect::<Vec<_>>();
    predictions.sort_by(|left, right| right.score.total_cmp(&left.score));
    predictions.truncate(top_k.max(1));
    predictions
}

fn normalize_prediction_scores(predictions: &mut [TextClassPrediction]) {
    let total = predictions
        .iter()
        .map(|prediction| prediction.score)
        .sum::<f32>();
    if total > f32::EPSILON {
        for prediction in predictions {
            prediction.score /= total;
        }
    }
}

fn score_for_label(predictions: &[TextClassPrediction], labels: &[&str]) -> f32 {
    predictions
        .iter()
        .find(|prediction| {
            labels
                .iter()
                .any(|label| prediction.label.eq_ignore_ascii_case(label))
        })
        .map(|prediction| prediction.score)
        .unwrap_or(0.0)
}

/// Pairs each hypothesis score with its request label and scales the scores to sum to one.
pub(crate) fn zero_shot_predictions(
    raw: Vec<RawPrediction>,
    labels: &[String],
) -> Vec<TextClassPrediction> {
    let mut predictions = raw
        .into_iter()
        .enumerate()
        .filter_map(|(index, prediction)| {
            Some(TextClassPrediction {
                label: labels.get(index)?.clone(),
                score: prediction.score.unwrap_or(0.0),
            })
        })
        .collect::<Vec<_>>();
    predictions.sort_by(|left, right| right.score.total_cmp(&left.score));
    normalize_prediction_scores(&mut predictions);
    predictions
}

/// Names a model uses for its positive and negative class. Checkpoints without class
/// names report `label_<index>`, so the names depend on the number of classes.
#[derive(Clone, Copy)]
pub(crate) struct SentimentLabels {
    positive: &'static [&'static str],
    negative: &'static [&'static str],
}

impl SentimentLabels {
    /// Negative, neutral, positive.
    pub(crate) const THREE_CLASS: Self = Self {
        positive: &["positive", "label_2"],
        negative: &["negative", "label_0"],
    };
    /// Negative, positive (the local SST-2 model).
    #[cfg(feature = "candle")]
    pub(crate) const TWO_CLASS: Self = Self {
        positive: &["positive", "label_1"],
        negative: &["negative", "label_0"],
    };
}

/// Builds the sentiment response from ranked predictions.
pub(crate) fn sentiment_response(
    text: String,
    model_id: String,
    runtime: TextClassificationRuntime,
    predictions: Vec<TextClassPrediction>,
    labels: SentimentLabels,
) -> SentimentResponse {
    let label = predictions
        .first()
        .map(|prediction| prediction.label.clone())
        .unwrap_or_else(|| "neutral".to_string());
    let positive_score = score_for_label(&predictions, labels.positive);
    let negative_score = score_for_label(&predictions, labels.negative);
    SentimentResponse {
        accepted: true,
        operation: "sentiment".to_string(),
        text,
        model_id,
        runtime,
        label,
        positive_score,
        negative_score,
        compound: positive_score - negative_score,
        predictions,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn response(labels: &[(&str, f32)], classes: SentimentLabels) -> SentimentResponse {
        let predictions = labels
            .iter()
            .map(|(label, score)| TextClassPrediction {
                label: label.to_string(),
                score: *score,
            })
            .collect();
        sentiment_response(
            "text".to_string(),
            "model".to_string(),
            TextClassificationRuntime::ImportedPredictions,
            predictions,
            classes,
        )
    }

    #[test]
    fn sentiment_reads_unnamed_classes_by_class_count() {
        let three = response(
            &[("LABEL_2", 0.75), ("LABEL_1", 0.125), ("LABEL_0", 0.125)],
            SentimentLabels::THREE_CLASS,
        );
        assert_eq!(three.label, "LABEL_2");
        assert_eq!((three.positive_score, three.negative_score), (0.75, 0.125));
        assert_eq!(three.compound, 0.625);
        #[cfg(feature = "candle")]
        {
            let two = response(
                &[("LABEL_1", 0.75), ("LABEL_0", 0.25)],
                SentimentLabels::TWO_CLASS,
            );
            assert_eq!((two.positive_score, two.negative_score), (0.75, 0.25));
        }
    }
}
