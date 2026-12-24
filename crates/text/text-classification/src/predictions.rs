//! Ranking and score normalization of raw predictions.

use crate::{ImportedPrediction, RawPrediction, TextClassPrediction};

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

pub(crate) fn normalize_prediction_scores(predictions: &mut [TextClassPrediction]) {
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

pub(crate) fn score_for_label(predictions: &[TextClassPrediction], labels: &[&str]) -> f32 {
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
