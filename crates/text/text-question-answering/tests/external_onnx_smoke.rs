#![cfg(feature = "external-tests")]

use std::path::{Path, PathBuf};

use model_runtime::ModelBundle;
use runtime_onnx::{
    f32_output_by_name_or_index, f32_output_by_preferred_name_or_index, OnnxNamedTensor,
    OnnxTensor, OnnxTensorValue,
};
use text_question_answering::{OnnxQuestionAnswerer, QuestionAnsweringBackend};

fn bundle(name: &str) -> Option<ModelBundle> {
    let root = PathBuf::from(".model-runtime").join(name).join("main");
    if !root.join("manifest.json").is_file() {
        eprintln!(
            "skipping external ONNX smoke test; missing {}",
            root.display()
        );
        return None;
    }
    Some(ModelBundle::load(Path::new(&root)).expect("load model bundle"))
}

#[test]
#[ignore = "requires local RoBERTa SQuAD2 ONNX bundle in .model-runtime"]
fn roberta_onnx_bundle_and_runtime_helpers_regressions() {
    let Some(bundle) = bundle("roberta-base-squad2-onnx") else {
        return;
    };
    assert_eq!(bundle.manifest.task.as_protocol_str(), "question_answering");
    assert!(bundle.manifest.files.values().any(|file| {
        Path::new(&file.remote_path)
            .extension()
            .and_then(|extension| extension.to_str())
            == Some("onnx")
    }));

    let outputs = vec![
        OnnxNamedTensor {
            name: "start_logits".to_string(),
            tensor: OnnxTensorValue::F32(OnnxTensor::new(vec![1, 3], vec![0.1, 0.2, 0.3]).unwrap()),
        },
        OnnxNamedTensor {
            name: "end_logits".to_string(),
            tensor: OnnxTensorValue::F32(OnnxTensor::new(vec![1, 3], vec![0.3, 0.2, 0.1]).unwrap()),
        },
    ];
    assert_eq!(
        f32_output_by_name_or_index(&outputs, "end_logits", 0)
            .unwrap()
            .values,
        vec![0.3, 0.2, 0.1]
    );
    assert_eq!(
        f32_output_by_preferred_name_or_index(&outputs, &["end_logits"], 0)
            .unwrap()
            .values,
        vec![0.3, 0.2, 0.1]
    );
    assert!(f32_output_by_name_or_index(&outputs, "missing", 1).is_ok());
}

#[test]
#[ignore = "requires local RoBERTa SQuAD2 ONNX bundle in .model-runtime"]
fn roberta_answers_from_the_end_of_a_long_context() {
    let Some(bundle) = bundle("roberta-base-squad2-onnx") else {
        return;
    };
    let mut answerer = OnnxQuestionAnswerer::from_bundle(bundle).unwrap();
    let context = format!(
        "{}Ada Lovelace wrote the parser in Zurich.",
        "The weather was mild and the river ran slowly past the old mill. ".repeat(120)
    );
    let started = std::time::Instant::now();
    let answers = answerer.answer("Who wrote the parser?", &context).unwrap();
    eprintln!(
        "{} bytes answered in {:?}",
        context.len(),
        started.elapsed()
    );

    let best = &answers[0];
    assert_eq!(best.text.as_deref(), Some("Ada Lovelace"));
    let start = best.attributes["byte_start"].parse::<usize>().unwrap();
    let end = best.attributes["byte_end"].parse::<usize>().unwrap();
    assert_eq!(&context[start..end], "Ada Lovelace");
}
