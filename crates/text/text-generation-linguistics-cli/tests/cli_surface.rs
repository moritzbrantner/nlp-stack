#[test]
fn cli_adapter_reports_wrapped_library() {
    assert_eq!(
        text_generation_linguistics_cli::LIBRARY_CRATE,
        "text-generation-linguistics"
    );
    let surface = text_generation_linguistics_cli::package_surface();
    assert_eq!(surface.library, "moenarch-text-generation-linguistics");
    assert!(!surface.operations.is_empty());
}

#[test]
fn model_errors_identify_the_requested_operation() {
    for operation in [
        "generationLinguistics.synthesizeFromAnalysis",
        "generationLinguistics.analysisTerms",
        "generationLinguistics.trainAnalysis",
    ] {
        let error = text_generation_linguistics_cli::run_operation(
            operation,
            serde_json::json!({"id": "analysis-doc", "text": "Alice presented the tokenizer roadmap in Berlin."}),
        )
        .expect_err("no model bundles installed");
        let typed = runtime_core::parse_surface_error(&error).unwrap_or_else(|| panic!("{error}"));
        assert_eq!(typed.code, "missing_dependency");
        assert_eq!(
            typed.operation,
            Some(runtime_core::OperationId::new(operation))
        );
        assert_eq!(typed.details["dependency"], "linguistic models");
    }
}
