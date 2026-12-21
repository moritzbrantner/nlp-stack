#[test]
fn cli_adapter_reports_wrapped_library() {
    assert_eq!(text_linguistics_cli::LIBRARY_CRATE, "text-linguistics");
    let surface = text_linguistics_cli::package_surface();
    assert_eq!(surface.library, "moenarch-text-linguistics");
    assert!(!surface.operations.is_empty());
}

#[test]
fn cli_adapter_runs_default_workflow() {
    let response = text_linguistics_cli::run_operation(
        "linguistics.language",
        serde_json::json!({"text": "Alice presented the tokenizer roadmap in Berlin."}),
    )
    .expect("language");
    assert_eq!(response.value["operation"], "linguistics.language");
}

#[test]
fn model_errors_identify_the_requested_operation() {
    for operation in ["linguistics.analyze", "linguistics.entities"] {
        let error = text_linguistics_cli::run_operation(
            operation,
            serde_json::json!({"text": "Alice presented the tokenizer roadmap in Berlin.", "profile": "fast"}),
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
