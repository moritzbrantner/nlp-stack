use std::env;

/// The default of every server in this workspace.
const DEFAULT_ADDR: &str = "127.0.0.1:3000";

fn main() -> std::io::Result<()> {
    let addr = env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_ADDR.to_string());
    eprintln!("text-index-server listening on http://{addr}");
    text_index_server::serve(&addr)
}
