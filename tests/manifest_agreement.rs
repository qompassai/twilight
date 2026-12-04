//! Version-home agreement: the crate version, `server.json`, the
//! agent card, and `CITATION.cff` (twilight's version of record) must
//! all state the same version, or the release does not ship.

#[test]
fn versions_agree_across_surfaces() {
    let crate_version = env!("CARGO_PKG_VERSION");
    let server: serde_json::Value =
        serde_json::from_str(include_str!("../server.json")).expect("server.json parses");
    assert_eq!(server["name"], "ai.qompass/twilight");
    assert_eq!(
        server["version"], crate_version,
        "server.json version must equal the crate version"
    );
    let card: serde_json::Value =
        serde_json::from_str(include_str!("../.well-known/agent-card.json"))
            .expect("agent card parses");
    assert_eq!(
        card["version"], crate_version,
        "agent card version must equal the crate version"
    );
    let citation = include_str!("../CITATION.cff");
    let version_line = citation
        .lines()
        .find(|line| line.starts_with("version:"))
        .expect("CITATION.cff carries a version line");
    assert_eq!(
        version_line.trim(),
        format!("version: {crate_version}"),
        "CITATION.cff is the version of record"
    );
}
