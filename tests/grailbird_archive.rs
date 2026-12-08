//! Exercise both ZIP entry points with the original monthly Twitter export format.

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::process::Command;

const USER: &str = r#"var user_details = {"id":"17","screen_name":"archive_owner"};"#;
const INDEX: &str = r#"var tweet_index = [{"file_name":"data/js/tweets/2012_03.js","tweet_count":1}];"#;
const MONTH: &str = r#"Grailbird.data.tweets_2012_03 = [{"id_str":"9007199254740997","text":"snowdrop from the old archive","created_at":"2012-03-12 23:31:00 +0000"}];"#;

fn write_zip(path: &Path, files: &[(&str, &str)]) {
    let mut zip = zip::ZipWriter::new(File::create(path).unwrap());
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Stored);
    for &(name, contents) in files {
        zip.start_file(name, options).unwrap();
        zip.write_all(contents.as_bytes()).unwrap();
    }
    zip.finish().unwrap();
}

#[test]
fn wrapped_legacy_zip_can_be_searched_and_extracted() {
    let root = tempfile::tempdir().unwrap();
    let zip = root.path().join("legacy.zip");
    let db = root.path().join("xf.db");
    let index = root.path().join("index");
    let extracted = root.path().join("unpacked");
    let cli = || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_xf"));
        command.env("XDG_CONFIG_HOME", root.path().join("config"))
            .arg("--db").arg(&db).arg("--index").arg(&index);
        command
    };
    let files = [
        ("original/data/js/user_details.js", USER),
        ("original/data/js/tweet_index.js", INDEX),
        ("original/data/js/tweets/2012_03.js", MONTH),
        ("original/js/application.js", "viewer-only code"),
        ("unrelated/data/js/tweets/2099_01.js", "another folder"),
    ];
    write_zip(&zip, &files);
    let run = cli().arg("index").arg(&zip).args(["--only", "tweet", "--no-embeddings"]).output().unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    {
        let search = xf::SearchEngine::open(&index).unwrap();
        let hits = search.search("snowdrop", None, 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "9007199254740997");
    }
    let run = cli().args(["import", "--no-index"]).arg(&zip).arg("-o").arg(&extracted).output().unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(std::fs::read_to_string(extracted.join("data/js/tweets/2012_03.js")).unwrap(), MONTH);
    assert!(!extracted.join("unrelated").exists());

    // Incomplete exports must not replace a previously searchable archive.
    write_zip(&zip, &files[..2]);
    let run = cli().arg("index").arg(&zip).args(["--force", "--no-embeddings"]).output().unwrap();
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("2012_03.js"));
    let search = xf::SearchEngine::open(&index).unwrap();
    assert_eq!(search.search("snowdrop", None, 10).unwrap().len(), 1);

    // Two account roots in a ZIP cannot be disambiguated, even across formats.
    let mut mixed = files.to_vec();
    mixed.push(("second/data/manifest.js", r#"window.YTD.manifest = {"userInfo":{"accountId":"18"}};"#));
    write_zip(&zip, &mixed);
    let run = cli().args(["import", "--force", "--no-index"]).arg(&zip).arg("-o").arg(&extracted).output().unwrap();
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("Multiple archive manifests"));
    assert_eq!(std::fs::read_to_string(extracted.join("data/js/tweets/2012_03.js")).unwrap(), MONTH);
}
