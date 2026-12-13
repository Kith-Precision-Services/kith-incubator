//! Model weights proven before a byte of it is read (opt-in), its whole file set bound both ways:
//!
//! ```text
//!   form -> SUMS .. every shard its weight manifest names (the Python reference, `vellum-v1-bf16`) is in
//!                   SHA256SUMS with the same sha
//!   SUMS -> form .. every safetensors file SHA256SUMS names is a shard the weight manifest names (no tensor file rides in
//!                   unnamed by the registry)
//!   dir -> SUMS ... every file standing in the directory, and in every subdirectory under it, is named by SHA256SUMS
//!                   (SHA256SUMS itself aside; a hidden entry unnamed is refused too, so nothing stands there unproven).
//!                   A name may be a relative path of plain parts (`tiktoken/tokenizer.model`, as sha256sum writes the
//!                   body's own subdirectories); an absolute name, an empty part, `.` or `..` is refused; anything that
//!                   is neither a file nor a directory (a link) is refused
//!   SUMS -> dir ... every file SHA256SUMS names stands there and hashes to its line; config.json is among them
//! ```
//!
//! The bytes hashed are the bytes loaded: each
//! file is memory-mapped once, hashed from that map, and the loader reads tensors from the same map, so nothing can
//! change between the proof and the load.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::BodyError;

/// A proven file, held by its map.
pub struct Proven {
    pub name: String,
    pub sha256: String,
    pub map: Mmap,
}

/// What `load_body` takes: there is no other way to hand it a body.
pub struct Proof {
    pub dir: PathBuf,
    pub form: String,
    pub files: Vec<Proven>,
}

impl Proof {
    pub fn file(&self, name: &str) -> Option<&Proven> {
        self.files.iter().find(|f| f.name == name)
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// A SHA256SUMS name: a relative path of plain parts (no empty part, no `.` or `..`, not absolute).
fn plain_relative(name: &str) -> bool {
    !name.is_empty() && !name.starts_with('/') && name.split('/').all(|p| !p.is_empty() && p != "." && p != "..")
}

/// Every file standing under `dir` (subdirectories walked), named as SHA256SUMS names it (`sub/file`). A link or any
/// other entry that is neither a file nor a directory is refused by name.
fn standing(dir: &Path, prefix: &str) -> Result<Vec<String>, BodyError> {
    let mut out = Vec::new();
    let listed = std::fs::read_dir(dir).map_err(|e| BodyError::Sha(format!("{}: {e}", dir.display())))?;
    for entry in listed {
        let entry = entry.map_err(|e| BodyError::Sha(e.to_string()))?;
        let name = format!("{prefix}{}", entry.file_name().to_string_lossy());
        let kind = entry.file_type().map_err(|e| BodyError::Sha(format!("{name}: {e}")))?;
        if kind.is_dir() {
            out.extend(standing(&entry.path(), &format!("{name}/"))?);
        } else if kind.is_file() {
            out.push(name);
        } else {
            return Err(BodyError::Sha(format!("{name}: stands in the body as neither a file nor a directory, refused")));
        }
    }
    Ok(out)
}

fn read_sums(dir: &Path) -> Result<BTreeMap<String, String>, BodyError> {
    let path = dir.join("SHA256SUMS");
    let text = std::fs::read_to_string(&path)
        .map_err(|e| BodyError::Sha(format!("{}: {e} (a body is proven against its SHA256SUMS before load)", path.display())))?;
    let mut sums = BTreeMap::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let (hex, name) = line
            .split_once(char::is_whitespace)
            .ok_or_else(|| BodyError::Sha(format!("SHA256SUMS line {}: not `<sha256>  <file>`", n + 1)))?;
        let name = name.trim_start().trim_start_matches('*').to_string();
        if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) || !plain_relative(&name) {
            return Err(BodyError::Sha(format!("SHA256SUMS line {}: not `<sha256>  <file>`", n + 1)));
        }
        if sums.insert(name.clone(), hex.to_ascii_lowercase()).is_some() {
            return Err(BodyError::Sha(format!("SHA256SUMS names {name} twice")));
        }
    }
    Ok(sums)
}

pub(super) fn form_shards(forms_json: &Path, form: &str) -> Result<BTreeMap<String, String>, BodyError> {
    let text = std::fs::read_to_string(forms_json)
        .map_err(|e| BodyError::Sha(format!("{}: {e}", forms_json.display())))?;
    let root: Value = serde_json::from_str(&text).map_err(|e| BodyError::Sha(format!("{}: {e}", forms_json.display())))?;
    let f = root
        .get("forms")
        .and_then(|x| x.get(form))
        .ok_or_else(|| BodyError::Sha(format!("{}: no weight manifest named {form}", forms_json.display())))?;
    let shards = f
        .get("body")
        .and_then(|b| b.get("shards"))
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| BodyError::Sha(format!("weight manifest {form} lists no model shards")))?;
    let mut out = BTreeMap::new();
    for s in shards {
        let file = s.get("file").and_then(Value::as_str);
        let sha = s.get("sha256").and_then(Value::as_str);
        match (file, sha) {
            (Some(file), Some(sha)) => {
                out.insert(file.to_string(), sha.to_ascii_lowercase());
            }
            _ => return Err(BodyError::Sha(format!("weight manifest {form}: shard entry missing file or sha256"))),
        }
    }
    Ok(out)
}

/// Prove `dir` against its SHA256SUMS and the weight manifest `form` in `forms_json`, mapping every listed file.
pub fn prove_body(dir: &Path, forms_json: &Path, form: &str) -> Result<Proof, BodyError> {
    let sums = read_sums(dir)?;
    let shards = form_shards(forms_json, form)?;
    for (file, sha) in &shards {
        match sums.get(file) {
            None => return Err(BodyError::Sha(format!("{file}: listed in weight manifest {form} but missing from SHA256SUMS"))),
            Some(s) if s != sha => {
                return Err(BodyError::Sha(format!(
                    "{file}: weight manifest {form} expects {sha}, SHA256SUMS has {s}"
                )))
            }
            Some(_) => {}
        }
    }
    for name in sums.keys().filter(|n| n.ends_with(".safetensors")) {
        if !shards.contains_key(name) {
            return Err(BodyError::Sha(format!("{name}: in SHA256SUMS but not listed in weight manifest {form}")));
        }
    }
    for name in standing(dir, "")? {
        if name != "SHA256SUMS" && !sums.contains_key(&name) {
            return Err(BodyError::Sha(format!("{name}: stands in the body but SHA256SUMS does not name it")));
        }
    }
    if !sums.contains_key("config.json") {
        return Err(BodyError::Sha("config.json: not in SHA256SUMS".into()));
    }
    let mut files = Vec::new();
    for (name, want) in &sums {
        let path = dir.join(name);
        let file = File::open(&path).map_err(|e| BodyError::Sha(format!("{}: {e}", path.display())))?;
        // SAFETY: a read-only map of a file we hold open; the proof hashes exactly these bytes and the load reads them.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| BodyError::Sha(format!("{}: {e}", path.display())))?;
        let got = sha256_hex(&map);
        if &got != want {
            return Err(BodyError::Sha(format!("{name}: sha256 {got}, SHA256SUMS says {want}; refused before load")));
        }
        files.push(Proven { name: name.clone(), sha256: got, map });
    }
    Ok(Proof { dir: dir.to_path_buf(), form: form.to_string(), files })
}

/// Map a standalone Inkling-2 model directory (`config.json` + regular non-symlink `*.safetensors`)
/// without requiring an external form registry. Rejects symlinks and hashes every mapped shard.
pub fn map_standalone_dir(dir: &Path) -> Result<Proof, BodyError> {
    let mut names = vec!["config.json".to_string()];
    let listed = std::fs::read_dir(dir).map_err(|e| BodyError::Sha(format!("{}: {e}", dir.display())))?;
    let mut shards = Vec::new();
    for entry in listed {
        let entry = entry.map_err(|e| BodyError::Sha(e.to_string()))?;
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.ends_with(".safetensors") {
            continue;
        }
        let kind = entry.file_type().map_err(|e| BodyError::Sha(format!("{name}: {e}")))?;
        if !kind.is_file() {
            return Err(BodyError::Sha(format!("{name}: symlink or non-regular shard refused")));
        }
        shards.push(name);
    }
    shards.sort();
    if shards.is_empty() {
        return Err(BodyError::Sha(format!("{}: no .safetensors shards found", dir.display())));
    }
    names.extend(shards);
    let mut files = Vec::with_capacity(names.len());
    for name in names {
        let path = dir.join(&name);
        let meta = std::fs::symlink_metadata(&path)
            .map_err(|e| BodyError::Sha(format!("{}: {e}", path.display())))?;
        if !meta.file_type().is_file() {
            return Err(BodyError::Sha(format!("{name}: symlink or non-regular file refused")));
        }
        let file = File::open(&path).map_err(|e| BodyError::Sha(format!("{}: {e}", path.display())))?;
        // SAFETY: read-only mapping of a validated regular file kept open during mapping.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| BodyError::Sha(format!("{}: {e}", path.display())))?;
        let sha256 = sha256_hex(&map);
        files.push(Proven { name, sha256, map });
    }
    Ok(Proof {
        dir: dir.to_path_buf(),
        form: "standalone".to_string(),
        files,
    })
}
