// SPDX-License-Identifier: Apache-2.0
// Compiles clean-room Apache-2.0 GLSL compute shaders (src/vk/shaders) to SPIR-V with glslc,
// compiles the macOS Metal bridge on Apple Silicon, and generates the Inkling F32 map.
// Override the shader compiler with GLSLC=/path/to/glslc.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

const TARGET_ENV: &str = "--target-env=vulkan1.3";

fn glslc() -> String {
    let bin = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".to_string());
    match Command::new(&bin).arg("--version").output() {
        Ok(o) if o.status.success() => bin,
        Ok(o) => panic!(
            "kith-incubator: glslc ({bin}) failed `--version`: {}\n\
             Install shaderc or set GLSLC=/path/to/glslc.",
            String::from_utf8_lossy(&o.stderr)
        ),
        Err(e) => panic!(
            "kith-incubator: glslc not found ({bin}: {e}).\n\
             Install shaderc (macOS: `brew install shaderc`; Linux: `apt install glslc`) or set GLSLC."
        ),
    }
}

fn probe_ext(glslc: &str, out_dir: &Path, name: &str, body: &str, ext: &str) -> bool {
    let path = out_dir.join(format!("probe_{name}.comp"));
    std::fs::write(&path, body).unwrap();
    let out = Command::new(glslc)
        .args(["-o", "-", "-fshader-stage=compute", TARGET_ENV])
        .arg(&path)
        .output()
        .unwrap_or_else(|e| panic!("kith-incubator: glslc probe for {ext} failed to run: {e}"));
    let stderr = String::from_utf8_lossy(&out.stderr);
    out.status.success() && !stderr.contains(&format!("extension not supported: {ext}"))
}

fn git(root: &Path, args: &[&str]) -> Option<String> {
    let o = Command::new("git").arg("-C").arg(root).args(args).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string()).filter(|s| !s.is_empty())
}

fn embed_git_sha(root: &Path) {
    let head = git(root, &["rev-parse", "HEAD"]);
    let dirty = head.is_some() && git(root, &["status", "--porcelain"]).is_some();
    let sha = match head {
        Some(h) if dirty => format!("{h}-dirty"),
        Some(h) => h,
        None => "unknown".to_string(),
    };
    println!("cargo:rustc-env=INCUBATOR_GIT_SHA={sha}");
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=Cargo.toml");
}

fn compile_vk_shaders(glslc: &str, root: &Path) {
    let dir = root.join("src/vk/shaders");
    println!("cargo:rerun-if-changed=src/vk/shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());

    let coopmat = probe_ext(
        glslc,
        &out_dir,
        "coopmat",
        "#version 450\n#extension GL_KHR_cooperative_matrix : require\n#extension GL_KHR_memory_scope_semantics : require\nlayout(local_size_x = 32) in;\nvoid main() {}\n",
        "GL_KHR_cooperative_matrix",
    );
    let bf16 = probe_ext(
        glslc,
        &out_dir,
        "bf16",
        "#version 450\n#extension GL_EXT_bfloat16 : require\nlayout(local_size_x = 1) in;\nvoid main() { bfloat16_t x = bfloat16_t(0.0); }\n",
        "GL_EXT_bfloat16",
    );
    let cm_bf16 = coopmat && bf16;

    const DP: [&str; 16] = [
        "nano_ops", "mm", "mm_f16", "elt", "rows", "acc", "sitstep", "skinny", "thin",
        "grouped", "grouped_mm", "grouped_dw", "head", "expert_fold", "attn_tile", "attn_tile_bwd",
    ];
    let plain = [
        "sconv", "nano_ops", "mm", "mm_f16", "elt", "rows", "acc", "sitstep", "skinny", "thin",
        "grouped", "grouped_mm", "grouped_dw", "head", "expert_fold", "cvt16",
        "attn_tile", "attn_tile_bwd", "matmul_bf16u16_f32",
        "glimmer_bf16_mm_t_skinny", "glimmer_bf16_mm_dx_skinny", "glimmer_bf16_mm_dx_reduce",
        "glimmer_bf16_mm_t_tile", "glimmer_bf16_mm_dx_tile",
        "glimmer_head_softcap_argmax", "glimmer_head_loss_stats", "glimmer_head_loss_grad",
        "glimmer_head_softcap_partial", "glimmer_head_softcap_reduce",
        "glimmer_head_stats_partial", "glimmer_head_stats_reduce",
        "glimmer_head_grad_dense", "glimmer_head_grad_sparse",
        "glimmer_head_ce_kl",
        "glimmer_head_topk",
        "glimmer_attn_fwd", "glimmer_attn_bwd_dq", "glimmer_attn_bwd_dkv",
        "glimmer_f32_mm", "glimmer_f32_mm_skinny", "glimmer_adamw", "glimmer_sum_sq",
        "glimmer_adafactor_row_stats", "glimmer_adafactor_col_stats",
        "glimmer_adafactor_factors", "glimmer_adafactor_urms",
        "glimmer_adafactor_clip", "glimmer_adafactor_step_bf16",
        "df2_mm", "df2_rms", "df2_rms_dw", "df2_conv", "df2_qk", "df2_soft", "df2_dsoft",
        "df2_blk", "df2_swiglu", "df2_axpy", "df2_loss", "df2_topk", "df2_sel", "df2_sel_cb_bwd",
        "df2_adamw", "df2_sumsq",
    ];

    let mut jobs: Vec<(String, String, bool)> = Vec::new();
    for name in plain {
        jobs.push((name.to_string(), name.to_string(), false));
    }
    for name in DP {
        jobs.push((name.to_string(), format!("{name}_dp"), true));
    }
    for name in ["df2_mm_cm_f16"] {
        let out = out_dir.join(format!("{name}.spv"));
        if !coopmat {
            std::fs::write(&out, []).unwrap();
        } else {
            jobs.push((name.to_string(), name.to_string(), false));
        }
    }
    for name in [
        "attn_cm",
        "attn_cm_bwd",
        "mm_cm_bf16",
        "glimmer_bf16_mm_t_cm",
        "glimmer_bf16_mm_dx_cm",
        "df2_mm_cm",
    ] {
        let out = out_dir.join(format!("{name}.spv"));
        if !cm_bf16 {
            std::fs::write(&out, []).unwrap();
        } else {
            jobs.push((name.to_string(), name.to_string(), false));
        }
    }

    let queue = Arc::new(Mutex::new((0..jobs.len()).collect::<Vec<_>>()));
    let errs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let jobs = Arc::new(jobs);
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let handles: Vec<_> = (0..threads)
        .map(|_| {
            let (queue, errs, jobs) = (queue.clone(), errs.clone(), jobs.clone());
            let (glslc, dir, out_dir) = (glslc.to_string(), dir.clone(), out_dir.clone());
            std::thread::spawn(move || loop {
                let Some(i) = queue.lock().unwrap().pop() else { break };
                let (src_name, out_name, dp) = &jobs[i];
                let src = dir.join(format!("{src_name}.comp"));
                let mut cmd = Command::new(&glslc);
                cmd.arg("-fshader-stage=compute").arg(TARGET_ENV).arg("-O");
                if *dp {
                    cmd.arg("-DDENORM_PRESERVE=1");
                }
                let res = cmd.arg(&src).arg("-o").arg(out_dir.join(format!("{out_name}.spv"))).output();
                match res {
                    Ok(o) if o.status.success() && o.stderr.is_empty() => {}
                    Ok(o) => errs.lock().unwrap().push(format!(
                        "{src_name} -> {out_name} failed (exit {:?}):\n{}",
                        o.status.code(),
                        String::from_utf8_lossy(&o.stderr)
                    )),
                    Err(e) => errs.lock().unwrap().push(format!("{src_name}: glslc did not run: {e}")),
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("kith-incubator: glslc worker panicked");
    }
    let errs = errs.lock().unwrap();
    if !errs.is_empty() {
        panic!("kith-incubator: {} shader(s) failed to compile:\n\n{}", errs.len(), errs.join("\n"));
    }
}

fn compile_metal_bridge(root: &Path) {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let src = root.join("src/metal/metal_bridge.m");
    println!("cargo:rerun-if-changed=src/metal/metal_bridge.m");
    println!("cargo:rerun-if-changed=src/metal/shaders/incubator.metal");
    println!("cargo:rerun-if-changed=src/metal/shaders/fitq2_pmfast32.metal");
    println!("cargo:rerun-if-changed=src/metal/shaders/fitq2_pmsplit_fast.metal");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let obj = out_dir.join("metal_bridge.o");
    let lib = out_dir.join("libincubator_metal_bridge.a");
    let cc = Command::new("clang")
        .args(["-ObjC", "-fobjc-arc", "-O2", "-Wall", "-Werror", "-c"])
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .output()
        .expect("kith-incubator: failed to run clang on metal_bridge.m");
    if !cc.status.success() {
        panic!("kith-incubator: clang metal_bridge.m failed:\n{}", String::from_utf8_lossy(&cc.stderr));
    }
    let ar = Command::new("ar")
        .args(["rcs"])
        .arg(&lib)
        .arg(&obj)
        .output()
        .expect("kith-incubator: failed to run ar on libincubator_metal_bridge.a");
    if !ar.status.success() {
        panic!("kith-incubator: ar failed:\n{}", String::from_utf8_lossy(&ar.stderr));
    }
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=incubator_metal_bridge");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Accelerate");
}

fn inkling2_f32_map(root: &Path) {
    let path = root.join("config/inkling2_f32_map.json");
    println!("cargo:rerun-if-changed=config/inkling2_f32_map.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("kith-incubator: {}: {e}", path.display()));
    let map: serde_json::Value =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("kith-incubator: {} does not parse: {e}", path.display()));
    let strs = |v: &serde_json::Value, at: &str| -> Vec<String> {
        v.as_array()
            .unwrap_or_else(|| panic!("kith-incubator: inkling2_f32_map.json {at}: not a list"))
            .iter()
            .map(|x| x.as_str().unwrap_or_else(|| panic!("kith-incubator: inkling2_f32_map.json {at}: not a string")).to_string())
            .collect()
    };
    let patterns = strs(&map["f32_keep_patterns"], "f32_keep_patterns");
    assert!(!patterns.is_empty(), "kith-incubator: inkling2_f32_map.json names no pattern");
    for (i, p) in patterns.iter().enumerate() {
        assert!(!p.is_empty(), "kith-incubator: empty pattern");
        assert!(!patterns[..i].contains(p), "kith-incubator: duplicate pattern {p}");
        assert!(p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.'), "kith-incubator: bad regex char in {p}");
    }
    let fold = &map["f32_layer_restore"];
    let layers: Vec<u64> = fold["layers"]
        .as_array()
        .expect("f32_layer_restore.layers")
        .iter()
        .map(|x| x.as_u64().expect("layer u64"))
        .collect();
    assert!(!layers.is_empty(), "kith-incubator: f32_layer_restore names no layer");
    let tml = fold["tml_tensor"].as_str().expect("f32_layer_restore.tml_tensor");
    assert!(tml.contains("{layer}"), "kith-incubator: tml_tensor missing {{layer}}");
    let restore = fold["restore_key"].as_str().expect("f32_layer_restore.restore_key");

    let mut gen = String::from("// @generated by build.rs from config/inkling2_f32_map.json
");
    writeln!(gen, "pub const PATTERNS: [&str; {}] = {:?};", patterns.len(), patterns).unwrap();
    writeln!(gen, "pub const F32_FOLD_LAYERS: [usize; {}] = {:?};", layers.len(), layers).unwrap();
    writeln!(gen, "pub const F32_FOLD_TML: &str = {tml:?};").unwrap();
    writeln!(gen, "pub const F32_FOLD_RESTORE_KEY: &str = {restore:?};").unwrap();
    std::fs::write(PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("inkling2_f32_map.rs"), gen).unwrap();
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    println!("cargo:rerun-if-changed=build.rs");
    embed_git_sha(&root);
    inkling2_f32_map(&root);
    let glslc = glslc();
    compile_vk_shaders(&glslc, &root);
    compile_metal_bridge(&root);
}
