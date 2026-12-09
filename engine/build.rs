fn main() {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set");
    println!("cargo:rustc-link-search=native={}", manifest_dir);
    println!("cargo:rustc-link-lib=dylib=engine_cuda");
    println!("cargo:rerun-if-changed=engine_cuda.cu");
    println!("cargo:rerun-if-changed=engine_cuda.lib");
}
