fn main() {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set");
    println!("cargo:rustc-link-search=native={}", manifest_dir);
    println!("cargo:rustc-link-lib=dylib=bitsplit_cuda");
    println!("cargo:rerun-if-changed=bitsplit_cuda.lib");
    println!("cargo:rerun-if-changed=cuda_kernels.cu");
}
