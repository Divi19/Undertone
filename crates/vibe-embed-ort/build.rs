fn main() {
    #[cfg(all(target_os = "macos", feature = "download-binaries"))]
    {
        // ort-sys's prebuilt macOS static archive references `___isPlatformVersionAtLeast`
        // from Apple's clang_rt.osx runtime library, which Rust's `-nodefaultlibs` omits.
        if let Ok(output) = std::process::Command::new("xcrun")
            .args(["clang", "--print-resource-dir"])
            .output()
            && output.status.success()
        {
            let res_dir = String::from_utf8_lossy(&output.stdout).trim().to_string();
            let darwin_lib = format!("{res_dir}/lib/darwin");
            println!("cargo:rustc-link-search=native={darwin_lib}");
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
        }
    }
}
