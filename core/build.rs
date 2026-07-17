fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=../proto/skysentry/v1/telemetry.proto");
    prost_build::compile_protos(&["../proto/skysentry/v1/telemetry.proto"], &["../proto"])?;
    Ok(())
}
