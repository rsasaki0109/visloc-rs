//! RF-DETR Seg through ONNX Runtime on a real photo. Needs the
//! `onnx-inference` feature, the model, a photo with a person in it and the
//! ONNX Runtime library, so it is ignored by default:
//!
//! ```text
//! curl -L -o rf-detr-seg-small.onnx \
//!   https://huggingface.co/Younicorn/rf-detr-seg-small-ONNX/resolve/main/onnx/model.onnx
//! ORT_DYLIB_PATH=/path/to/libonnxruntime.so VISLOC_PEOPLE_ONNX=rf-detr-seg-small.onnx \
//!   VISLOC_PEOPLE_IMAGE=photo.jpg \
//!   cargo test -p visloc-objects --features onnx-inference --test people_mask -- --ignored --nocapture
//! ```
#![cfg(feature = "onnx-inference")]

use visloc_objects::{PeopleSegmenter, RgbImage};

#[test]
#[ignore = "needs an RF-DETR Seg model, a photo of a person and the ONNX Runtime library"]
fn finds_the_person_and_nobody_in_an_empty_image() {
    let model = std::env::var("VISLOC_PEOPLE_ONNX").expect("VISLOC_PEOPLE_ONNX");
    let path = std::env::var("VISLOC_PEOPLE_IMAGE").expect("VISLOC_PEOPLE_IMAGE");
    let photo = image::open(&path).expect("image").to_rgb8();
    let (width, height) = (photo.width() as usize, photo.height() as usize);
    let image = RgbImage::new(width, height, photo.into_raw()).unwrap();
    let mut segmenter = PeopleSegmenter::load_from_path(&model, Default::default()).expect("model");
    let mask = segmenter.mask(&image).expect("inference");
    assert_eq!(mask.len(), width * height);
    let share = mask.iter().filter(|&&m| m).count() as f64 / mask.len() as f64;
    println!("{:.2}% of {path} masked", 100.0 * share);
    assert!(share > 0.001 && share < 0.9);

    let grey = RgbImage::from_gray(640, 480, &[128; 640 * 480]).unwrap();
    assert!(!segmenter.mask(&grey).expect("inference").contains(&true));
}
