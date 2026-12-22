// Compresses the looks' pictures. On the page itself, toBlob would wait for an
// idle moment, which is rare while the 3D view is drawn.
// Message in: { id, image: ImageBitmap }; out: { id, blob } (null: failed).
const canvas = new OffscreenCanvas(1, 1), context = canvas.getContext("2d");
let queue = Promise.resolve();
onmessage = ({ data: { id, image } }) => {
  queue = queue.then(async () => {
    [canvas.width, canvas.height] = [image.width, image.height];
    context.drawImage(image, 0, 0);
    image.close();
    postMessage({ id, blob: await canvas.convertToBlob({ type: "image/jpeg", quality: 0.88 }) });
  }).catch(() => postMessage({ id, blob: null }));
};
