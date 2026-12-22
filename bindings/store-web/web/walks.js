// Walks kept in this browser (IndexedDB): the map, names and sales in one
// record, the products' pictures in another, so that a new name does not
// write the pictures again.
let opened = null;

function database() {
  opened ??= new Promise((resolve, reject) => {
    const request = indexedDB.open("visloc-store", 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore("walks", { keyPath: "id" });
      request.result.createObjectStore("pictures", { keyPath: "id" });
    };
    request.onsuccess = () => {
      request.result.onclose = () => (opened = null);
      resolve(request.result);
    };
    request.onerror = () => reject(request.error);
  });
  opened.catch(() => (opened = null));
  return opened;
}

/** Runs `work` on both stores; resolves once everything is on disk. */
async function transaction(access, work) {
  const db = await database();
  return new Promise((resolve, reject) => {
    const t = db.transaction(["walks", "pictures"], access), request = work(t.objectStore("walks"), t.objectStore("pictures"));
    t.oncomplete = () => resolve(request?.result);
    t.onerror = t.onabort = () => reject(t.error ?? new Error("storage"));
  });
}

/** Every walk without its pictures, the newest first. */
export async function list() {
  return (await transaction("readonly", (walks) => walks.getAll())).sort((a, b) => b.at - a.at);
}

/** Canvases (or null) as JPEGs in one buffer. Not with toBlob, which waits for
 * an idle moment: a second a picture while the 3D view is drawn. */
function pack(crops) {
  const parts = crops.map((c) => (c ? Uint8Array.from(atob(c.toDataURL("image/jpeg", 0.9).split(",")[1]), (x) => x.charCodeAt(0)) : new Uint8Array(0)));
  const data = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
  let at = 0;
  for (const p of parts) {
    data.set(p, at);
    at += p.length;
  }
  return { sizes: parts.map((p) => p.length), data: data.buffer };
}

export async function add(walk, crops) {
  const pictures = { id: walk.id, ...pack(crops) };
  await transaction("readwrite", (walks, store) => {
    walks.put(walk);
    store.put(pictures);
  });
  navigator.storage?.persist?.().catch(() => {}); // or the browser may drop them when space is short
}

/** Changes a walk that is still there. */
export const change = (id, fields) => transaction("readwrite", (walks) => {
  const request = walks.get(id);
  request.onsuccess = () => request.result && walks.put({ ...request.result, ...fields });
});

export const remove = (id) => transaction("readwrite", (walks, pictures) => {
  walks.delete(id);
  pictures.delete(id);
});

/** Every product's picture, a canvas or null. */
export async function pictures(id) {
  const { sizes, data } = await transaction("readonly", (_, store) => store.get(id));
  const crops = [];
  let at = 0;
  for (const size of sizes) {
    let c = null;
    if (size) {
      const image = await createImageBitmap(new Blob([new Uint8Array(data, at, size)], { type: "image/jpeg" }));
      c = document.createElement("canvas");
      [c.width, c.height] = [image.width, image.height];
      c.getContext("2d").drawImage(image, 0, 0);
      image.close();
    }
    crops.push(c);
    at += size;
  }
  return crops;
}
