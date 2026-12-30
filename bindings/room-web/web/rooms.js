// Rooms kept in this browser (IndexedDB), one record each: { id, at, name,
// things (pictures as data URLs), path }.
let opened = null;

function database() {
  opened ??= new Promise((resolve, reject) => {
    const request = indexedDB.open("visloc-room", 1);
    request.onupgradeneeded = () => request.result.createObjectStore("rooms", { keyPath: "id" });
    request.onsuccess = () => {
      request.result.onclose = () => (opened = null);
      resolve(request.result);
    };
    request.onerror = () => reject(request.error);
  });
  opened.catch(() => (opened = null));
  return opened;
}

/** Runs `work` on the store; resolves once everything is on disk. */
async function transaction(access, work) {
  const db = await database();
  return new Promise((resolve, reject) => {
    const t = db.transaction("rooms", access), request = work(t.objectStore("rooms"));
    t.oncomplete = () => resolve(request?.result);
    t.onerror = t.onabort = () => reject(t.error ?? new Error("storage"));
  });
}

/** Every room, the newest first. */
export const list = async () => (await transaction("readonly", (s) => s.getAll())).sort((a, b) => b.at - a.at);

export async function add(room) {
  await transaction("readwrite", (s) => s.put(room));
  navigator.storage?.persist?.().catch(() => {}); // or the browser may drop them when space is short
}

/** Changes a room that is still there. */
export const change = (id, fields) => transaction("readwrite", (s) => {
  const request = s.get(id);
  request.onsuccess = () => request.result && s.put({ ...request.result, ...fields });
});

export const remove = (id) => transaction("readwrite", (s) => s.delete(id));
