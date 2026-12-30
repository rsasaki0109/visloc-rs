// The last finished splat, kept in this browser (IndexedDB) and nowhere else:
// a phone may unload the page while another app is in front, which would lose
// it. Each new one replaces the one before.

const [STORE, ABOUT, FILES] = ["last", "about", "files"];

function open() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open("visloc-splat", 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

/** Runs `work(store)` in one transaction; resolves to its request's result. */
async function transact(mode, work) {
  const db = await open();
  try {
    return await new Promise((resolve, reject) => {
      const t = db.transaction(STORE, mode);
      const request = work(t.objectStore(STORE));
      t.oncomplete = () => resolve(request?.result);
      t.onerror = t.onabort = () => reject(t.error);
    });
  } finally {
    db.close();
  }
}

/** Keeps a splat: `files` `{ ply, splat }`, and `about` it `{ info, view }`. */
export function keep(files, about) {
  return transact("readwrite", (store) => {
    store.put({ ...about, at: Date.now() }, ABOUT);
    store.put(files, FILES);
  });
}

/** What is kept, `{ info, view, at }` without the files, or null. */
export async function kept() {
  try {
    return (await transact("readonly", (store) => store.get(ABOUT))) ?? null;
  } catch {
    return null; // private browsing, or no storage
  }
}

export const keptFiles = () => transact("readonly", (store) => store.get(FILES));
