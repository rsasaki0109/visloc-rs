// What to do while the floor or the ceiling is not known yet. Distances come
// from corners seen from different places: a bare ceiling has none, and a phone
// that only turns gives none.

/** Radians over the horizon beyond which a ceiling fills the picture. */
export const TOO_HIGH = 0.8;
/** Metres the phone should have moved about. */
export const MOVED = 0.5;

/** The widest distance between the last places of a path, [x, y] each. */
export function spread(path, last = 60) {
  const recent = path.slice(-last), of = (k) => recent.map((p) => p[k]);
  return recent.length ? Math.hypot(Math.max(...of(0)) - Math.min(...of(0)), Math.max(...of(1)) - Math.min(...of(1))) : 0;
}

/** The key of the text to show: `up` is the camera's angle over the horizon,
 * `moved` a path's spread, `floor` and `ceiling` whether they are known. */
export function levelHint({ up, moved, floor, ceiling }) {
  if (!ceiling && up > TOO_HIGH) return "tooHigh";
  if (moved < MOVED) return "move";
  return floor ? "ceilingMissing" : ceiling ? "floorMissing" : "levels";
}

/** The keys of what a recording without a plan lacked: at least one. */
export function lacking({ moved, floor, ceiling }) {
  const lacks = [moved < MOVED && "lackMoved", !floor && "lackFloor", !ceiling && "lackCeiling"].filter(Boolean);
  return lacks.length ? [...lacks, "lackWalls"] : ["lackWalls"];
}
