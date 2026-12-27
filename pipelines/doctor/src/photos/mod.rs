//! Finds out why COLMAP left photos out: reads its `database.db` and its
//! `sparse/` models, without COLMAP.

mod checks;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use visloc_core::types::CameraModel;
use visloc_io::colmap::{
    parse_cameras_bin, parse_cameras_txt, parse_images_bin, parse_images_bin_names,
    parse_images_txt,
};

use crate::bag::corrupt;
use crate::sqlite;

pub use checks::diagnose_photos;

/// Why a COLMAP project cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum PhotoError {
    #[error("{0} has no COLMAP database.db and no sparse/ model")]
    NotAProject(PathBuf),
    #[error(
        "{path} holds photos ({count}), but neither a COLMAP database.db nor a sparse/ model: \
         run COLMAP on them first, then give the directory it wrote to"
    )]
    OnlyPhotos { path: PathBuf, count: usize },
    #[error("cannot read {path}: {message}")]
    Read { path: PathBuf, message: String },
}

impl PhotoError {
    fn read(path: &Path, error: impl ToString) -> Self {
        Self::Read {
            path: path.to_path_buf(),
            message: error.to_string(),
        }
    }
}

/// One photo in the database.
#[derive(Debug, Clone, PartialEq)]
struct Photo {
    name: String,
    camera: i64,
    /// `None` when its features were never extracted.
    features: Option<u64>,
    /// For a photo without a pose in the largest model: how many of its
    /// features match one that a 3D point of the model was made from.
    /// `None` when the model does not say.
    on_points: Option<u64>,
}

/// Two photos that were compared. `a` and `b` index [`Database::photos`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pair {
    a: usize,
    b: usize,
    /// Matches before the geometric check.
    matches: u64,
    /// Matches that one camera motion explains.
    inliers: u64,
    /// COLMAP's `TwoViewGeometry::ConfigurationType`.
    config: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CameraKind {
    model: i64,
    width: i64,
    height: i64,
}

/// What `database.db` says.
#[derive(Debug, Clone, Default)]
struct Database {
    /// In the order of their names, with numbers by value.
    photos: Vec<Photo>,
    cameras: HashMap<i64, CameraKind>,
    pairs: Vec<Pair>,
    /// Pairs with a geometric check on record, passed or not.
    checked: usize,
}

/// One reconstruction in `sparse/`.
#[derive(Debug, Clone)]
struct Model {
    /// `sparse/0`
    name: String,
    dir: PathBuf,
    /// The photos it has poses for.
    photos: HashSet<String>,
    points: u64,
}

/// The focal length that a model has for its photos.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Focal {
    /// The usual one, over the longer side of the photo.
    ratio: f64,
    /// Every photo has a camera of its own.
    own: bool,
}

/// A COLMAP project: a database, its models, or both.
#[derive(Debug, Clone)]
pub struct PhotoProject {
    database: Option<Database>,
    /// COLMAP wrote to the database and has not finished: its newest data is
    /// in a file beside it.
    unfinished: bool,
    /// The directory holding the models, if there is one.
    sparse: Option<PathBuf>,
    /// The largest first.
    models: Vec<Model>,
    /// Of the largest model; `None` if its lenses are fisheyes, or unknown.
    focal: Option<Focal>,
    /// Photos on disk that the database does not know.
    unknown_files: Vec<String>,
}

impl PhotoProject {
    /// Whether `path` looks like a COLMAP project: a `.db` file, or a
    /// directory with a `database.db` or a model in one of the usual places.
    pub fn is_one(path: &Path) -> bool {
        find(path).is_some()
    }

    /// Reads the project at `path`. It may be the `database.db` itself, or a
    /// directory laid out by COLMAP, by nerfstudio (`colmap/`) or by the 3DGS
    /// reference code (`distorted/`).
    pub fn open(path: &Path) -> Result<Self, PhotoError> {
        let Some((database_path, sparse)) = find(path) else {
            let mut files = Vec::new();
            list_photos(path, "", 0, &mut files);
            let path = path.to_path_buf();
            return Err(match files.len() {
                0 => PhotoError::NotAProject(path),
                count => PhotoError::OnlyPhotos { path, count },
            });
        };
        let unfinished = database_path.as_deref().is_some_and(|path| {
            let mut wal = path.as_os_str().to_owned();
            wal.push("-wal");
            fs::metadata(wal).is_ok_and(|m| m.len() > 0)
        });
        let models = match &sparse {
            Some(sparse) => read_models(sparse)?,
            None => Vec::new(),
        };
        let points = match models.first() {
            Some(best) if !unfinished => points_of(&best.dir)?,
            _ => HashMap::new(),
        };
        let focal = models.first().and_then(|best| focal_of(&best.dir));
        let database = match &database_path {
            Some(path) if !unfinished => {
                Some(Database::read(path, &points).map_err(|e| PhotoError::read(path, e))?)
            }
            _ => None,
        };
        let unknown_files = match (&database, &database_path) {
            (Some(database), Some(path)) => unknown_files(database, path),
            _ => Vec::new(),
        };
        Ok(Self {
            database,
            unfinished,
            sparse,
            models,
            focal,
            unknown_files,
        })
    }
}

fn has_model(dir: &Path) -> bool {
    dir.join("images.bin").is_file() || dir.join("images.txt").is_file()
}

/// The models in `dir`: itself, or its subdirectories.
fn model_dirs(dir: &Path) -> Vec<PathBuf> {
    if has_model(dir) {
        return vec![dir.to_path_buf()];
    }
    let entries = fs::read_dir(dir).into_iter().flatten().flatten();
    let mut dirs: Vec<PathBuf> = entries.map(|e| e.path()).filter(|p| has_model(p)).collect();
    dirs.sort_by_key(|d| natural_key(&file_name(d)));
    dirs
}

/// The database and the directory with the models, whichever there are.
fn find(path: &Path) -> Option<(Option<PathBuf>, Option<PathBuf>)> {
    if path.is_file() {
        if path.extension()? != "db" {
            return None;
        }
        let dir = path.parent().unwrap_or(Path::new(""));
        return Some((Some(path.to_path_buf()), models_beside(dir)));
    }
    let database_in = |dir: &Path| Some(dir.join("database.db")).filter(|d| d.is_file());
    for dir in [
        path.to_path_buf(),
        path.join("colmap"),
        path.join("distorted"),
    ] {
        if let Some(database) = database_in(&dir) {
            let sparse = Some(path.join("sparse")).filter(|d| d.is_dir());
            return Some((Some(database), models_beside(&dir).or(sparse)));
        }
    }
    let candidates = [
        path.to_path_buf(),
        path.join("sparse"),
        path.join("colmap/sparse"),
        path.join("distorted/sparse"),
    ];
    let sparse = candidates.into_iter().find(|d| !model_dirs(d).is_empty())?;
    // Some keep the database with the models, or in one of them.
    let mut near = model_dirs(&sparse);
    near.insert(0, sparse.clone());
    Some((near.iter().find_map(|d| database_in(d)), Some(sparse)))
}

/// The directory with the models that belong to a database in `dir`.
fn models_beside(dir: &Path) -> Option<PathBuf> {
    let sparse = dir.join("sparse");
    if sparse.is_dir() {
        return Some(sparse);
    }
    if !has_model(dir) {
        return (!model_dirs(dir).is_empty()).then(|| dir.to_path_buf());
    }
    // In `sparse/0`, the other models are beside it.
    let absolute = fs::canonicalize(dir).ok()?;
    let parent = absolute.parent().filter(|p| file_name(p) == "sparse");
    Some(match (parent, dir.parent()) {
        // Paths as they were given, where they can be.
        (Some(_), Some(parent)) if file_name(parent) == "sparse" => parent.to_path_buf(),
        (Some(parent), _) => parent.to_path_buf(),
        (None, _) => dir.to_path_buf(),
    })
}

fn file_name(path: &Path) -> String {
    let name = path.file_name().unwrap_or_default();
    name.to_string_lossy().into_owned()
}

/// Sorts `IMG_9` before `IMG_10`.
fn natural_key(name: &str) -> Vec<(String, u64, usize)> {
    let mut key = Vec::new();
    let mut rest = name;
    while !rest.is_empty() {
        let digits = rest.find(|c: char| c.is_ascii_digit());
        let (text, tail) = rest.split_at(digits.unwrap_or(rest.len()));
        let end = tail.find(|c: char| !c.is_ascii_digit());
        let (number, tail) = tail.split_at(end.unwrap_or(tail.len()));
        let value = match number {
            "" => 0,
            _ => number.parse().unwrap_or(u64::MAX),
        };
        key.push((text.to_owned(), value, number.len()));
        rest = tail;
    }
    key
}

/// `image_id1 * MAX_IMAGE_ID + image_id2`, as COLMAP packs a pair.
const MAX_IMAGE_ID: i64 = 2_147_483_647;

impl Database {
    /// `points`: the largest model's photos, see [`points_of`].
    fn read(path: &Path, points: &HashMap<String, Vec<bool>>) -> io::Result<Self> {
        let mut db = sqlite::Database::open(path)?;
        let tables = db.tables()?;
        let table = |name: &str| {
            tables
                .get(name)
                .copied()
                .ok_or_else(|| corrupt("a sqlite3 file, but not a COLMAP database"))
        };
        let mut damaged = false;

        let mut cameras = HashMap::new();
        // camera_id, model, width, height, params, prior_focal_length
        db.rows(table("cameras")?, &mut |_, row| {
            if let (Some(model), Some(width), Some(height)) =
                (row.integer(1), row.integer(2), row.integer(3))
            {
                let kind = CameraKind {
                    model,
                    width,
                    height,
                };
                cameras.insert(row.id, kind);
            }
        })?;

        let mut by_id = HashMap::new();
        // image_id, name, camera_id, ...
        db.rows(
            table("images")?,
            &mut |_, row| match (row.text(1), row.integer(2)) {
                (Some(name), Some(camera)) => {
                    by_id.insert(
                        row.id,
                        Photo {
                            name,
                            camera,
                            features: None,
                            on_points: None,
                        },
                    );
                }
                _ => damaged = true,
            },
        )?;
        // image_id, rows, cols, data
        db.rows(table("keypoints")?, &mut |_, row| {
            if let (Some(photo), Some(count)) = (by_id.get_mut(&row.id), row.integer(1)) {
                photo.features = Some(count.max(0) as u64);
            }
        })?;
        let mut photos: Vec<(i64, Photo)> = by_id.into_iter().collect();
        photos.sort_by_cached_key(|(id, photo)| (natural_key(&photo.name), *id));
        let index: HashMap<i64, usize> = photos
            .iter()
            .enumerate()
            .map(|(i, (id, _))| (*id, i))
            .collect();
        let ids: Vec<i64> = photos.iter().map(|(id, _)| *id).collect();
        let mut photos: Vec<Photo> = photos.into_iter().map(|(_, photo)| photo).collect();
        // The features of the largest model's photos, if they are the same as
        // the database's.
        let on_point: Vec<Option<&Vec<bool>>> = photos
            .iter()
            .map(|p| points.get(&p.name))
            .map(|features| features.filter(|f| f.contains(&true)))
            .collect();
        let comparable = photos
            .iter()
            .zip(&on_point)
            .all(|(p, f)| f.is_none_or(|f| p.features == Some(f.len() as u64)))
            && on_point.iter().any(Option::is_some);
        let names: Vec<String> = photos.iter().map(|p| p.name.clone()).collect();
        let mut hits: HashMap<usize, HashSet<u32>> = HashMap::new();

        let ends = |pair: i64| {
            let b = pair % MAX_IMAGE_ID;
            let a = index.get(&((pair - b) / MAX_IMAGE_ID))?;
            let b = index.get(&b)?;
            Some((*a.min(b), *a.max(b)))
        };
        let mut pairs: BTreeMap<(usize, usize), Pair> = BTreeMap::new();
        let empty = |(a, b)| Pair {
            a,
            b,
            matches: 0,
            inliers: 0,
            config: 0,
        };
        // pair_id, rows, cols, data
        db.rows(table("matches")?, &mut |_, row| {
            if let (Some(ends), Some(count)) = (ends(row.id), row.integer(1)) {
                pairs.entry(ends).or_insert_with(|| empty(ends)).matches = count.max(0) as u64;
            }
        })?;
        let mut checked = 0;
        // pair_id, rows, cols, data, config, ...
        db.rows(table("two_view_geometries")?, &mut |file, row| {
            let (Some(ends), Some(count)) = (ends(row.id), row.integer(1)) else {
                return;
            };
            checked += 1;
            let pair = pairs.entry(ends).or_insert_with(|| empty(ends));
            pair.inliers = count.max(0) as u64;
            // The matches can be deleted once they are checked.
            pair.matches = pair.matches.max(pair.inliers);
            match row.far_integer(file, 4) {
                Ok(config) => pair.config = config.unwrap_or(0),
                Err(_) => damaged = true,
            }
            let (out, posed) = match ends {
                (a, b) if points.contains_key(&names[a]) => (b, a),
                (a, b) => (a, b),
            };
            let (Some(on_point), false) = (on_point[posed], points.contains_key(&names[out]))
            else {
                return;
            };
            if !comparable || pair.inliers == 0 {
                return;
            }
            let Some(Ok(data)) = row.location(3).map(|l| l.read(file, usize::MAX)) else {
                damaged = true;
                return;
            };
            // Two feature numbers for each match, of the photo with the
            // smaller id first.
            let first = usize::from(ids[out] > ids[posed]);
            for pair in data.chunks_exact(8) {
                let number = |i: usize| {
                    let at = 4 * i;
                    u32::from_le_bytes([pair[at], pair[at + 1], pair[at + 2], pair[at + 3]])
                };
                if on_point.get(number(1 - first) as usize) == Some(&true) {
                    hits.entry(out).or_default().insert(number(first));
                }
            }
        })?;
        if comparable {
            for (i, photo) in photos.iter_mut().enumerate() {
                if !points.contains_key(&photo.name) {
                    photo.on_points = Some(hits.get(&i).map_or(0, |h| h.len() as u64));
                }
            }
        }
        if damaged || db.truncated {
            return Err(corrupt("the database is damaged or cut short"));
        }
        Ok(Self {
            photos,
            cameras,
            pairs: pairs.into_values().collect(),
            checked,
        })
    }
}

fn read_models(sparse: &Path) -> Result<Vec<Model>, PhotoError> {
    let base = file_name(sparse);
    let mut models = Vec::new();
    for dir in model_dirs(sparse) {
        let name = if dir == sparse {
            base.clone()
        } else {
            format!("{base}/{}", file_name(&dir))
        };
        let binary = dir.join("images.bin");
        let photos = if binary.is_file() {
            let bytes = fs::read(&binary).map_err(|e| PhotoError::read(&binary, e))?;
            let names = parse_images_bin_names(&bytes).map_err(|e| PhotoError::read(&binary, e))?;
            names.into_iter().map(|(_, name)| name).collect()
        } else {
            let path = dir.join("images.txt");
            let text = fs::read_to_string(&path).map_err(|e| PhotoError::read(&path, e))?;
            text_names(&text).into_iter().collect()
        };
        models.push(Model {
            name,
            photos,
            dir: dir.clone(),
            points: count_points(&dir).unwrap_or(0),
        });
    }
    // Stable: of equal ones the first stays first.
    models.sort_by_key(|m| std::cmp::Reverse((m.photos.len(), m.points)));
    Ok(models)
}

/// For each photo of a model, which of its features a 3D point was made from.
fn points_of(dir: &Path) -> Result<HashMap<String, Vec<bool>>, PhotoError> {
    let binary = dir.join("images.bin");
    let (frames, names) = if binary.is_file() {
        let error = |e| PhotoError::read(&binary, e);
        let bytes = fs::read(&binary).map_err(|e| PhotoError::read(&binary, e))?;
        let names = parse_images_bin_names(&bytes).map_err(error)?;
        let names = names.into_iter().map(|(_, name)| name).collect();
        (parse_images_bin(&bytes).map_err(error)?, names)
    } else {
        let path = dir.join("images.txt");
        let text = fs::read_to_string(&path).map_err(|e| PhotoError::read(&path, e))?;
        let frames = parse_images_txt(&text).map_err(|e| PhotoError::read(&path, e))?;
        (frames, text_names(&text))
    };
    let on_point = frames.into_iter().map(|frame| {
        let mut on_point = vec![false; frame.frame.keypoints.len()];
        for observation in &frame.observations {
            on_point[observation.keypoint_index] = true;
        }
        on_point
    });
    Ok(names.into_iter().zip(on_point).collect())
}

fn focal_of(dir: &Path) -> Option<Focal> {
    let (cameras, frames) = if dir.join("images.bin").is_file() {
        (
            parse_cameras_bin(&fs::read(dir.join("cameras.bin")).ok()?).ok()?,
            parse_images_bin(&fs::read(dir.join("images.bin")).ok()?).ok()?,
        )
    } else {
        let read = |name| fs::read_to_string(dir.join(name)).ok();
        (
            parse_cameras_txt(&read("cameras.txt")?).ok()?,
            parse_images_txt(&read("images.txt")?).ok()?,
        )
    };
    let ratios: HashMap<u64, f64> = cameras
        .iter()
        .filter(|c| {
            use CameraModel::*;
            matches!(
                c.model,
                Pinhole | SimplePinhole | SimpleRadial | Radial | OpenCv | FullOpenCv
            )
        })
        .filter_map(|c| {
            let side = c.width.max(c.height).max(1);
            Some((c.id, c.params.first()? / f64::from(side)))
        })
        .collect();
    let used: Vec<u64> = frames.iter().map(|f| f.frame.camera_id).collect();
    let mut focals: Vec<f64> = used
        .iter()
        .filter_map(|id| ratios.get(id).copied())
        .collect();
    if focals.is_empty() || focals.len() < used.len() {
        return None;
    }
    let distinct: HashSet<&u64> = used.iter().collect();
    Some(Focal {
        ratio: crate::recording::median(&mut focals),
        own: used.len() > 1 && distinct.len() == used.len(),
    })
}

/// The names in an `images.txt`: two lines for each image, the second one its
/// points and possibly empty.
fn text_names(text: &str) -> Vec<String> {
    let mut lines = text.lines().filter(|line| !line.starts_with('#'));
    let mut names = Vec::new();
    while let Some(line) = lines.next() {
        // IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
        let name = line.trim().splitn(10, ' ').nth(9);
        if let Some(name) = name {
            names.push(name.to_owned());
            lines.next();
        }
    }
    names
}

fn count_points(dir: &Path) -> Option<u64> {
    let binary = dir.join("points3D.bin");
    if binary.is_file() {
        let head = crate::bag::read_at(&mut fs::File::open(binary).ok()?, 0, 8).ok()?;
        return Some(u64::from_le_bytes(head.try_into().ok()?));
    }
    let text = fs::read_to_string(dir.join("points3D.txt")).ok()?;
    let points = text
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    Some(points.count() as u64)
}

/// The photos beside the database that are not in it, if the directory they
/// are in can be told.
fn unknown_files(database: &Database, path: &Path) -> Vec<String> {
    let dir = path.parent().unwrap_or(Path::new(""));
    let known: HashSet<&str> = database.photos.iter().map(|p| p.name.as_str()).collect();
    for root in [dir.to_path_buf(), dir.join("..")] {
        for name in ["images", "input"] {
            let mut files = Vec::new();
            list_photos(&root.join(name), "", 0, &mut files);
            let found = files.iter().filter(|f| known.contains(f.as_str())).count();
            // Another directory, or photos renamed since.
            if found == 0 || 2 * found < known.len() {
                continue;
            }
            files.retain(|f| !known.contains(f.as_str()));
            files.sort_by_cached_key(|f| natural_key(f));
            return files;
        }
    }
    Vec::new()
}

fn list_photos(dir: &Path, prefix: &str, depth: usize, out: &mut Vec<String>) {
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        // macOS leaves `._IMG_1.jpg` files, which are not photos.
        if name.starts_with('.') {
            continue;
        }
        let (path, name) = (entry.path(), format!("{prefix}{name}"));
        if path.is_dir() {
            if depth < 4 {
                list_photos(&path, &format!("{name}/"), depth + 1, out);
            }
            continue;
        }
        let extension = path.extension().unwrap_or_default().to_string_lossy();
        let extension = extension.to_ascii_lowercase();
        if ["jpg", "jpeg", "png", "tif", "tiff", "bmp"].contains(&extension.as_str()) {
            out.push(name);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_sort_by_value() {
        let mut names = ["b1", "a10.jpg", "a9.jpg", "a", "a09.jpg"];
        names.sort_by_key(|n| natural_key(n));
        assert_eq!(names, ["a", "a9.jpg", "a09.jpg", "a10.jpg", "b1"]);
    }

    #[test]
    fn names_in_a_text_model() {
        let text = "# comment\n1 1 0 0 0 0 0 0 1 my photo.jpg\n\n2 1 0 0 0 0 0 0 1 b.jpg\n1 2 -1\n";
        let names = text_names(text);
        assert_eq!(names, ["my photo.jpg", "b.jpg"]);
    }
}
