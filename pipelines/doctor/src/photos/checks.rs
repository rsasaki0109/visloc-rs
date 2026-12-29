use std::collections::{HashMap, HashSet};

use super::{Database, Model, Pair, PhotoProject};
use crate::report::{Report, Severity};

/// Fewer matches than this and COLMAP's mapper ignores the pair
/// (`Mapper.min_num_matches`).
const LINK: u64 = 15;
/// Matches that the mapper needs to pose a photo
/// (`Mapper.abs_pose_min_num_inliers`).
const POSE: u64 = 30;
/// Matches that it needs in the pair it starts from
/// (`Mapper.init_min_num_inliers`).
const START: u64 = 100;
/// A photo with fewer features than this hardly matches anything. COLMAP posed
/// photos of white office walls with 116; blurred ones had up to 66.
const FEW_FEATURES: u64 = 100;
/// Focal lengths over the longer side of the photo that lenses have, fisheyes
/// aside: views of 118 to 6 degrees. Phones have 0.35 and more.
const FOCAL: std::ops::Range<f64> = 0.3..10.0;
const ONE_CAMERA: &str = "extract the features into a new database with --ImageReader.single_camera 1, then match and map again";

/// Runs every check on a COLMAP project.
pub fn diagnose_photos(project: &PhotoProject) -> Report {
    let mut report = Report::default();
    model_checks(project, &mut report);
    if project.unfinished {
        report.error(
            "database-unfinished",
            "The database is not finished",
            "a non-empty database.db-wal lies beside it: COLMAP is still running, or was killed",
            "Wait for COLMAP to end. If it was killed, run `sqlite3 database.db \"PRAGMA wal_checkpoint(TRUNCATE);\"`, or the last COLMAP step again.",
        );
    } else if let Some(database) = &project.database {
        database_checks(project, database, &mut report);
    } else {
        report.skipped(
            "database",
            "No database to check",
            "the reasons why photos are left out are in COLMAP's database.db, which is not here",
        );
    }
    report.sort();
    report
}

fn photos(count: usize) -> String {
    format!("{count} photo{}", if count == 1 { "" } else { "s" })
}

fn model_checks(project: &PhotoProject, report: &mut Report) {
    let Some(best) = project.models.first() else {
        return;
    };
    which_model(project, best, report);
    if let Some(focal) = project.focal.filter(|f| !FOCAL.contains(&f.ratio)) {
        let view = 2.0 * (0.5 / focal.ratio.max(0.0)).atan().to_degrees();
        let fix = if focal.own {
            format!("If one camera at one zoom took the photos, {ONE_CAMERA}: each has a focal length of its own now. If it stays like this, try the newest COLMAP.")
        } else {
            "If you know the focal length, give it with --ImageReader.camera_params and keep it with --Mapper.ba_refine_focal_length 0. Otherwise take photos from more different places.".into()
        };
        report.error(
            "focal-length",
            "COLMAP found a focal length that hardly any lens has",
            format!(
                "in {} it is usually {:.2} times the longer side of the photo, a view of {view:.0} degrees; the shape of the scene is most likely wrong too, even if every photo has a pose",
                best.name,
                focal.ratio.max(0.0),
            ),
            format!("{fix} For a fisheye lens, set --ImageReader.camera_model OPENCV_FISHEYE."),
        );
    }
}

/// Whether the model to use is where tools look for it.
fn which_model(project: &PhotoProject, best: &Model, report: &mut Report) {
    let others = &project.models[1..];
    let first_is_best = best.name.ends_with("/0");
    // Smaller models of the same photos are of no use, but do no harm.
    let leftover = |m: &Model| m.photos.is_subset(&best.photos);
    if others.is_empty() || (first_is_best && others.iter().all(leftover)) {
        return;
    }
    let sizes: Vec<String> = project
        .models
        .iter()
        .take(6)
        .map(|m| format!("{} has {}", m.name, photos(m.photos.len())))
        .collect();
    let more = project.models.len() - sizes.len();
    let mut evidence = sizes.join(", ");
    if more > 0 {
        evidence += &format!(", and {more} more");
    }
    // Two common photos fix the scale; COLMAP wants three.
    let common = |m: &&Model| m.photos.intersection(&best.photos).count();
    let merge = others.iter().find(|m| common(m) >= 3 && !leftover(m)).map(|m| {
        format!(
            " {} shares {} with it: `colmap model_merger` can join them; run `colmap bundle_adjuster` on the result.",
            m.name,
            photos(common(&m)),
        )
    });
    let merge = merge.unwrap_or_default();
    if first_is_best {
        report.warning(
            "models-split",
            format!("The scene fell into {} models", project.models.len()),
            evidence,
            format!("Use {}, the largest.{merge}", best.name),
        );
    } else {
        report.error(
            "model-choice",
            format!(
                "Of {} models, the first is not the one to use",
                project.models.len()
            ),
            evidence,
            format!(
                "Use {}. Many tools take sparse/0 without looking, so give them this one, or swap the two directories.{merge}",
                best.name
            ),
        );
    }
}

/// Photos of the same fate, by index.
struct Group {
    members: Vec<usize>,
    /// The most matches that any of them has with a photo of the model.
    best_link: u64,
    /// The most features of any of them that match a 3D point of the model;
    /// without a model, the same as `best_link`.
    support: u64,
}

struct Graph<'a> {
    db: &'a Database,
    /// Photos that have a pose in the largest model.
    main: Vec<bool>,
    /// The largest model's name.
    main_name: String,
}

fn database_checks(project: &PhotoProject, db: &Database, report: &mut Report) {
    let count = db.photos.len();
    if count == 0 {
        report.error(
            "photos-missing",
            "The database has no photos",
            "its images table is empty",
            "Run `colmap feature_extractor`, and check --image_path.",
        );
        return;
    }
    if !project.unknown_files.is_empty() {
        let files = &project.unknown_files;
        report.warning(
            "photos-not-read",
            format!("{} not in the database", photos(files.len())),
            format!("{} on disk", list(files.iter().map(String::as_str))),
            "Run `colmap feature_extractor` and the matcher again. If they stay out, COLMAP could not read them: look in its log.",
        );
        report.findings.last_mut().unwrap().images = files.clone();
    }
    let raw = db.photos.iter().all(|p| p.features.unwrap_or(0) == 0);
    let unmatched = db.pairs.is_empty();
    let unverified = db.checked == 0 && db.pairs.iter().any(|p| p.matches >= LINK);
    // Published projects often come with an emptied database. Nothing is
    // missing when every photo has a pose.
    let whole = |m: &&Model| db.photos.iter().all(|p| m.photos.contains(&p.name));
    if let (true, Some(best)) = (
        raw || unmatched || unverified,
        project.models.first().filter(whole),
    ) {
        report.skipped(
            "matches",
            "No matches to check",
            "the database is without features or checked matches, but every photo in it has a pose",
        );
        report.ok(
            "photos",
            "Photos",
            format!("all {count} are in {}, {} points", best.name, best.points),
        );
        return;
    }
    if raw {
        report.error(
            "features-missing",
            "No features",
            format!("none of the {} has any", photos(count)),
            "Run `colmap feature_extractor`. If it ran, its masks may cover everything.",
        );
        return;
    }
    if unmatched {
        report.error(
            "matches-missing",
            "The photos were never compared",
            "the matches table is empty",
            "Run `colmap exhaustive_matcher`, or `colmap sequential_matcher` for the frames of a video.",
        );
        return;
    }
    if unverified {
        report.error(
            "matches-unverified",
            "The matches were never checked geometrically",
            "there are matches, but the two_view_geometries table is empty; the mapper only uses the latter",
            "Run `colmap geometric_verifier`, or the matcher again. After importing matches, use `colmap matches_importer`.",
        );
        return;
    }

    let posed = |i: usize, m: &Model| m.photos.contains(&db.photos[i].name);
    let best = project.models.first();
    if let Some(best) = best {
        let known = (0..count).filter(|&i| posed(i, best)).count();
        if 2 * known < best.photos.len() {
            report.error(
                "model-other-database",
                "The model is not from this database",
                format!(
                    "{} of the {} in {} are in the database",
                    known,
                    photos(best.photos.len()),
                    best.name
                ),
                "Give the database and the model of the same run.",
            );
            return;
        }
    }
    let main: Vec<bool> = match best {
        Some(best) => (0..count).map(|i| posed(i, best)).collect(),
        None => {
            // Without a model, what the mapper could reach.
            let groups = components(db, &vec![true; count]);
            let largest = groups.iter().max_by_key(|g| g.len());
            let mut main = vec![false; count];
            for &i in largest.into_iter().flatten() {
                main[i] = true;
            }
            main
        }
    };
    let graph = Graph {
        db,
        main,
        main_name: best.map_or("the largest connected part".into(), |m| m.name.clone()),
    };
    let covered = graph.main.iter().filter(|&&m| m).count();
    if best.is_none() {
        no_model(project, db, report);
    }
    if let Some(best) = best {
        early_stop(&graph, best, report);
    }
    // The database is in order; what follows is about single photos.
    let rest = few_features(&graph, report);
    if !broken_sequence(&graph, project, report) {
        left_out(&graph, rest, project, report);
    }
    let share = covered as f64 / count as f64;
    geometry(db, report);
    cameras(db, share, report);
    if covered == count {
        let points = best.map_or(String::new(), |m| format!(", {} points", m.points));
        report.ok(
            "photos",
            "Photos",
            format!("all {count} are in {}{points}", graph.main_name),
        );
    } else {
        report.ok(
            "photos",
            "Photos",
            format!("{covered} of {count} are in {}", graph.main_name),
        );
    }
}

/// Connected parts of the photos that `within` selects.
fn components(db: &Database, within: &[bool]) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..db.photos.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for pair in &db.pairs {
        if pair.inliers >= LINK && within[pair.a] && within[pair.b] {
            let (a, b) = (root(&mut parent, pair.a), root(&mut parent, pair.b));
            parent[a.max(b)] = a.min(b);
        }
    }
    let mut parts: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in (0..db.photos.len()).filter(|&i| within[i]) {
        parts.entry(root(&mut parent, i)).or_default().push(i);
    }
    let mut parts: Vec<Vec<usize>> = parts.into_values().collect();
    parts.sort_by_key(|p| (std::cmp::Reverse(p.len()), p[0]));
    parts
}

fn no_model(project: &PhotoProject, db: &Database, report: &mut Report) {
    if project.sparse.is_none() {
        report.skipped(
            "model",
            "No model to check",
            "there is no sparse/ directory; the photos are judged by their matches alone",
        );
        return;
    }
    let strongest = db.pairs.iter().map(|p| p.inliers).max().unwrap_or(0);
    let (why, fix) = if strongest < START {
        (
            format!("the best pair of photos has {strongest} checked matches, and the mapper starts from one with {START}"),
            "Take photos that overlap more, with at least two thirds of each in the next one. To try with these, lower --Mapper.init_min_num_inliers.",
        )
    } else {
        (
            format!("the best pair of photos has {strongest} checked matches, so matches are not what is missing"),
            "The mapper needs photos from different places: see the other findings, or its log.",
        )
    };
    report.error("model-missing", "sparse/ is empty", why, fix);
}

/// Reports the photos without a pose that have too few features, and gives
/// the others without a pose.
fn few_features(graph: &Graph, report: &mut Report) -> Vec<bool> {
    let db = graph.db;
    let mut rest: Vec<bool> = graph.main.iter().map(|&m| !m).collect();
    let mut counts: Vec<f64> = db
        .photos
        .iter()
        .filter_map(|p| p.features.map(|f| f as f64))
        .collect();
    let usual = crate::recording::median(&mut counts);
    let poor: Vec<usize> = (0..db.photos.len())
        .filter(|&i| rest[i] && db.photos[i].features.unwrap_or(0) < FEW_FEATURES)
        .collect();
    if !poor.is_empty() {
        for &i in &poor {
            rest[i] = false;
        }
        let most = poor.iter().filter_map(|&i| db.photos[i].features).max();
        graph.push(
            report,
            "photos-few-features",
            &poor,
            format!("{} left out for lack of features", photos(poor.len())),
            format!(
                "{}: at most {} features; the usual photo has {usual:.0}",
                graph.runs(&poor),
                most.unwrap_or(0),
            ),
            "They are blurred, dark, blank or masked. Take them again, or leave them out if nothing is missing without them.".into(),
        );
    }
    rest
}

/// Every photo has its own camera, all of one kind.
fn own_cameras(db: &Database) -> bool {
    let used: HashSet<i64> = db.photos.iter().map(|p| p.camera).collect();
    let kinds: HashSet<_> = used.iter().filter_map(|id| db.cameras.get(id)).collect();
    db.photos.len() >= 5 && used.len() == db.photos.len() && kinds.len() == 1
}

/// The mapper gave up although many photos match.
fn early_stop(graph: &Graph, best: &Model, report: &mut Report) {
    let parts = components(graph.db, &vec![true; graph.db.photos.len()]);
    let largest = parts.first().map_or(0, Vec::len);
    // COLMAP drops models of fewer than 10 photos when it has a larger one.
    if best.photos.len() >= 10 || largest < 10 || largest < 3 * best.photos.len() {
        return;
    }
    let again = |run: &str| {
        format!("{run} `colmap mapper` again, with the newest COLMAP if yours is older. Then try --Mapper.init_min_tri_angle 8 (it is 16), so that it finds another pair to start from.")
    };
    report.error(
        "mapper-stopped-early",
        "The mapper stopped almost at once",
        format!(
            "the largest model, {}, has {}, but {} hang together by their matches",
            best.name,
            photos(best.photos.len()),
            photos(largest),
        ),
        if own_cameras(graph.db) {
            format!(
                "If one camera at one zoom took the photos, {ONE_CAMERA}. {}",
                again("If it still stops, or they are from several cameras, run")
            )
        } else {
            again("Run")
        },
    );
}

/// Photos taken one after the other, such as the frames of a video: says where
/// the sequence breaks instead of judging each photo. `false` when they are
/// not a sequence, or most of it holds; single photos matter then.
fn broken_sequence(graph: &Graph, project: &PhotoProject, report: &mut Report) -> bool {
    let db = graph.db;
    let count = db.photos.len();
    let left: Vec<usize> = (0..count).filter(|&i| !graph.main[i]).collect();
    if count < 50 || 2 * left.len() <= count {
        return false;
    }
    let next = |p: &&Pair| p.b == p.a + 1 && p.inliers >= LINK;
    if 10 * db.pairs.iter().filter(next).count() < 7 * (count - 1) {
        return false;
    }

    // Each photo's largest model, or else the photos it hangs together with.
    let mut piece: Vec<Option<usize>> = db
        .photos
        .iter()
        .map(|p| {
            project
                .models
                .iter()
                .position(|m| m.photos.contains(&p.name))
        })
        .collect();
    let unposed: Vec<bool> = piece.iter().map(Option::is_none).collect();
    for (n, part) in components(db, &unposed).iter().enumerate() {
        for &i in part {
            piece[i] = Some(project.models.len() + n);
        }
    }
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for i in 0..count {
        match runs.last_mut() {
            Some((_, last)) if piece[*last] == piece[i] => *last = i,
            _ => runs.push((i, i)),
        }
    }
    // A photo or two do not make a piece; they are lost at a break. With them
    // gone, the runs around them may be one.
    runs.retain(|(first, last)| last - first >= 2);
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    for (first, last) in runs {
        match pieces.last_mut() {
            Some((_, end)) if piece[*end] == piece[first] => *end = last,
            _ => pieces.push((first, last)),
        }
    }
    // Two pieces are told as well by their photos.
    if pieces.len() < 3 {
        return false;
    }

    let mut breaks = Vec::new();
    for w in pieces.windows(2) {
        let (before, after) = (w[0].1, w[1].0);
        // Not where the camera came by again later.
        let near =
            |p: &&Pair| (p.a <= before && p.b >= after) && (p.a + 10 > before && p.b < after + 10);
        let across = db.pairs.iter().filter(near).map(|p| p.inliers).max();
        // Never compared: then the matcher is to blame, not the place.
        let Some(across) = across else {
            return false;
        };
        // Enough to start a model from: the place is no reason to stop.
        if across >= START {
            continue;
        }
        breaks.push(format!(
            "{} and {} ({} across)",
            graph.name(before),
            graph.name(after),
            match across {
                0 => "no matches".into(),
                n => format!("at most {n} matches"),
            }
        ));
    }
    if breaks.len() < 2 {
        return false;
    }
    let mut evidence = format!(
        "{} of {count} are in {}. It breaks between {}",
        count - left.len(),
        graph.main_name,
        breaks
            .iter()
            .take(8)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ")
    );
    if breaks.len() > 8 {
        evidence += &format!(" and at {} more places", breaks.len() - 8);
    }
    let fix = "Look at the photos there and film these places again: slower, moving sideways rather than turning, and away from blank walls and passers-by. More frames of the same video, or matching every pair, seldom join the pieces of a walk; matching every pair can where the camera came back to a place.";
    let title = format!("The sequence falls into {} pieces", breaks.len() + 1);
    graph.push(
        report,
        "sequence-broken",
        &left,
        title,
        evidence,
        fix.into(),
    );
    true
}

/// Says why each photo in `rest`, which has no pose, has none.
fn left_out(graph: &Graph, rest: Vec<bool>, project: &PhotoProject, report: &mut Report) {
    let db = graph.db;
    if !rest.contains(&true) {
        return;
    }

    let mut groups: Vec<Group> = components(db, &rest)
        .into_iter()
        .map(|members| Group {
            members,
            best_link: 0,
            support: 0,
        })
        .collect();
    let mut group_of = HashMap::new();
    for (g, group) in groups.iter().enumerate() {
        group_of.extend(group.members.iter().map(|&i| (i, g)));
    }
    for pair in &db.pairs {
        let inside = match (graph.main[pair.a], graph.main[pair.b]) {
            (true, false) => pair.b,
            (false, true) => pair.a,
            _ => continue,
        };
        if let Some(&g) = group_of.get(&inside) {
            groups[g].best_link = groups[g].best_link.max(pair.inliers);
        }
    }

    for group in &mut groups {
        let support = group.members.iter().filter_map(|&i| db.photos[i].on_points);
        group.support = support.max().unwrap_or(group.best_link);
    }

    let (apart, linked): (Vec<Group>, Vec<Group>) =
        groups.into_iter().partition(|g| g.best_link < LINK);
    // Several photos that hang together are a place of their own; the others
    // are told together.
    let (parts, singles): (Vec<Group>, Vec<Group>) =
        apart.into_iter().partition(|g| g.members.len() >= 3);
    let shown = 5;
    let mut remaining: Vec<usize> = parts
        .iter()
        .skip(shown)
        .chain(&singles)
        .flat_map(|g| g.members.iter().copied())
        .collect();
    remaining.sort_unstable();
    for part in parts.iter().take(shown) {
        graph.disconnected(&part.members, true, project, report);
    }
    if !remaining.is_empty() {
        graph.disconnected(&remaining, false, project, report);
    }

    let (weak, strong): (Vec<Group>, Vec<Group>) =
        linked.into_iter().partition(|g| g.support < POSE);
    let members = |groups: &[Group]| {
        let mut all: Vec<usize> = groups.iter().flat_map(|g| g.members.clone()).collect();
        all.sort_unstable();
        all
    };
    let best = |groups: &[Group]| groups.iter().map(|g| g.support).max().unwrap_or(0);
    let what = if db.photos.iter().any(|p| p.on_points.is_some()) {
        "features on 3D points of"
    } else {
        "checked matches with a photo in"
    };
    if !weak.is_empty() {
        let these = members(&weak);
        let tried = graph.tried(&these);
        graph.push(
            report,
            "photos-weak-overlap",
            &these,
            format!(
                "{} overlap{} the others too little",
                photos(these.len()),
                if these.len() == 1 { "s" } else { "" }
            ),
            format!(
                "{}: at most {} {what} {}, and a pose takes {POSE}",
                graph.runs(&these),
                best(&weak),
                graph.main_name,
            ),
            graph.fix(&these, tried),
        );
    }
    if !strong.is_empty() {
        let these = members(&strong);
        let fix = if project.models.is_empty() {
            "Run `colmap mapper`.".into()
        } else {
            let first = if own_cameras(db) {
                format!("If one camera at one zoom took the photos, {ONE_CAMERA}. If that is not enough, run")
            } else {
                "Run".into()
            };
            format!("Matches are not what is missing. {first} `colmap mapper` again, with the newest COLMAP if yours is older, or `colmap image_registrator` for a few photos. If they stay out, look for photos from another camera or zoom that share its intrinsics, repeated structure (the same window or shelf in many places), and things that moved between the photos.")
        };
        graph.push(
            report,
            "photos-not-posed",
            &these,
            format!("{} left out although they match", photos(these.len())),
            format!(
                "{}: up to {} {what} {}, and a pose takes {POSE}{}",
                graph.runs(&these),
                best(&strong),
                graph.main_name,
                elsewhere(graph, &these, project),
            ),
            fix,
        );
    }
}

/// ", and are in sparse/1 instead"
fn elsewhere(graph: &Graph, these: &[usize], project: &PhotoProject) -> String {
    let posed = |m: &&Model| {
        let names = these.iter().map(|&i| &graph.db.photos[i].name);
        2 * names.filter(|n| m.photos.contains(*n)).count() > these.len()
    };
    match project.models.iter().skip(1).find(posed) {
        Some(model) => format!(", and are in {} instead", model.name),
        None => String::new(),
    }
}

impl Graph<'_> {
    fn name(&self, i: usize) -> &str {
        &self.db.photos[i].name
    }

    /// The photos as ranges in the order of their names.
    fn runs(&self, members: &[usize]) -> String {
        list_runs(members, |i| self.name(i))
    }

    /// Of the pairs between these photos and the model's, how many COLMAP
    /// compared.
    fn tried(&self, members: &[usize]) -> f64 {
        let inside: HashSet<usize> = members.iter().copied().collect();
        let across = |a: usize, b: usize| inside.contains(&a) && self.main[b];
        let pairs = self.db.pairs.iter();
        let tried = pairs.filter(|p| across(p.a, p.b) || across(p.b, p.a));
        let main = self.main.iter().filter(|&&m| m).count();
        tried.count() as f64 / (members.len() * main).max(1) as f64
    }

    fn push(
        &self,
        report: &mut Report,
        id: &'static str,
        members: &[usize],
        title: String,
        evidence: String,
        fix: String,
    ) {
        let main = self.main.iter().filter(|&&m| m).count();
        let all = self.db.photos.len();
        let severity = if 10 * members.len() >= all || 2 * main < all {
            Severity::Error
        } else {
            Severity::Warning
        };
        report.push(severity, id, title, evidence, fix);
        report.findings.last_mut().unwrap().images =
            members.iter().map(|&i| self.name(i).to_owned()).collect();
    }

    /// Photos without a link to the model.
    fn disconnected(
        &self,
        members: &[usize],
        together: bool,
        project: &PhotoProject,
        report: &mut Report,
    ) {
        let tried = self.tried(members);
        let subject = photos(members.len());
        let (id, title) = if tried < 0.99 {
            (
                "photos-not-compared",
                format!("{subject} not connected, and not compared with every other photo"),
            )
        } else {
            (
                "photos-disconnected",
                format!("{subject} not connected to the others"),
            )
        };
        let mut evidence = self.runs(members);
        if together {
            evidence += " match each other, but";
        } else {
            evidence += if members.len() == 1 { " has" } else { " have" };
        }
        evidence += &format!(" no photo in {}", self.main_name);
        if !together {
            evidence = evidence.replace(" have no photo", " match no photo");
            evidence = evidence.replace(" has no photo", " matches no photo");
        }
        if tried < 0.99 {
            evidence += &format!("; COLMAP compared {} of those pairs", percent(tried));
        }
        evidence += &elsewhere(self, members, project);
        self.push(
            report,
            id,
            members,
            title,
            evidence,
            self.fix(members, tried),
        );
    }

    fn fix(&self, members: &[usize], tried: f64) -> String {
        let shoot = self.where_to_shoot(members);
        if tried >= 0.99 {
            // On two ETH3D scenes this brought back 6 of 6 and 1 of 5 photos.
            return format!(
                "Every pair was compared. More features may be enough: extract them from larger photos, or with --SiftExtraction.estimate_affine_shape 1 --SiftExtraction.domain_size_pooling 1, into a new database. If not, take more photos: {shoot}."
            );
        }
        let matcher = if self.db.photos.len() > 1000 {
            "`colmap vocab_tree_matcher`"
        } else {
            "`colmap exhaustive_matcher`"
        };
        format!(
            "Before taking new photos, run {matcher} and then the mapper: it adds the pairs that were not compared. If that is not enough, take more: {shoot}."
        )
    }

    /// The gaps between these photos and the model's, assuming that the names
    /// follow the order they were taken in.
    fn where_to_shoot(&self, members: &[usize]) -> String {
        let mut gaps = Vec::new();
        for (first, last) in ranges(members) {
            let before = (0..first).rev().find(|&i| self.main[i]);
            let after = (last + 1..self.main.len()).find(|&i| self.main[i]);
            if let Some(i) = before {
                gaps.push(format!("{} and {}", self.name(i), self.name(first)));
            }
            if let Some(i) = after {
                gaps.push(format!("{} and {}", self.name(last), self.name(i)));
            }
        }
        if gaps.is_empty() || gaps.len() > 4 {
            return "from places between these and the others, each overlapping the last by two thirds".into();
        }
        format!("between {}", gaps.join(", and between "))
    }
}

/// Runs of consecutive numbers, first and last.
fn ranges(members: &[usize]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &i in members {
        match out.last_mut() {
            Some((_, last)) if *last + 1 == i => *last = i,
            _ => out.push((i, i)),
        }
    }
    out
}

fn list_runs<'a>(members: &[usize], name: impl Fn(usize) -> &'a str) -> String {
    let runs = ranges(members);
    let shown: Vec<String> = runs
        .iter()
        .take(4)
        .map(|&(first, last)| match last - first {
            0 => name(first).to_owned(),
            1 => format!("{}, {}", name(first), name(last)),
            n => format!("{} to {} ({})", name(first), name(last), n + 1),
        })
        .collect();
    let left: usize = runs.iter().skip(4).map(|(a, b)| b - a + 1).sum();
    let mut text = shown.join(", ");
    if left > 0 {
        text += &format!(" and {left} more");
    }
    text
}

fn list<'a>(names: impl ExactSizeIterator<Item = &'a str>) -> String {
    let count = names.len();
    let mut text = names.take(4).collect::<Vec<_>>().join(", ");
    if count > 4 {
        text += &format!(" and {} more", count - 4);
    }
    text
}

fn percent(share: f64) -> String {
    match share * 100.0 {
        p if p > 0.0 && p < 1.0 => "under 1%".into(),
        p => format!("{:.0}%", p.floor()),
    }
}

/// Pairs that a homography explains as well as an essential matrix.
fn geometry(db: &Database, report: &mut Report) {
    let linked = db.pairs.iter().filter(|p| p.inliers >= LINK);
    let (mut all, mut flat) = (0, 0);
    for pair in linked {
        all += 1;
        // Planar, panoramic, or either.
        flat += usize::from((4..=6).contains(&pair.config));
    }
    if all < 10 {
        return;
    }
    // A camera that only turned gives 100%; a good walk around flowerpots 88%.
    let share = flat as f64 / all as f64;
    if share > 0.95 {
        report.warning(
            "no-parallax",
            "The photos show almost no depth",
            format!(
                "in {} of the matching pairs a flat scene, or a camera that only turned, explains the matches; COLMAP can still give poses then, but made-up ones",
                percent(share)
            ),
            "Step sideways between photos instead of turning on the spot, and have things at different distances in view.",
        );
    }
}

fn cameras(db: &Database, share: f64, report: &mut Report) {
    if own_cameras(db) && share < 0.9 {
        report.warning(
            "camera-per-photo",
            "Every photo has a camera of its own",
            format!(
                "{} cameras of one size for {}, so each focal length is estimated from one photo",
                db.photos.len(),
                photos(db.photos.len())
            ),
            format!("If one camera at one zoom took them, {ONE_CAMERA}."),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::Photo;
    use super::*;

    /// `count` photos, each pair compared and matching as `inliers` says.
    fn project(count: usize, inliers: impl Fn(usize, usize) -> u64) -> PhotoProject {
        let photos = (0..count).map(|i| Photo {
            name: format!("{i}.jpg"),
            camera: 1,
            features: Some(1000),
            on_points: None,
        });
        let pairs = (0..count).flat_map(|a| (a + 1..count).map(move |b| (a, b)));
        let pairs: Vec<super::super::Pair> = pairs
            .map(|(a, b)| super::super::Pair {
                a,
                b,
                matches: inliers(a, b),
                inliers: inliers(a, b),
                config: 3,
            })
            .collect();
        PhotoProject {
            database: Some(Database {
                photos: photos.collect(),
                cameras: HashMap::new(),
                checked: pairs.len(),
                pairs,
            }),
            unfinished: false,
            sparse: None,
            models: Vec::new(),
            focal: None,
            unknown_files: Vec::new(),
        }
    }

    #[test]
    fn a_good_project_has_no_findings() {
        let report = diagnose_photos(&project(12, |a, b| if b - a < 3 { 200 } else { 0 }));
        assert!(report.problems().is_empty(), "{report}");
    }

    #[test]
    fn two_places_need_photos_between_them() {
        // 0 to 7 and 8 to 11, every pair compared.
        let report = diagnose_photos(&project(
            12,
            |a, b| if (a < 8) == (b < 8) { 200 } else { 0 },
        ));
        assert_eq!(report.problems(), ["photos-disconnected"], "{report}");
        let finding = &report.findings[0];
        assert_eq!(finding.images, ["8.jpg", "9.jpg", "10.jpg", "11.jpg"]);
        assert!(finding.fix.contains("between 7.jpg and 8.jpg."));
        assert!(!finding.fix.contains("exhaustive_matcher"));
    }

    #[test]
    fn a_turning_camera_is_told_from_a_moving_one() {
        let mut turned = project(12, |_, _| 200);
        for pair in &mut turned.database.as_mut().unwrap().pairs {
            pair.config = 6;
        }
        assert_eq!(diagnose_photos(&turned).problems(), ["no-parallax"]);
    }

    fn model(name: &str, photos: std::ops::Range<usize>) -> Model {
        Model {
            name: name.into(),
            dir: Default::default(),
            photos: photos.map(|i| format!("{i}.jpg")).collect(),
            points: 1000,
        }
    }

    /// A walk of 60 photos, each matching the next two, but for a break
    /// between 29 and 30.
    fn walk() -> PhotoProject {
        project(60, |a, b| match b - a {
            1 | 2 if (a < 30) == (b < 30) => 200,
            _ => 0,
        })
    }

    #[test]
    fn a_walk_that_breaks_is_told_as_one() {
        let mut walk = walk();
        walk.models = vec![model("sparse/0", 0..25), model("sparse/1", 32..55)];
        for pair in &mut walk.database.as_mut().unwrap().pairs {
            if [25, 55].iter().any(|&i| pair.a < i && i <= pair.b) {
                pair.inliers = pair.inliers.min(60);
            }
        }
        let report = diagnose_photos(&walk);
        assert_eq!(report.problems(), ["sequence-broken", "models-split"]);
        let finding = &report.findings[0];
        assert!(finding.title.ends_with("into 4 pieces"), "{report}");
        // 25 to 29 and 55 to 59 have no pose.
        for text in [
            "24.jpg and 25.jpg",
            "29.jpg and 32.jpg",
            "54.jpg and 55.jpg",
        ] {
            assert!(finding.evidence.contains(text), "{text}: {report}");
        }
        assert!(finding.evidence.contains("32.jpg (no matches across)"));
        assert_eq!(finding.images.len(), 35);
    }

    #[test]
    fn a_walk_that_mostly_holds_is_judged_by_photo() {
        let mut walk = walk();
        walk.models = vec![model("sparse/0", 0..30)];
        walk.database.as_mut().unwrap().photos.truncate(36);
        let pairs = &mut walk.database.as_mut().unwrap().pairs;
        pairs.retain(|p| p.b < 36);
        assert_eq!(diagnose_photos(&walk).problems(), ["photos-disconnected"]);
    }

    #[test]
    fn a_walk_never_compared_across_a_break_needs_matching() {
        let mut walk = walk();
        walk.models = vec![model("sparse/0", 0..25), model("sparse/1", 32..55)];
        let pairs = &mut walk.database.as_mut().unwrap().pairs;
        pairs.retain(|p| (p.a < 30) == (p.b < 30));
        let report = diagnose_photos(&walk);
        assert!(report.has("photos-not-compared"), "{report}");
        assert!(!report.has("sequence-broken"), "{report}");
    }

    #[test]
    fn a_walk_with_matches_across_its_breaks_is_whole() {
        // The mapper cut it up, not the camera: real projects like this were
        // posed whole when mapped again.
        let mut walk = project(60, |a, b| if b - a < 3 { 200 } else { 0 });
        walk.models = vec![model("sparse/0", 0..25), model("sparse/1", 25..45)];
        let report = diagnose_photos(&walk);
        assert_eq!(report.problems(), ["photos-not-posed", "models-split"]);
        // One of the breaks is real.
        let mut walk = self::walk();
        walk.models = vec![model("sparse/0", 0..30), model("sparse/1", 32..45)];
        walk.models[0].photos.remove("29.jpg");
        assert!(!diagnose_photos(&walk).has("sequence-broken"));
    }

    #[test]
    fn one_camera_comes_before_other_reasons() {
        let mut own = project(12, |_, _| 200);
        let db = own.database.as_mut().unwrap();
        for (i, photo) in db.photos.iter_mut().enumerate() {
            photo.camera = i as i64;
            let kind = super::super::CameraKind {
                model: 0,
                width: 1280,
                height: 720,
            };
            db.cameras.insert(photo.camera, kind);
        }
        own.models = vec![model("sparse/0", 0..8)];
        own.focal = Some(super::super::Focal {
            ratio: 0.14,
            own: true,
        });
        let report = diagnose_photos(&own);
        assert_eq!(
            report.problems(),
            ["focal-length", "photos-not-posed", "camera-per-photo"]
        );
        assert!(report.findings[0].evidence.contains("149 degrees"));
        for finding in &report.findings[..3] {
            assert!(finding.fix.contains("single_camera 1"), "{report}");
        }
        own.models = vec![model("sparse/0", 0..3)];
        own.focal = None;
        let report = diagnose_photos(&own);
        assert_eq!(report.problems()[0], "mapper-stopped-early");
        assert!(report.findings[0].fix.contains("single_camera 1"));
    }

    #[test]
    fn an_emptied_database_is_no_fault_when_all_photos_are_posed() {
        let mut empty = project(12, |_, _| 200);
        let db = empty.database.as_mut().unwrap();
        db.pairs.clear();
        for photo in &mut db.photos {
            photo.features = None;
        }
        empty.models = vec![model("sparse/0", 0..12)];
        assert!(diagnose_photos(&empty).problems().is_empty());
        empty.models = vec![model("sparse/0", 0..11)];
        assert_eq!(diagnose_photos(&empty).problems(), ["features-missing"]);
    }

    #[test]
    fn a_tiny_model_is_the_mappers_fault() {
        let mut walk = walk();
        walk.models = vec![model("sparse/0", 3..5)];
        let report = diagnose_photos(&walk);
        assert_eq!(
            report.problems(),
            ["mapper-stopped-early", "sequence-broken"]
        );
    }

    #[test]
    fn runs_are_short() {
        let names: Vec<String> = (0..30).map(|i| i.to_string()).collect();
        let text = |m: &[usize]| list_runs(m, |i| &names[i]);
        assert_eq!(text(&[3]), "3");
        assert_eq!(text(&[3, 4, 7, 8, 9]), "3, 4, 7 to 9 (3)");
        assert_eq!(text(&[1, 3, 5, 7, 9, 10]), "1, 3, 5, 7 and 2 more");
    }
}
