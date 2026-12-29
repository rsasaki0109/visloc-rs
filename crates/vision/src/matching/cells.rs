//! Approximate mutual nearest-neighbour matching of byte descriptors through
//! one codebook shared by every image.
//!
//! [`BruteForceMatcher::match_descriptors_cross_checked`] compares every
//! descriptor of one image with every descriptor of the other, which is most
//! of a photo set's time on a CPU. Here a k-means codebook over all images
//! splits the descriptors into cells, and a descriptor is only compared with
//! those of its few nearest cells, as in the inverted-file index COLMAP
//! builds per image. Sharing the codebook means that an image looks its
//! cells up once ([`CellCodebook::index`]) and not once per pair, and that a
//! pair is a walk over the cells: the rows of one image that probe a cell
//! against the rows of the other that live in it.
//!
//! The nearest neighbour or the second nearest can be in a cell that was not
//! probed, so a few matches differ from the exact ones. Probing every cell
//! gives the exact matches. The result is deterministic.
//!
//! [`BruteForceMatcher::match_descriptors_cross_checked`]:
//!     super::BruteForceMatcher::match_descriptors_cross_checked

use wide::{i32x8, CmpLt};

use super::quantized::{byte_scale, kernel, pack_train, quantize_rows, QUERY_TILE, TRAIN_TILE};
use super::DescriptorMatch;

/// How finely a [`CellCodebook`] divides the descriptors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellConfig {
    /// Cells per square root of the mean descriptor count of an image.
    pub cells_per_sqrt: f64,
    /// Cells each descriptor is compared in.
    pub probes: usize,
    /// Lloyd iterations of the k-means.
    pub iterations: usize,
    /// Images with fewer descriptors than this on average get no codebook:
    /// comparing them all takes no longer.
    pub min_descriptors: usize,
}

impl Default for CellConfig {
    fn default() -> Self {
        Self {
            cells_per_sqrt: 4.0,
            probes: 16,
            iterations: 8,
            min_descriptors: 2048,
        }
    }
}

/// Descriptors sampled per cell to fit the codebook.
const SAMPLES_PER_CELL: usize = 64;

/// The cells: centroids on the descriptors' byte grid.
#[derive(Debug, Clone)]
pub struct CellCodebook {
    dim: usize,
    scale: f32,
    cells: usize,
    probes: usize,
    centroids: Tiles,
}

/// One image's descriptors, sorted into a codebook's cells.
#[derive(Debug, Clone)]
pub struct CellIndex {
    /// Every row on the byte grid, in the image's order.
    rows: Vec<i16>,
    norms: Vec<i32>,
    /// The rows that live in each cell.
    home: Vec<Tiles>,
    /// The rows that probe each cell: `probing[starts[c]..starts[c + 1]]`.
    probing: Vec<u32>,
    starts: Vec<usize>,
}

/// Rows packed for the integer kernel, with their numbers in the image.
#[derive(Debug, Clone, Default)]
struct Tiles {
    packed: Vec<i16>,
    /// Squared norms, padded to whole tiles with values no score beats.
    norms: Vec<i32>,
    ids: Vec<u32>,
}

/// The padding's norm: above any score, and far from overflowing.
const NEVER: i32 = i32::MAX / 2;

impl Tiles {
    fn new(rows: &[&[i16]], ids: Vec<u32>, dim: usize) -> Self {
        let padded = rows.len().next_multiple_of(TRAIN_TILE);
        let mut norms: Vec<i32> = rows.iter().map(|row| norm(row)).collect();
        norms.resize(padded, NEVER);
        Self {
            packed: pack_train(rows, dim, padded),
            norms,
            ids,
        }
    }

    /// Scores `|t|^2 - 2 q.t` of up to four queries against every row, eight
    /// rows at a time: `visit(query, first row, scores)`.
    #[inline]
    fn scores(
        &self,
        queries: [&[i16]; QUERY_TILE],
        dim: usize,
        mut visit: impl FnMut(usize, usize, i32x8),
    ) {
        let pairs = dim / 2;
        let block = pairs * TRAIN_TILE;
        for (tile, (packed, norms)) in self
            .packed
            .chunks_exact(2 * block)
            .zip(self.norms.chunks_exact(TRAIN_TILE))
            .enumerate()
        {
            let dots = kernel(queries, &packed[..block], &packed[block..], pairs);
            for (q, halves) in dots.iter().enumerate() {
                for (h, &dot) in halves.iter().enumerate() {
                    let norms: [i32; 8] = norms[8 * h..8 * h + 8].try_into().unwrap();
                    visit(q, tile * TRAIN_TILE + 8 * h, i32x8::new(norms) - dot - dot);
                }
            }
        }
    }
}

fn norm(row: &[i16]) -> i32 {
    row.iter().map(|&v| i32::from(v) * i32::from(v)).sum()
}

/// The two best scores of one query, and the best one's row.
#[derive(Clone, Copy)]
struct Best {
    id: u32,
    score: i32,
    second: i32,
}

const NONE: Best = Best {
    id: u32::MAX,
    score: NEVER / 2,
    second: NEVER / 2,
};

impl CellCodebook {
    /// Fit the cells to the descriptors of `images`. `None` when they are not
    /// byte descriptors over one scale (see the integer kernel in
    /// `quantized`) or too few to divide: match them exactly instead.
    pub fn train(images: &[&[Vec<f32>]], config: CellConfig) -> Option<Self> {
        let total: usize = images.iter().map(|rows| rows.len()).sum();
        let filled = images.iter().filter(|rows| !rows.is_empty()).count();
        let dim = images.iter().find_map(|rows| rows.first())?.len();
        let mean = total as f64 / filled as f64;
        if mean < config.min_descriptors as f64 {
            return None;
        }
        let cells = (config.cells_per_sqrt * mean.sqrt()).round() as usize;
        if cells <= config.probes || total < 4 * cells {
            return None;
        }
        if images
            .iter()
            .any(|rows| rows.iter().any(|row| row.len() != dim))
        {
            return None;
        }
        let mut scale = None;
        for rows in images.iter().filter(|rows| !rows.is_empty()) {
            let own = byte_scale(rows, &[], dim)?;
            if *scale.get_or_insert(own) != own {
                return None;
            }
        }
        let scale = scale?;

        // An even sample over all the images.
        let count = total.min(cells * SAMPLES_PER_CELL);
        let mut sample = Vec::with_capacity(count * dim);
        let (mut image, mut before) = (0, 0);
        for k in 0..count {
            let at = k * total / count;
            while at >= before + images[image].len() {
                before += images[image].len();
                image += 1;
            }
            let row = &images[image][at - before];
            sample.extend(row.iter().map(|value| (value * scale) as i16));
        }
        let sample: Vec<&[i16]> = sample.chunks_exact(dim).collect();

        let mut centroids: Vec<i16> = (0..cells)
            .flat_map(|c| sample[c * count / cells].iter().copied())
            .collect();
        let tiles = |centroids: &[i16]| {
            let rows: Vec<&[i16]> = centroids.chunks_exact(dim).collect();
            Tiles::new(&rows, (0..cells as u32).collect(), dim)
        };
        for _ in 0..config.iterations {
            let packed = tiles(&centroids);
            let mut sums = vec![0i64; cells * dim];
            let mut counts = vec![0i64; cells];
            nearest(&packed, &sample, dim, 1, |k, cells| {
                let c = cells[0] as usize;
                counts[c] += 1;
                for (sum, &value) in sums[c * dim..].iter_mut().zip(sample[k]) {
                    *sum += i64::from(value);
                }
            });
            for (c, &n) in counts.iter().enumerate() {
                // An empty cell stays where it is.
                if n > 0 {
                    for (slot, &sum) in centroids[c * dim..(c + 1) * dim]
                        .iter_mut()
                        .zip(&sums[c * dim..])
                    {
                        *slot = ((sum + n / 2) / n) as i16;
                    }
                }
            }
        }
        Some(Self {
            dim,
            scale,
            cells,
            probes: config.probes.max(1),
            centroids: tiles(&centroids),
        })
    }

    /// The number of cells.
    pub const fn cell_count(&self) -> usize {
        self.cells
    }

    /// Sort one image's descriptors into the cells. They must be on the byte
    /// grid the codebook was trained on, as the images given to
    /// [`Self::train`] are.
    pub fn index(&self, descriptors: &[Vec<f32>]) -> CellIndex {
        let dim = self.dim;
        let data = quantize_rows(descriptors, dim, self.scale, descriptors.len());
        let rows: Vec<&[i16]> = data.chunks_exact(dim).collect();
        let mut home: Vec<Vec<u32>> = vec![Vec::new(); self.cells];
        let mut probing: Vec<Vec<u32>> = vec![Vec::new(); self.cells];
        nearest(&self.centroids, &rows, dim, self.probes, |row, cells| {
            home[cells[0] as usize].push(row as u32);
            for &c in cells {
                probing[c as usize].push(row as u32);
            }
        });
        let mut starts = vec![0];
        starts.extend(probing.iter().scan(0, |end, rows| {
            *end += rows.len();
            Some(*end)
        }));
        CellIndex {
            norms: rows.iter().map(|row| norm(row)).collect(),
            home: home
                .into_iter()
                .map(|ids| {
                    let own: Vec<&[i16]> = ids.iter().map(|&id| rows[id as usize]).collect();
                    Tiles::new(&own, ids, dim)
                })
                .collect(),
            probing: probing.concat(),
            starts,
            rows: data,
        }
    }

    /// Mutual nearest neighbours of two indexed images that pass the ratio
    /// test both ways, by query row.
    pub fn match_cross_checked(
        &self,
        query: &CellIndex,
        train: &CellIndex,
        ratio: Option<f32>,
    ) -> Vec<DescriptorMatch> {
        let forward = self.best(query, train);
        let reverse = self.best(train, query);
        let distances = |index: &CellIndex, row: usize, best: &Best| {
            let distance =
                |score: i32| ((index.norms[row] + score).max(0) as f32).sqrt() / self.scale;
            let second = (best.second != NONE.second).then(|| distance(best.second));
            (distance(best.score), second)
        };
        let passes = |distance: f32, second: Option<f32>| {
            !ratio
                .zip(second)
                .is_some_and(|(ratio, second)| distance >= ratio * second)
        };
        forward
            .iter()
            .enumerate()
            .filter_map(|(query_index, best)| {
                let train_index = best.id as usize;
                let back = reverse.get(train_index)?;
                if back.id as usize != query_index {
                    return None;
                }
                let (distance, second) = distances(query, query_index, best);
                let (back_distance, back_second) = distances(train, train_index, back);
                (passes(distance, second) && passes(back_distance, back_second)).then(|| {
                    DescriptorMatch {
                        query_index,
                        train_index,
                        distance,
                        second_best_distance: second,
                        ratio: second.map(|second| distance / second),
                        confidence: None,
                    }
                })
            })
            .collect()
    }

    /// The two nearest rows of `train` to every row of `query`, among those
    /// that live in the cells the row probes.
    fn best(&self, query: &CellIndex, train: &CellIndex) -> Vec<Best> {
        let dim = self.dim;
        let row = |id: u32| &query.rows[id as usize * dim..(id as usize + 1) * dim];
        let mut best = vec![NONE; query.norms.len()];
        for (tiles, span) in train.home.iter().zip(query.starts.windows(2)) {
            if tiles.ids.is_empty() {
                continue;
            }
            for ids in query.probing[span[0]..span[1]].chunks(QUERY_TILE) {
                let queries = std::array::from_fn(|k| row(ids[k.min(ids.len() - 1)]));
                tiles.scores(queries, dim, |q, first, scores| {
                    let Some(&id) = ids.get(q) else { return };
                    let best = &mut best[id as usize];
                    if !scores.cmp_lt(i32x8::splat(best.second)).any() {
                        return;
                    }
                    for (lane, &score) in scores.to_array().iter().enumerate() {
                        if score < best.score {
                            *best = Best {
                                id: tiles.ids[first + lane],
                                score,
                                second: best.score,
                            };
                        } else if score < best.second {
                            best.second = score;
                        }
                    }
                });
            }
        }
        best
    }
}

/// The `count` nearest centroids of every row, nearest first.
fn nearest(
    centroids: &Tiles,
    rows: &[&[i16]],
    dim: usize,
    count: usize,
    mut visit: impl FnMut(usize, &[u32]),
) {
    let mut lists: [Vec<(i32, u32)>; QUERY_TILE] = Default::default();
    let mut cells = Vec::with_capacity(count);
    for (tile, group) in rows.chunks(QUERY_TILE).enumerate() {
        lists.iter_mut().for_each(Vec::clear);
        let queries = std::array::from_fn(|k| group[k.min(group.len() - 1)]);
        centroids.scores(queries, dim, |q, first, scores| {
            let list = &mut lists[q];
            let worst = if list.len() < count {
                NEVER / 2
            } else {
                list[count - 1].0
            };
            if !scores.cmp_lt(i32x8::splat(worst)).any() {
                return;
            }
            for (lane, &score) in scores.to_array().iter().enumerate() {
                if score >= NEVER / 2 || (list.len() == count && score >= list[count - 1].0) {
                    continue;
                }
                let at = list.partition_point(|&(other, _)| other <= score);
                list.insert(at, (score, (first + lane) as u32));
                list.truncate(count);
            }
        });
        for (k, list) in lists.iter().enumerate().take(group.len()) {
            cells.clear();
            cells.extend(list.iter().map(|&(_, cell)| cell));
            visit(tile * QUERY_TILE + k, &cells);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CellCodebook, CellConfig};
    use crate::matching::{BruteForceMatcher, DescriptorMatch};

    /// The default, for images of any size.
    fn config() -> CellConfig {
        CellConfig {
            min_descriptors: 0,
            ..CellConfig::default()
        }
    }

    /// SIFT-like byte descriptors; every third row of an image is a noisy
    /// copy of the same row of `base`.
    fn image(n: usize, seed: u64, base: Option<&[Vec<f32>]>) -> Vec<Vec<f32>> {
        let mut state = seed;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        (0..n)
            .map(|i| {
                let raw: Vec<f32> = (0..128)
                    .map(|k| match base {
                        Some(base) if i % 3 == 0 => base[i][k] + 0.05 * random(),
                        _ => random().powi(3),
                    })
                    .collect();
                let l2 = raw.iter().map(|v| v * v).sum::<f32>().sqrt();
                raw.iter()
                    .map(|v| (v / l2 * 512.0).round().min(255.0) / 512.0)
                    .collect()
            })
            .collect()
    }

    fn pairs(matches: &[DescriptorMatch]) -> Vec<(usize, usize)> {
        matches
            .iter()
            .map(|m| (m.query_index, m.train_index))
            .collect()
    }

    #[test]
    fn probing_every_cell_is_exact() {
        let a = image(301, 11, None);
        let b = image(290, 12, Some(&a));
        for ratio in [None, Some(0.8)] {
            let config = CellConfig {
                cells_per_sqrt: 1.0,
                probes: 16,
                iterations: 3,
                min_descriptors: 0,
            };
            let codebook = CellCodebook::train(&[&a, &b], config).unwrap();
            let all = CellCodebook {
                probes: codebook.cell_count(),
                ..codebook
            };
            let found = all.match_cross_checked(&all.index(&a), &all.index(&b), ratio);
            let exact = BruteForceMatcher { ratio }.match_descriptors_cross_checked(&a, &b);
            assert_eq!(pairs(&found), pairs(&exact));
            for (f, e) in found.iter().zip(&exact) {
                assert!((f.distance - e.distance).abs() < 1e-5);
                let seconds = f.second_best_distance.unwrap() - e.second_best_distance.unwrap();
                assert!(seconds.abs() < 1e-5);
            }
        }
    }

    #[test]
    fn a_few_probes_find_nearly_every_match() {
        let a = image(1500, 21, None);
        let b = image(1500, 22, Some(&a));
        let codebook = CellCodebook::train(&[&a, &b], config()).unwrap();
        let (ia, ib) = (codebook.index(&a), codebook.index(&b));
        let found = pairs(&codebook.match_cross_checked(&ia, &ib, Some(0.8)));
        let exact =
            pairs(&BruteForceMatcher { ratio: Some(0.8) }.match_descriptors_cross_checked(&a, &b));
        let kept = exact.iter().filter(|pair| found.contains(pair)).count();
        assert!(exact.len() > 400);
        assert!(kept * 100 >= exact.len() * 95, "{kept} of {}", exact.len());
        // The same input gives the same matches.
        let again = CellCodebook::train(&[&a, &b], config()).unwrap();
        let repeat = again.match_cross_checked(&again.index(&a), &again.index(&b), Some(0.8));
        assert_eq!(found, pairs(&repeat));
    }

    #[test]
    fn empty_images_match_nothing() {
        let a = image(900, 31, None);
        let codebook = CellCodebook::train(&[&a, &[]], config()).unwrap();
        let (ia, none) = (codebook.index(&a), codebook.index(&[]));
        assert!(codebook.match_cross_checked(&ia, &none, None).is_empty());
        assert!(codebook.match_cross_checked(&none, &ia, None).is_empty());
    }

    #[test]
    fn other_descriptors_are_refused() {
        let config = config();
        assert!(CellCodebook::train(&[], config).is_none());
        assert!(CellCodebook::train(&[&image(20, 41, None)], config).is_none());
        let mut off_grid = image(900, 42, None);
        off_grid[7][3] += 0.25 / 512.0;
        assert!(CellCodebook::train(&[&off_grid], config).is_none());
        let few = image(900, 44, None);
        assert!(CellCodebook::train(&[&few], config).is_some());
        assert!(CellCodebook::train(&[&few], CellConfig::default()).is_none());
        let mut mixed = image(900, 43, None);
        mixed[7].pop();
        assert!(CellCodebook::train(&[&mixed], config).is_none());
    }
}
