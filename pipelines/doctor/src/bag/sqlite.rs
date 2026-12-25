//! rosbag2's sqlite3 files. Reads whole tables of the file format
//! (<https://www.sqlite.org/fileformat2.html>) and nothing else of SQL.

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;

use super::{corrupt, read_at, wanted, Message, Scan, HEAD};

pub(super) const MAGIC: &[u8] = b"SQLite format 3\0";

/// Bytes of a row's payload: some in the table, the rest in a chain of
/// overflow pages.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Location {
    /// Bytes to leave out at the front: the row's other columns.
    skip: usize,
    length: usize,
    local: u64,
    local_length: usize,
    overflow: u32,
    page_size: usize,
    usable: usize,
}

impl Location {
    pub(super) fn read(&self, file: &mut File, limit: usize) -> io::Result<Vec<u8>> {
        let end = self.skip + self.length.min(limit);
        let mut out = read_at(file, self.local, self.local_length.min(end))?;
        let mut page = self.overflow;
        while out.len() < end {
            if page == 0 {
                return Err(corrupt("row cut short"));
            }
            let offset = u64::from(page - 1) * self.page_size as u64;
            let wanted = (end - out.len()).min(self.usable - 4);
            let data = read_at(file, offset, 4 + wanted)?;
            if data.len() < 4 + wanted {
                return Err(corrupt("row cut short"));
            }
            page = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
            out.extend_from_slice(&data[4..]);
        }
        out.drain(..self.skip.min(out.len()));
        Ok(out)
    }
}

/// SQLite's variable-length integer, and the rest.
fn varint(data: &[u8]) -> Option<(u64, &[u8])> {
    let mut value = 0u64;
    for (i, &byte) in data.iter().take(9).enumerate() {
        if i == 8 {
            return Some(((value << 8) | u64::from(byte), &data[9..]));
        }
        value = (value << 7) | u64::from(byte & 0x7f);
        if byte & 0x80 == 0 {
            return Some((value, &data[i + 1..]));
        }
    }
    None
}

/// A column's type and size in bytes.
fn column_size(kind: u64) -> usize {
    match kind {
        0 | 8 | 9 => 0,
        1..=4 => kind as usize,
        5 => 6,
        6 | 7 => 8,
        _ => usize::try_from((kind.max(12) - 12) / 2).unwrap_or(usize::MAX),
    }
}

struct Row {
    id: i64,
    /// Type and offset in the payload of each column.
    columns: Vec<(u64, usize)>,
    /// The payload's first bytes.
    head: Vec<u8>,
    payload: Location,
}

impl Row {
    fn bytes(&self, column: usize) -> Option<&[u8]> {
        let (kind, offset) = *self.columns.get(column)?;
        self.head
            .get(offset..offset.checked_add(column_size(kind))?)
    }

    fn text(&self, column: usize) -> Option<String> {
        self.bytes(column)
            .map(|b| String::from_utf8_lossy(b).into_owned())
    }

    fn integer(&self, column: usize) -> Option<i64> {
        let (kind, _) = *self.columns.get(column)?;
        match kind {
            8 | 9 => Some(kind as i64 - 8),
            1..=6 => {
                let bytes = self.bytes(column)?;
                let negative = bytes[0] & 0x80 != 0;
                Some(
                    bytes
                        .iter()
                        .fold(if negative { -1i64 } else { 0 }, |value, &byte| {
                            (value << 8) | i64::from(byte)
                        }),
                )
            }
            _ => None,
        }
    }
}

struct Database {
    file: File,
    page_size: usize,
    usable: usize,
    pages: u64,
    truncated: bool,
}

impl Database {
    fn open(path: &PathBuf) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let header = read_at(&mut file, 0, 100)?;
        if header.len() < 100 {
            return Err(corrupt("sqlite3 header cut short"));
        }
        let page_size = match u16::from_be_bytes([header[16], header[17]]) {
            1 => 65536,
            size => usize::from(size),
        };
        let usable = page_size.saturating_sub(usize::from(header[20]));
        if !page_size.is_power_of_two() || usable < 480 {
            return Err(corrupt("impossible sqlite3 page size"));
        }
        let length = file.metadata()?.len();
        let expected = u32::from_be_bytes([header[28], header[29], header[30], header[31]]);
        let pages = length / page_size as u64;
        Ok(Self {
            file,
            page_size,
            usable,
            pages,
            truncated: pages < u64::from(expected),
        })
    }

    /// Calls `visit` on every row of the table whose tree starts at `root`,
    /// in order. Pages past the end of a file cut short are left out.
    fn rows(&mut self, root: u32, visit: &mut dyn FnMut(&mut File, Row)) -> io::Result<()> {
        // Pages still to read, next one last.
        let mut pending = vec![root];
        let mut visited = 0;
        while let Some(page) = pending.pop() {
            if u64::from(page) > self.pages {
                self.truncated = true;
                continue;
            }
            // More pages than the file has: they form a loop.
            visited += 1;
            if page == 0 || visited > self.pages {
                return Err(corrupt("damaged sqlite3 table"));
            }
            let offset = u64::from(page - 1) * self.page_size as u64;
            let data = read_at(&mut self.file, offset, self.page_size)?;
            // The first page starts with the file's header.
            let start = if page == 1 { 100 } else { 0 };
            let u16_at = |at: usize| {
                data.get(at..at + 2)
                    .map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])))
            };
            let u32_at = |at: usize| {
                data.get(at..at + 4)
                    .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
            };
            let damaged = || corrupt("damaged sqlite3 page");
            let cells = u16_at(start + 3).ok_or_else(damaged)?;
            match data[start] {
                0x05 => {
                    let mut children = Vec::with_capacity(cells + 1);
                    for i in 0..cells {
                        let cell = u16_at(start + 12 + 2 * i).ok_or_else(damaged)?;
                        children.push(u32_at(cell).ok_or_else(damaged)?);
                    }
                    children.push(u32_at(start + 8).ok_or_else(damaged)?);
                    pending.extend(children.into_iter().rev());
                }
                0x0d => {
                    for i in 0..cells {
                        let cell = u16_at(start + 8 + 2 * i).ok_or_else(damaged)?;
                        let row = self.row(&data, cell, offset).ok_or_else(damaged)?;
                        visit(&mut self.file, row);
                    }
                }
                _ if self.truncated => {}
                _ => return Err(damaged()),
            }
        }
        Ok(())
    }

    fn row(&self, page: &[u8], cell: usize, page_offset: u64) -> Option<Row> {
        let (length, rest) = varint(page.get(cell..)?)?;
        let (id, rest) = varint(rest)?;
        let length = usize::try_from(length).ok()?;
        let at = page.len() - rest.len();
        let most = self.usable - 35;
        let local_length = if length <= most {
            length
        } else {
            let least = (self.usable - 12) * 32 / 255 - 23;
            let fit = least + (length - least) % (self.usable - 4);
            if fit <= most {
                fit
            } else {
                least
            }
        };
        let head = page.get(at..at + local_length)?;
        let overflow = if local_length < length {
            let p = page.get(at + local_length..at + local_length + 4)?;
            u32::from_be_bytes([p[0], p[1], p[2], p[3]])
        } else {
            0
        };
        let (header, mut kinds) = varint(head)?;
        let header = usize::try_from(header).ok()?;
        kinds = kinds.get(..header.checked_sub(head.len() - kinds.len())?)?;
        let mut columns = Vec::new();
        let mut offset = header;
        while !kinds.is_empty() {
            let (kind, rest) = varint(kinds)?;
            columns.push((kind, offset));
            offset = offset.checked_add(column_size(kind))?;
            kinds = rest;
        }
        (offset <= length).then_some(Row {
            id: id as i64,
            columns,
            head: head.to_vec(),
            payload: Location {
                skip: 0,
                length,
                local: page_offset + at as u64,
                local_length,
                overflow,
                page_size: self.page_size,
                usable: self.usable,
            },
        })
    }
}

pub(super) fn scan(path: &Arc<PathBuf>) -> io::Result<Scan> {
    let mut db = Database::open(path)?;
    let mut tables = HashMap::new();
    // type, name, tbl_name, rootpage, sql
    db.rows(1, &mut |_, row| {
        if row.text(0).as_deref() == Some("table") {
            if let (Some(name), Some(root)) = (row.text(1), row.integer(3)) {
                tables.insert(name, root as u32);
            }
        }
    })?;
    let (Some(&topics), Some(&messages)) = (tables.get("topics"), tables.get("messages")) else {
        return Err(corrupt("a sqlite3 file, but not a rosbag2"));
    };
    let mut out = Scan::default();
    let mut by_id = HashMap::new();
    // id, name, type, serialization_format, ...
    db.rows(topics, &mut |_, row| {
        if let (Some(name), Some(kind), Some(encoding)) = (row.text(1), row.text(2), row.text(3)) {
            if wanted(&kind) {
                by_id.insert(row.id, out.topic(&name, &kind, &encoding));
            }
        }
    })?;
    // id, topic_id, timestamp, data
    let mut lost = false;
    db.rows(messages, &mut |file, row| {
        let (Some(id), Some(received), Some(&(kind, skip))) =
            (row.integer(1), row.integer(2), row.columns.get(3))
        else {
            return;
        };
        let Some(&topic) = by_id.get(&id) else {
            return;
        };
        let location = Location {
            skip,
            length: column_size(kind),
            ..row.payload
        };
        match location.read(file, HEAD) {
            Ok(head) => out.topics[topic].messages.push(Message {
                received,
                head,
                file: path.clone(),
                location: super::Location::Sqlite(location),
            }),
            Err(_) => lost = true,
        }
    })?;
    out.truncated = db.truncated || lost;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varints() {
        assert_eq!(varint(&[0x05, 7]), Some((5, &[7u8][..])));
        assert_eq!(varint(&[0x81, 0x00]), Some((128, &[][..])));
        assert_eq!(varint(&[0xff; 9]), Some((u64::MAX, &[][..])));
        assert_eq!(varint(&[0x81]), None);
    }
}
