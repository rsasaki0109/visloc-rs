//! rosbag2's sqlite3 files.

use std::collections::HashMap;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;

use super::{corrupt, wanted, Message, Scan, HEAD};
use crate::sqlite::Database;

pub(super) fn scan(path: &Arc<PathBuf>) -> io::Result<Scan> {
    let mut db = Database::open(path)?;
    let tables = db.tables()?;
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
        let (Some(id), Some(received), Some(location)) =
            (row.integer(1), row.integer(2), row.location(3))
        else {
            return;
        };
        let Some(&topic) = by_id.get(&id) else {
            return;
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
