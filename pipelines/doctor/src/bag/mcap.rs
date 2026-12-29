//! MCAP files (<https://mcap.dev/spec>), read front to back so that a file
//! without its closing index, from a recorder that was killed, still works.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
use std::path::PathBuf;
use std::sync::Arc;

use rayon::prelude::*;

use super::{corrupt, read_at, wanted, Message, Scan, HEAD};

pub(super) const MAGIC: [u8; 8] = [0x89, b'M', b'C', b'A', b'P', b'0', b'\r', b'\n'];

const SCHEMA: u8 = 0x03;
const CHANNEL: u8 = 0x04;
const MESSAGE: u8 = 0x05;
const CHUNK: u8 = 0x06;
const DATA_END: u8 = 0x0f;
/// No recorder writes chunks this large; a damaged size would.
const LARGEST: u64 = 4 << 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Compression {
    None,
    Lz4,
    Zstd,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Chunk {
    offset: u64,
    stored: usize,
    unpacked: usize,
    compression: Compression,
}

/// A message's data in the file, or in a chunk of it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Location {
    chunk: Option<Chunk>,
    offset: u64,
    length: usize,
}

impl Location {
    pub(super) fn read(
        &self,
        file: &mut File,
        cache: &mut Option<(u64, Vec<u8>)>,
    ) -> io::Result<Vec<u8>> {
        let Some(chunk) = self.chunk else {
            return read_at(file, self.offset, self.length);
        };
        if chunk.compression == Compression::None {
            return read_at(file, chunk.offset + self.offset, self.length);
        }
        if cache.as_ref().is_none_or(|(at, _)| *at != chunk.offset) {
            *cache = Some((chunk.offset, chunk.unpack(file)?));
        }
        cache
            .as_ref()
            .and_then(|(_, data)| {
                data.get(self.offset as usize..self.offset as usize + self.length)
            })
            .map(<[u8]>::to_vec)
            .ok_or_else(|| corrupt("message outside its chunk"))
    }
}

impl Chunk {
    fn unpack(&self, file: &mut File) -> io::Result<Vec<u8>> {
        let stored = read_at(file, self.offset, self.stored)?;
        if stored.len() < self.stored {
            return Err(corrupt("chunk cut short"));
        }
        let limit = self.unpacked as u64 + 1;
        let mut out = Vec::new();
        match self.compression {
            Compression::None => return Ok(stored),
            Compression::Lz4 => lz4_flex::frame::FrameDecoder::new(&stored[..])
                .take(limit)
                .read_to_end(&mut out)?,
            Compression::Zstd => ruzstd::decoding::StreamingDecoder::new(&stored[..])
                .map_err(|e| corrupt(&e.to_string()))?
                .take(limit)
                .read_to_end(&mut out)?,
        };
        if out.len() != self.unpacked {
            return Err(corrupt("chunk does not unpack to its size"));
        }
        Ok(out)
    }
}

/// Reads fields off the front of a record.
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn bytes(&mut self, count: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(count)?;
        self.0 = tail;
        Some(head)
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.bytes(2)?.try_into().ok()?))
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.bytes(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.bytes(8)?.try_into().ok()?))
    }
    fn string(&mut self) -> Option<String> {
        let length = self.u32()? as usize;
        Some(String::from_utf8_lossy(self.bytes(length)?).into_owned())
    }
}

/// A message before its channel is looked up.
struct Found {
    channel: u16,
    received: i64,
    head: Vec<u8>,
    location: Location,
}

#[derive(Default)]
struct Contents {
    schemas: HashMap<u16, String>,
    /// ID to topic, schema and encoding.
    channels: HashMap<u16, (String, u16, String)>,
    messages: Vec<Found>,
}

impl Contents {
    fn definition(&mut self, op: u8, record: &[u8]) -> Option<()> {
        let mut f = Fields(record);
        let id = f.u16()?;
        match op {
            SCHEMA => {
                self.schemas.insert(id, f.string()?);
            }
            CHANNEL => {
                let schema = f.u16()?;
                self.channels.insert(id, (f.string()?, schema, f.string()?));
            }
            _ => {}
        }
        Some(())
    }

    /// `record` is the message's record or its start; `data` places the
    /// record.
    fn message(&mut self, record: &[u8], length: usize, chunk: Option<Chunk>, offset: u64) {
        let mut f = Fields(record);
        let parts = (|| Some((f.u16()?, f.u32()?, f.u64()?, f.u64()?)))();
        if let Some((channel, _, received, _)) = parts {
            self.messages.push(Found {
                channel,
                received: received as i64,
                head: f.0[..f.0.len().min(HEAD)].to_vec(),
                location: Location {
                    chunk,
                    offset: offset + 22,
                    length: length - 22,
                },
            });
        }
    }

    fn chunk(file: &PathBuf, chunk: Chunk) -> io::Result<Self> {
        let data = chunk.unpack(&mut File::open(file)?)?;
        let mut out = Self::default();
        let mut at = 0;
        while let Some(head) = data.get(at..at + 9) {
            let length = u64::from_le_bytes(head[1..].try_into().unwrap_or_default());
            let start = at + 9;
            let Some(record) = usize::try_from(length)
                .ok()
                .and_then(|length| data.get(start..start.checked_add(length)?))
            else {
                return Err(corrupt("record outside its chunk"));
            };
            match head[0] {
                MESSAGE => out.message(record, record.len(), Some(chunk), start as u64),
                op => drop(out.definition(op, record)),
            }
            at = start + record.len();
        }
        Ok(out)
    }
}

pub(super) fn scan(path: &Arc<PathBuf>) -> io::Result<Scan> {
    let mut file = File::open(&**path)?;
    let size = file.metadata()?.len();
    let mut truncated = false;
    let mut loose = Contents::default();
    let mut chunks = Vec::new();
    let mut at = MAGIC.len() as u64;
    loop {
        let head = read_at(&mut file, at, 9)?;
        let Ok(length) = <[u8; 8]>::try_from(head.get(1..).unwrap_or_default()) else {
            truncated = true;
            break;
        };
        let (op, length, start) = (head[0], u64::from_le_bytes(length), at + 9);
        if op == DATA_END {
            break;
        }
        if length > LARGEST || start.saturating_add(length) > size {
            truncated = true;
            break;
        }
        match op {
            CHUNK => {
                let record = read_at(&mut file, start, 128)?;
                let mut f = Fields(&record);
                let parts = (|| {
                    let (_, _, unpacked, _) = (f.u64()?, f.u64()?, f.u64()?, f.u32()?);
                    let compression = f.string()?;
                    Some((unpacked, compression, f.u64()?))
                })();
                let (unpacked, compression, stored) =
                    parts.ok_or_else(|| corrupt("damaged chunk header"))?;
                let used = (record.len() - f.0.len()) as u64;
                if used + stored > length || unpacked > LARGEST {
                    return Err(corrupt("damaged chunk header"));
                }
                chunks.push(Chunk {
                    offset: start + used,
                    stored: stored as usize,
                    unpacked: unpacked as usize,
                    compression: match compression.as_str() {
                        "" => Compression::None,
                        "lz4" => Compression::Lz4,
                        "zstd" => Compression::Zstd,
                        other => {
                            return Err(corrupt(&format!("chunk compression '{other}' unknown")))
                        }
                    },
                });
            }
            MESSAGE if length >= 22 => {
                let record = read_at(&mut file, start, (length as usize).min(HEAD + 22))?;
                loose.message(&record, length as usize, None, start);
            }
            SCHEMA | CHANNEL => {
                let record = read_at(&mut file, start, length as usize)?;
                loose.definition(op, &record);
            }
            _ => {}
        }
        at = start + length;
    }

    let parts: Vec<io::Result<Contents>> = chunks
        .par_iter()
        .map(|chunk| Contents::chunk(path, *chunk))
        .collect();
    let mut contents = vec![loose];
    for part in parts {
        match part {
            Ok(part) => contents.push(part),
            Err(_) => truncated = true,
        }
    }
    // A definition may stand in an earlier chunk than its messages.
    let (mut schemas, mut channels) = (HashMap::new(), HashMap::new());
    for part in &mut contents {
        schemas.extend(part.schemas.drain());
        channels.extend(part.channels.drain());
    }
    let mut out = Scan {
        truncated,
        ..Default::default()
    };
    let topics: HashMap<u16, usize> = channels
        .iter()
        .filter_map(|(id, (name, schema, encoding))| {
            let kind = schemas.get(schema).filter(|kind| wanted(kind))?;
            Some((*id, out.topic(name, kind, encoding)))
        })
        .collect();
    for message in contents.into_iter().flat_map(|part| part.messages) {
        if let Some(&topic) = topics.get(&message.channel) {
            out.topics[topic].messages.push(Message {
                received: message.received,
                head: message.head,
                file: path.clone(),
                location: super::Location::Mcap(message.location),
            });
        }
    }
    Ok(out)
}
