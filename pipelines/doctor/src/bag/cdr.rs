//! The part of ROS 2's message encoding (little and big endian CDR) that the
//! sensor messages need.

pub(super) struct Cdr<'a> {
    data: &'a [u8],
    at: usize,
    little: bool,
}

impl<'a> Cdr<'a> {
    /// `None` without the four-byte encapsulation header of plain CDR.
    pub(super) fn new(message: &'a [u8]) -> Option<Self> {
        let (head, data) = message.split_at_checked(4)?;
        (head[0] == 0 && head[1] <= 1).then_some(Self {
            data,
            at: 0,
            little: head[1] == 1,
        })
    }

    pub(super) fn bytes(&mut self, count: usize) -> Option<&'a [u8]> {
        let out = self.data.get(self.at..self.at.checked_add(count)?)?;
        self.at += count;
        Some(out)
    }

    fn number<const N: usize>(&mut self) -> Option<[u8; N]> {
        // Alignment counts from the end of the encapsulation header.
        self.at = self.at.next_multiple_of(N);
        let mut out: [u8; N] = self.bytes(N)?.try_into().ok()?;
        if !self.little {
            out.reverse();
        }
        Some(out)
    }

    pub(super) fn u8(&mut self) -> Option<u8> {
        self.bytes(1).map(|b| b[0])
    }

    pub(super) fn u32(&mut self) -> Option<u32> {
        self.number().map(u32::from_le_bytes)
    }

    pub(super) fn f64s(&mut self, count: usize) -> Option<Vec<f64>> {
        // An empty sequence is not padded.
        if count.checked_mul(8)? > self.data.len() {
            return None;
        }
        (0..count)
            .map(|_| self.number().map(f64::from_le_bytes))
            .collect()
    }

    pub(super) fn string(&mut self) -> Option<String> {
        let length = self.u32()? as usize;
        let bytes = self.bytes(length)?;
        let text = bytes.strip_suffix(&[0]).unwrap_or(bytes);
        Some(String::from_utf8_lossy(text).into_owned())
    }

    /// `std_msgs/Header`: its stamp in nanoseconds.
    pub(super) fn header(&mut self) -> Option<i64> {
        let seconds = self.u32()? as i32;
        let nanoseconds = self.u32()?;
        self.string()?;
        Some(i64::from(seconds) * 1_000_000_000 + i64::from(nanoseconds))
    }
}
