//! What the checks found, as text and as JSON.

use std::fmt;

use serde::Serialize;

/// How much a finding matters, worst first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// SLAM will most likely fail until this is fixed.
    Error,
    /// SLAM may run, but worse than it could.
    Warning,
    /// The check could not be done, so it says nothing either way.
    Skipped,
    /// Checked and fine.
    Ok,
}

/// The result of one check.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Finding {
    /// Stable identifier, e.g. `extrinsics-inverted`.
    pub id: &'static str,
    pub severity: Severity,
    /// The problem in a few words.
    pub title: String,
    /// What was measured.
    pub evidence: String,
    /// What to do about it; empty when there is nothing to do.
    pub fix: String,
    /// The photos it is about, when it is about some of them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
}

/// Every check's [`Finding`].
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Report {
    pub findings: Vec<Finding>,
}

impl Report {
    pub fn push(
        &mut self,
        severity: Severity,
        id: &'static str,
        title: impl Into<String>,
        evidence: impl Into<String>,
        fix: impl Into<String>,
    ) {
        self.findings.push(Finding {
            id,
            severity,
            title: title.into(),
            evidence: evidence.into(),
            fix: fix.into(),
            images: Vec::new(),
        });
    }

    pub(crate) fn error(
        &mut self,
        id: &'static str,
        title: impl Into<String>,
        evidence: impl Into<String>,
        fix: impl Into<String>,
    ) {
        self.push(Severity::Error, id, title, evidence, fix);
    }

    pub(crate) fn warning(
        &mut self,
        id: &'static str,
        title: impl Into<String>,
        evidence: impl Into<String>,
        fix: impl Into<String>,
    ) {
        self.push(Severity::Warning, id, title, evidence, fix);
    }

    pub(crate) fn skipped(
        &mut self,
        id: &'static str,
        title: impl Into<String>,
        evidence: impl Into<String>,
    ) {
        self.push(Severity::Skipped, id, title, evidence, "");
    }

    pub(crate) fn ok(
        &mut self,
        id: &'static str,
        title: impl Into<String>,
        evidence: impl Into<String>,
    ) {
        self.push(Severity::Ok, id, title, evidence, "");
    }

    /// Worst findings first, otherwise in the order of the checks.
    pub fn sort(&mut self) {
        self.findings.sort_by_key(|finding| finding.severity);
    }

    pub fn count(&self, severity: Severity) -> usize {
        self.findings
            .iter()
            .filter(|finding| finding.severity == severity)
            .count()
    }

    pub(crate) fn has(&self, id: &str) -> bool {
        self.findings.iter().any(|f| f.id == id)
    }

    /// The errors' and warnings' identifiers.
    pub fn problems(&self) -> Vec<&'static str> {
        self.findings
            .iter()
            .filter(|f| matches!(f.severity, Severity::Error | Severity::Warning))
            .map(|f| f.id)
            .collect()
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for finding in &self.findings {
            let mark = match finding.severity {
                Severity::Error => "✗",
                Severity::Warning => "!",
                Severity::Skipped => "?",
                Severity::Ok => "✓",
            };
            if finding.severity == Severity::Ok {
                writeln!(f, "{mark} {}: {}", finding.title, finding.evidence)?;
                continue;
            }
            writeln!(f, "{mark} {}  [{}]", finding.title, finding.id)?;
            writeln!(f, "    {}", finding.evidence)?;
            if !finding.fix.is_empty() {
                writeln!(f, "    → {}", finding.fix)?;
            }
        }
        let (errors, warnings, skipped) = (
            self.count(Severity::Error),
            self.count(Severity::Warning),
            self.count(Severity::Skipped),
        );
        writeln!(f)?;
        write!(
            f,
            "{errors} error(s), {warnings} warning(s), {skipped} check(s) not possible"
        )
    }
}
