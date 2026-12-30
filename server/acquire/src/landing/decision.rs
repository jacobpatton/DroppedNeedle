//! From recorded checks to one decision.
//!
//! The file checks run first; a rejection or hold there ends the landing
//! before any lookup. Then the match checks run on the matching outcome,
//! and when nothing objects the file plan says what imports. Pure: the
//! caller runs the lookup and acts on the decision.

use std::collections::HashMap;

use super::matching::{FilePlan, MatchState, MatchSummary, multidisc, plan_holding};
use super::probe::Landing;
use super::specs::{
    Check, QualityPolicy, Rejection, Subject, Target, Verdict, artist_conflicts, file_specs,
    match_specs, run, worst,
};

/// What to do with a landing.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// Publish the planned files (and hold the planned holds).
    Import(FilePlan),
    /// Keep every audio file for a person.
    Hold {
        code: crate::reason::Reason,
        detail: String,
    },
    /// Not importable.
    Reject(Rejection),
}

/// The decision plus every check behind it.
#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub checks: Vec<Check>,
    pub outcome: Outcome,
    /// The release the files were matched to, when one was.
    pub release_mbid: Option<String>,
    pub distance: Option<f64>,
}

/// The file checks alone. `Some` when they already decide the landing.
pub fn check_files(
    target: &Target,
    landing: &Landing,
    policy: &QualityPolicy,
) -> (Vec<Check>, Option<Outcome>) {
    let subject = Subject {
        target,
        landing,
        policy,
        matched: None,
        heard: None,
    };
    let checks = run(&file_specs(), &subject);
    let outcome = worst(&checks).map(outcome_of);
    (checks, outcome)
}

/// The full decision once matching ran. `heard` is AcoustID's answer for
/// the paired files, when it was asked. A file whose own artist tag names
/// someone else is held on its own.
pub fn decide(
    target: &Target,
    landing: &Landing,
    policy: &QualityPolicy,
    matched: &MatchSummary,
    heard: Option<&HashMap<String, Vec<String>>>,
    mut checks: Vec<Check>,
) -> Decision {
    let subject = Subject {
        target,
        landing,
        policy,
        matched: Some(matched),
        heard,
    };
    // A lone file without an album manifest goes through ordinary intake.
    // A requested subset needs only its own positions, not the entire release.
    let album = matched.best().filter(|found| {
        !target.is_track
            && (landing.audio.len() > 1
                || target.expected_track_count.is_some_and(|count| count > 1)
                || !target.album_wanted.is_empty())
            && multidisc(&found.release)
    });
    if let MatchState::UnsafePositions(detail) = matched.state {
        checks.push(position_hold(detail));
    } else if album.is_some_and(|found| {
        found.scored.missing.iter().any(|&index| {
            let track = &found.release.tracks[index];
            !matched.owns(track)
                && (target.album_wanted.is_empty()
                    || target.album_wanted.contains(&(track.disc, track.position)))
        })
    }) {
        checks.push(position_hold(
            "The album is missing one or more required disc and track positions",
        ));
    } else {
        checks.extend(run(&match_specs(), &subject));
    }
    let outcome = match worst(&checks).map(outcome_of) {
        Some(outcome) => outcome,
        None => {
            let conflicting = matched
                .best()
                .map(|found| artist_conflicts(target, landing, found))
                .unwrap_or_default();
            let plan = plan_holding(matched, target, landing.audio.len(), &conflicting);
            if album.is_some()
                && ((target.album_wanted.is_empty() && !plan.complete)
                    || !plan.extra.is_empty()
                    || !plan.held.is_empty())
            {
                let check =
                    position_hold("The multi-disc album cannot be imported as one complete set");
                let outcome = outcome_of(&check.verdict);
                checks.push(check);
                outcome
            } else {
                Outcome::Import(plan)
            }
        }
    };
    Decision {
        checks,
        outcome,
        release_mbid: matched.best().map(|found| found.release.id.clone()),
        distance: matched.best().map(|found| found.scored.library_distance()),
    }
}

fn position_hold(detail: &str) -> Check {
    Check {
        spec: "release_positions",
        verdict: Verdict::Hold {
            code: crate::reason::Reason::NoAlbumMatch,
            detail: detail.into(),
        },
    }
}

fn outcome_of(verdict: &Verdict) -> Outcome {
    match verdict {
        Verdict::Reject(rejection) => Outcome::Reject(rejection.clone()),
        Verdict::Hold { code, detail } => Outcome::Hold {
            code: *code,
            detail: detail.clone(),
        },
        // `worst` only returns holds and rejections.
        Verdict::Accept { .. } => Outcome::Import(FilePlan::default()),
    }
}
