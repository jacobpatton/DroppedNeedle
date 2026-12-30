//! Match landed files to the requested release.
//!
//! The library's matching engine does the scoring; this module feeds it
//! the way Lidarr's import does for a grabbed album: candidates restricted
//! to the requested release group (the pinned edition first, then the
//! release the files' tags name, then the group's editions from its
//! listing, or from a title search when the group cannot be listed), and
//! the closest conflict-free edition wins. Recording ids on
//! the files that no candidate carries are looked up first, in case
//! MusicBrainz merged them. Then it plans the files: what imports, what is
//! already in the library, what is held because its tags name another
//! track, and what the release does not account for at all.

use std::collections::{HashMap, HashSet};

use super::ports::{LandingLibrary, OwnedTracks};
use super::probe::{LandedFile, Landing};
use super::specs::{
    Target, album_version, file_artist_tag, folded_words, has_unwanted_tribute_marker,
    normalized_isrcs, words_within,
};
use crate::edition::EditionMode;
use droppedneedle_library::identify::providers::GROUP_FETCH;
use droppedneedle_library::identify::sources::ReleaseHit;
use droppedneedle_library::matching::decide::{ACCEPT_ALBUM, ACCEPT_TRACK, EDITION_COHORT};
use droppedneedle_library::matching::model::credit_text;
use droppedneedle_library::matching::score::{LENGTH_GRACE_SECS, NAME_GATE, TrackPair};
use droppedneedle_library::matching::strings::{
    artist_dist, artist_subset, fold, string_dist, strip_edition_words,
};
use droppedneedle_library::matching::{
    LocalAlbum, LocalTrack, Release, ReleaseMatch, ReleaseTrack, usable_mbid,
};
use droppedneedle_library::matching::{match_release, unknown_recordings};
use droppedneedle_providers::RequestPriority;

/// The landing is background work: nobody waits on it.
const PRIORITY: RequestPriority = RequestPriority::BackgroundSync;

/// Editions of the requested group fetched after a title search, used
/// when the group's own listing is empty.
const PER_GROUP: usize = 3;

/// How the lookup went.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatchState {
    /// A conflict-free release was scored.
    Matched,
    /// MusicBrainz knows no release of the requested group to compare.
    NoCandidate,
    /// Every candidate is vetoed by the files' own MusicBrainz ids.
    Contradictory,
    /// No candidate can place the files at their stated disc and track.
    UnsafePositions(&'static str),
    /// MusicBrainz could not answer; try again later.
    Unavailable(String),
}

/// The chosen release and how the files scored against it.
#[derive(Debug, Clone)]
pub struct FoundRelease {
    pub release: Release,
    pub scored: ReleaseMatch,
}

/// Outcome of checking whether landed files tagged with another pressing of
/// the same release group are content-equivalent to the pinned edition.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum SiblingCheck {
    #[default]
    None,
    /// Files are tagged with another pressing of the same release group,
    /// `tagged_release.tracks` has identical track count and canonical
    /// `recording_id`s as `pinned.tracks`, and files will be retagged to `pinned`.
    EquivalentRetag { source_release_id: String },
    /// Same release group and identical tracklist/recordings, but global
    /// `import_write_tags` is off or an audio format is not writable.
    EquivalentReadOnlyTags { source_release_id: String },
    /// Same release group, but tracklist or recordings genuinely differ
    /// (e.g., Standard vs Deluxe, or 1977 Original vs 2011 Remaster).
    TracklistDiffers { source_release_id: String },
}

/// Outcome of checking whether a 1-track single album download landed as
/// the matching song sitting on the artist's non-compilation parent album or EP.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SingleFromParent {
    /// Proven by recording MBID, ISRC+length, or clean untagged metadata;
    /// global tag writing is on and format is writable.
    Retag {
        parent_album: String,
        parent_recording_id: Option<String>,
    },
    /// Parent album/EP track by the same artist with matching title and length
    /// (<= 10s), awaiting AcoustID confirmation in `decide_hearing`.
    NeedsHearing {
        parent_album: String,
        parent_recording_id: Option<String>,
    },
    /// Matched parent album/EP track, but `import_write_tags` is off or
    /// format is not writable (must Hold as AlbumVersionOnly, never Reject).
    ReadOnlyTags { parent_album: String },
}

/// The matching outcome the specs read.
#[derive(Debug, Clone)]
pub struct MatchSummary {
    pub state: MatchState,
    pub found: Option<FoundRelease>,
    /// Releases considered and their library distance, for the record.
    pub considered: Vec<(String, f64)>,
    /// Tracks of the group the library already holds.
    pub owned: OwnedTracks,
    /// For a single the person chose to take from its album: files tagged
    /// as a track of another group's release, by file index, with the
    /// recording their tags name. Matched without their ids.
    pub album_copies: HashMap<usize, String>,
    /// For a song request: files of another edition of the album, by file
    /// index, with the release their tags name ([`set_aside_editions`]).
    pub set_aside: HashMap<usize, String>,
    /// For a preferred or pinned edition: the release the files' tags name,
    /// when MusicBrainz places it in another release group.
    pub other_album: Option<String>,
    /// For a preferred edition: the release group MusicBrainz currently places
    /// that preferred edition in (may differ from `target.release_group_mbid`
    /// when the requested group was merged).
    pub preferred_group: Option<String>,
    /// For a pinned album edition: outcome of comparing a majority-tagged
    /// sibling pressing against the pinned release tracklist.
    pub sibling_check: SiblingCheck,
    /// For a 1-track single album download: outcome of accepting the song
    /// from the artist's non-compilation parent album or EP.
    pub single_from_parent: Option<SingleFromParent>,
}

impl MatchSummary {
    /// The scored release, when one was found.
    pub fn best(&self) -> Option<&FoundRelease> {
        self.found.as_ref()
    }

    /// Whether the library already holds this release track.
    pub fn owns(&self, track: &ReleaseTrack) -> bool {
        self.owned
            .release_tracks
            .contains(&track.id.to_ascii_lowercase())
            || self
                .owned
                .recordings
                .contains(&track.recording_id.to_ascii_lowercase())
    }
}

impl FoundRelease {
    /// For a track download, the pair that is the requested track: by
    /// recording MBID, else (on the release acquisition resolved the track
    /// to) by its position there, else by title, else the only pair there
    /// is.
    pub fn requested_pair(&self, target: &Target) -> Option<&TrackPair> {
        let track_of = |pair: &&TrackPair| &self.release.tracks[pair.track];
        let by_position = || {
            let (release, wanted) = target.album_positions.as_ref()?;
            if !self.release.answers_to(release) {
                return None;
            }
            self.scored.pairs.iter().find(|pair| {
                let track = track_of(pair);
                wanted
                    .iter()
                    .any(|at| at.disc == track.disc && at.track == track.position)
            })
        };
        if let Some(recording) = target.recording_mbid.as_deref() {
            return self
                .scored
                .pairs
                .iter()
                .find(|pair| track_of(pair).recording_id.eq_ignore_ascii_case(recording))
                .or_else(by_position);
        }
        if let Some(pair) = by_position() {
            return Some(pair);
        }
        if let Some(title) = target.track_title.as_deref() {
            return self
                .scored
                .pairs
                .iter()
                .filter(|pair| string_dist(&track_of(pair).title, title) <= 0.2)
                .min_by(|a, b| a.distance.total_cmp(&b.distance));
        }
        match self.scored.pairs.as_slice() {
            [only] => Some(only),
            _ => None,
        }
    }
}

/// The files as the matching engine sees them. Untagged files fall back
/// to the file name ("03 - Title.flac") and the disc folder ("CD2"), and
/// an untagged album takes the requested names.
/// Those names prove nothing: a download's untagged files import only with
/// other evidence of their artist (`specs::artist_proof`).
pub fn local_album(files: &[LandedFile], target: &Target) -> LocalAlbum {
    let mut dropped = 0;
    let tracks: Vec<LocalTrack> = files
        .iter()
        .enumerate()
        .map(|(index, file)| {
            let (name_disc, number, name_title) = file_name_parts(file);
            let tag = &file.tag;
            LocalTrack {
                id: index.to_string(),
                title: if tag.title.trim().is_empty() {
                    name_title
                } else {
                    tag.title.trim().to_owned()
                },
                artist: tag.artist.trim().to_owned(),
                track_number: if tag.track_number > 0 {
                    tag.track_number
                } else {
                    number.unwrap_or(0)
                },
                disc_number: if tag.disc_number_tagged || tag.disc_number > 1 {
                    tag.disc_number
                } else {
                    name_disc.or_else(|| disc_folder(file)).unwrap_or(1)
                },
                duration_secs: file.header.duration_seconds,
                duration_measured: file.header.duration_measured,
                recording_mbid: usable_mbid(tag.musicbrainz_recording_id.as_deref(), &mut dropped),
                release_track_mbid: usable_mbid(
                    tag.musicbrainz_release_track_id.as_deref(),
                    &mut dropped,
                ),
                release_mbid: usable_mbid(tag.musicbrainz_release_id.as_deref(), &mut dropped),
                fingerprint_recordings: Vec::new(),
                // Only library identification lets an ISRC overrule ids.
                isrcs: Vec::new(),
            }
        })
        .collect();
    if dropped > 0 {
        tracing::debug!(
            dropped,
            "malformed MusicBrainz ids in tags left out of matching"
        );
    }
    let album_name = most_common(files.iter().map(album_tag));
    let artist_tag = most_common(files.iter().map(|file| {
        file.tag
            .album_artist
            .as_deref()
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .unwrap_or(file.tag.artist.trim())
    }));
    let folder = files.iter().find_map(|file| {
        file.path
            .parent()
            .and_then(|dir| dir.file_name())
            .map(|name| name.to_string_lossy().into_owned())
            .filter(|name| !name.is_empty())
    });
    LocalAlbum {
        title: album_name.unwrap_or_else(|| target.album_title.clone()),
        artist: artist_tag.unwrap_or_else(|| target.artist_name.clone()),
        year: files.iter().find_map(|file| file.tag.year).or(target.year),
        is_compilation: files.iter().any(|file| file.tag.compilation),
        tracks,
        folder,
        ..LocalAlbum::default()
    }
}

/// Gather the candidates and score them. MusicBrainz failures come back
/// as [`MatchState::Unavailable`] so the landing waits instead of
/// guessing.
pub async fn find(
    library: &dyn LandingLibrary,
    target: &Target,
    landing: &Landing,
) -> MatchSummary {
    let mut local = local_album(&landing.audio, target);
    let owned = if target.release_group_mbid.is_empty() {
        OwnedTracks::default()
    } else {
        library
            .owned(&target.release_group_mbid, target.planned_album_id())
            .await
    };
    let recalled = async {
        let Recalled {
            releases,
            other_album,
            tagged_release,
            preferred_group,
        } = recall(library, target, &local).await?;
        let album_copies = take_album_copies(library, target, &mut local, &releases).await?;
        let set_aside = set_aside_editions(target, &landing.audio, &mut local, &releases);
        let aliases = merged_recordings(library, &local, &releases, PRIORITY).await?;
        Ok::<_, String>((
            releases,
            aliases,
            album_copies,
            set_aside,
            other_album,
            tagged_release,
            preferred_group,
        ))
    };
    let (
        releases,
        aliases,
        album_copies,
        set_aside,
        other_album,
        recalled_tagged_release,
        preferred_group,
    ) = match recalled.await {
        Ok(recalled) => recalled,
        Err(detail) => {
            return MatchSummary {
                state: MatchState::Unavailable(detail),
                found: None,
                considered: Vec::new(),
                owned,
                album_copies: HashMap::new(),
                set_aside: HashMap::new(),
                other_album: None,
                preferred_group: None,
                sibling_check: SiblingCheck::None,
                single_from_parent: None,
            };
        }
    };
    let pinned_release = (target.edition_mode == EditionMode::Pinned
        && !target.is_track
        && target.release_mbid.is_some())
    .then(|| releases.first().cloned())
    .flatten();
    let recalled_releases: Vec<Release> = if !target.is_track
        && landing.audio.len() == 1
        && releases.iter().any(|release| release.tracks.len() == 1)
    {
        releases.clone()
    } else {
        Vec::new()
    };
    let mut summary = choose(&local, &landing.audio, releases, &aliases, target);
    summary.owned = owned;
    summary.album_copies = album_copies;
    summary.set_aside = set_aside;
    summary.other_album = other_album;
    summary.preferred_group = preferred_group;
    let sibling_tagged_release = if let Some(pinned) = pinned_release
        && let Some(tagged) = local.tagged_release()
        && !pinned.answers_to(&tagged)
    {
        check_pinned_sibling(
            library,
            target,
            landing,
            &local,
            pinned,
            &tagged,
            &aliases,
            &mut summary,
        )
        .await
    } else {
        TaggedReleaseLookup::NotChecked
    };
    // A proven wrong album or pressing belongs to the normal rejection gate.
    if matches!(summary.state, MatchState::UnsafePositions(_))
        && (summary.other_album.is_some()
            || matches!(summary.sibling_check, SiblingCheck::TracklistDiffers { .. }))
    {
        summary.state = MatchState::Contradictory;
    }
    if !target.is_track
        && landing.audio.len() == 1
        && !summary
            .best()
            .is_some_and(|found| multidisc(&found.release))
        && !recalled_releases.is_empty()
        // Parent-album numbering is not the single's numbering. Never let
        // that exception rescue an unsafe multi-track album.
        && (!matches!(summary.state, MatchState::UnsafePositions(_))
            || recalled_releases.iter().all(|release| release.tracks.len() == 1))
        && !matches!(summary.state, MatchState::Unavailable(_))
        && summary.sibling_check == SiblingCheck::None
    {
        check_single_from_parent(
            library,
            target,
            landing,
            &local,
            &recalled_releases,
            recalled_tagged_release.or(sibling_tagged_release),
            &aliases,
            &mut summary,
        )
        .await;
    }
    summary
}

/// Result of looking up `local.tagged_release()` during [`recall`] or
/// [`check_pinned_sibling`], distinguishing an unchecked MBID from one that
/// already returned `Ok(None)`.
enum TaggedReleaseLookup {
    NotChecked,
    Checked(Option<Box<Release>>),
}

impl TaggedReleaseLookup {
    fn checked(found: Option<Release>) -> Self {
        Self::Checked(found.map(Box::new))
    }

    fn or(self, other: Self) -> Self {
        match self {
            Self::Checked(found) => Self::Checked(found),
            Self::NotChecked => other,
        }
    }
}

/// Check whether a 1-track single album download landed as the same song from
/// the artist's non-compilation parent album or EP across the 4 proof paths
/// (recording MBID, ISRC + length, clean untagged metadata + length, or
/// AcoustID confirmation via `decide_hearing`).
#[allow(clippy::too_many_arguments)]
async fn check_single_from_parent(
    library: &dyn LandingLibrary,
    target: &Target,
    landing: &Landing,
    local: &LocalAlbum,
    recalled_releases: &[Release],
    tagged_release_lookup: TaggedReleaseLookup,
    aliases: &HashMap<String, String>,
    summary: &mut MatchSummary,
) {
    let Some(file) = landing.audio.first() else {
        return;
    };
    let file_artist = file_artist_tag(file);
    if file.tag.compilation || is_various(file_artist) || is_various(&file.tag.artist) {
        return;
    }
    let in_target_group = |group_id: &str| {
        if group_id.is_empty() {
            return false;
        }
        (!target.release_group_mbid.is_empty()
            && group_id.eq_ignore_ascii_case(&target.release_group_mbid))
            || summary
                .preferred_group
                .as_deref()
                .filter(|group| !group.is_empty())
                .is_some_and(|group| group_id.eq_ignore_ascii_case(group))
    };

    // Inspect the file's tagged release (if any) once, reusing any lookup
    // already performed by `recall()` or `check_pinned_sibling()`. If the
    // file is already tagged as a release in the target release group, it is
    // not a parent-album copy and must never activate `SingleFromParent`.
    let mut loaded_tagged_release: Option<Release> = None;
    let mut tagged_in_other_group = false;
    if let Some(tagged) = local.tagged_release() {
        if recalled_releases
            .iter()
            .any(|release| release.answers_to(&tagged))
        {
            return;
        }
        let found = match tagged_release_lookup {
            TaggedReleaseLookup::Checked(found) => found.map(|release| *release),
            TaggedReleaseLookup::NotChecked => match library.release(&tagged, PRIORITY).await {
                Ok(found) => found,
                Err(error) => {
                    summary.state = MatchState::Unavailable(error.0);
                    summary.found = None;
                    summary.single_from_parent = None;
                    return;
                }
            },
        };
        if let Some(release) = found {
            if in_target_group(&release.release_group_id) {
                return;
            }
            if release.is_various_artists()
                || release
                    .secondary_types
                    .iter()
                    .any(|t| t.eq_ignore_ascii_case("compilation"))
            {
                return;
            }
            tagged_in_other_group = true;
            loaded_tagged_release = Some(release);
        }
    }

    let tagged_group_mbid = file
        .tag
        .musicbrainz_release_group_id
        .as_deref()
        .and_then(|id| usable_mbid(Some(id), &mut 0));
    if !tagged_in_other_group && tagged_group_mbid.as_deref().is_some_and(&in_target_group) {
        return;
    }
    let group_tag_in_other_group = tagged_group_mbid
        .as_deref()
        .is_some_and(|group| !target.release_group_mbid.is_empty() && !in_target_group(group));

    let album = album_tag(file);
    let file_title = match file.tag.title.trim() {
        "" => file_name_parts(file).2,
        tagged => tagged.to_owned(),
    };
    if file_title.trim().is_empty() || file_artist.is_empty() {
        return;
    }

    let raw_file_rec = usable_mbid(file.tag.musicbrainz_recording_id.as_deref(), &mut 0);
    let mut resolved_aliases = aliases.clone();
    let file_rec = raw_file_rec.as_ref().map(|id| {
        resolved_aliases
            .get(id)
            .cloned()
            .unwrap_or_else(|| id.clone())
    });
    let file_isrcs = normalized_isrcs(&file.tag.edition.isrcs);
    let writable = target.writes_tags && droppedneedle_library::tags::save::writable(file.format);
    let parent_album_name = if !album.is_empty() {
        album.to_owned()
    } else if let Some(rel) = loaded_tagged_release
        .as_ref()
        .filter(|rel| !rel.title.trim().is_empty())
    {
        rel.title.clone()
    } else {
        "parent album".to_owned()
    };

    let mut looked_up_single_recs: HashSet<String> = HashSet::new();
    let mut best_match: Option<(u8, f64, Release, ReleaseMatch, SingleFromParent)> = None;
    let artists_agree = |have: &str, want: &str| {
        artist_dist(have, want) <= NAME_GATE
            || words_within(have, want)
            || artist_subset(have, want)
    };

    for release in recalled_releases
        .iter()
        .filter(|release| release.tracks.len() == 1)
    {
        if !target.release_group_mbid.is_empty() && !in_target_group(&release.release_group_id) {
            continue;
        }
        let Some(single_track) = release.tracks.first() else {
            continue;
        };
        let album_differs = !album.is_empty()
            && string_dist(
                &strip_edition_words(album),
                &strip_edition_words(&release.title),
            ) > NAME_GATE;
        if !(album_differs || tagged_in_other_group || group_tag_in_other_group) {
            continue;
        }

        let release_artist = release.artist_text();
        let expected_artist = if release_artist.trim().is_empty() {
            target.artist_name.as_str()
        } else {
            release_artist.as_str()
        };
        if expected_artist.trim().is_empty() {
            continue;
        }
        let artist_words = folded_words(expected_artist);
        let has_tribute = has_unwanted_tribute_marker(file_artist, &artist_words)
            || has_unwanted_tribute_marker(&file.tag.artist, &artist_words)
            || file
                .tag
                .album_artist
                .as_deref()
                .is_some_and(|aa| has_unwanted_tribute_marker(aa, &artist_words));
        if has_tribute {
            continue;
        }
        if !artists_agree(file_artist, expected_artist) {
            continue;
        }
        let track_artist = file.tag.artist.trim();
        if !track_artist.is_empty() {
            let single_track_credit = credit_text(&single_track.artists);
            let track_artist_agrees = artists_agree(track_artist, expected_artist)
                || (!single_track_credit.trim().is_empty()
                    && artists_agree(track_artist, &single_track_credit));
            if !track_artist_agrees {
                continue;
            }
        }

        let title_dist = string_dist(
            &strip_edition_words(&file_title),
            &strip_edition_words(&single_track.title),
        );
        if title_dist > NAME_GATE {
            continue;
        }

        let raw_single_rec = single_track.recording_id.trim().to_ascii_lowercase();
        let mut single_rec = resolved_aliases
            .get(&raw_single_rec)
            .cloned()
            .unwrap_or_else(|| raw_single_rec.clone());
        if let Some(f_rec) = file_rec.as_deref()
            && !single_rec.is_empty()
            && !f_rec.eq_ignore_ascii_case(&single_rec)
            && looked_up_single_recs.insert(raw_single_rec.clone())
        {
            match library.canonical_recording(&raw_single_rec, PRIORITY).await {
                Ok(Some(canon)) => {
                    let canon = canon.trim().to_ascii_lowercase();
                    if !canon.is_empty() && canon != raw_single_rec {
                        resolved_aliases.insert(raw_single_rec.clone(), canon.clone());
                        single_rec = canon;
                    }
                }
                Ok(None) => {}
                Err(error) => {
                    summary.state = MatchState::Unavailable(error.0);
                    summary.found = None;
                    summary.single_from_parent = None;
                    return;
                }
            }
        }

        let file_dur = file.header.duration_seconds.filter(|secs| *secs > 0.0);
        let track_dur = single_track
            .length_ms
            .filter(|ms| *ms > 0)
            .map(|ms| ms as f64 / 1000.0);
        let duration_within_grace = match (file_dur, track_dur) {
            (Some(have), Some(want)) => (have - want).abs() <= LENGTH_GRACE_SECS,
            _ => true,
        };
        let both_known_within_grace = match (file_dur, track_dur) {
            (Some(have), Some(want)) => (have - want).abs() <= LENGTH_GRACE_SECS,
            _ => false,
        };

        let proof1 = file_rec
            .as_deref()
            .is_some_and(|f| !single_rec.is_empty() && f.eq_ignore_ascii_case(&single_rec));
        let track_isrcs = normalized_isrcs(&single_track.isrcs);
        let proof2 = !proof1
            && !file_isrcs.is_empty()
            && !file_isrcs.is_disjoint(&track_isrcs)
            && duration_within_grace;
        let proof4 = file_rec.is_none()
            && (both_known_within_grace || (track_dur.is_none() && title_dist <= 0.15));
        let proof3 = !proof1 && !proof2 && file_rec.is_some() && duration_within_grace;

        let (rank, outcome) = if proof1 {
            let parent_recording_id = raw_file_rec
                .as_ref()
                .filter(|id| !id.eq_ignore_ascii_case(&single_track.recording_id))
                .cloned();
            (
                0u8,
                if writable {
                    SingleFromParent::Retag {
                        parent_album: parent_album_name.clone(),
                        parent_recording_id,
                    }
                } else {
                    SingleFromParent::ReadOnlyTags {
                        parent_album: parent_album_name.clone(),
                    }
                },
            )
        } else if proof2 {
            (
                1u8,
                if writable {
                    SingleFromParent::Retag {
                        parent_album: parent_album_name.clone(),
                        parent_recording_id: file_rec.clone(),
                    }
                } else {
                    SingleFromParent::ReadOnlyTags {
                        parent_album: parent_album_name.clone(),
                    }
                },
            )
        } else if proof4 {
            (
                2u8,
                if writable {
                    SingleFromParent::Retag {
                        parent_album: parent_album_name.clone(),
                        parent_recording_id: None,
                    }
                } else {
                    SingleFromParent::ReadOnlyTags {
                        parent_album: parent_album_name.clone(),
                    }
                },
            )
        } else if proof3 {
            (
                3u8,
                if writable {
                    SingleFromParent::NeedsHearing {
                        parent_album: parent_album_name.clone(),
                        parent_recording_id: file_rec.clone(),
                    }
                } else {
                    SingleFromParent::ReadOnlyTags {
                        parent_album: parent_album_name.clone(),
                    }
                },
            )
        } else {
            continue;
        };

        let mut as_single = local.clone();
        as_single.title = release.title.clone();
        if !release_artist.trim().is_empty() {
            as_single.artist = release_artist;
        }
        as_single.is_compilation = false;
        if let Some(track) = as_single.tracks.first_mut() {
            track.release_mbid = None;
            track.release_track_mbid = None;
            track.recording_mbid = None;
            track.track_number = 1;
            track.disc_number = 1;
        }
        let scored = match_release(&as_single, release, &resolved_aliases);
        let dist = scored.library_distance();
        if dist <= ACCEPT_ALBUM
            && scored.pairs.len() == 1
            && scored.pairs[0].distance <= ACCEPT_TRACK
        {
            let better = best_match
                .as_ref()
                .is_none_or(|(best_rank, best_dist, ..)| {
                    rank < *best_rank || (rank == *best_rank && dist < *best_dist)
                });
            if better {
                best_match = Some((rank, dist, release.clone(), scored, outcome));
            }
        }
    }

    if let Some((_, _, release, scored, outcome)) = best_match {
        summary.state = MatchState::Matched;
        summary.found = Some(FoundRelease { release, scored });
        summary.other_album = None;
        summary.single_from_parent = Some(outcome);
    }
}

/// Compare a majority-tagged sibling pressing directly against `pinned` by
/// track count and canonical MusicBrainz `recording_id` at every position.
#[allow(clippy::too_many_arguments)]
async fn check_pinned_sibling(
    library: &dyn LandingLibrary,
    target: &Target,
    landing: &Landing,
    local: &LocalAlbum,
    pinned: Release,
    tagged: &str,
    aliases: &HashMap<String, String>,
    summary: &mut MatchSummary,
) -> TaggedReleaseLookup {
    let tagged_release = match library.release(tagged, PRIORITY).await {
        Ok(Some(release)) => release,
        Ok(None) => return TaggedReleaseLookup::Checked(None),
        Err(error) => {
            summary.state = MatchState::Unavailable(error.0);
            summary.found = None;
            summary.sibling_check = SiblingCheck::None;
            return TaggedReleaseLookup::Checked(None);
        }
    };
    let same_group = !tagged_release.release_group_id.is_empty()
        && ((!pinned.release_group_id.is_empty()
            && tagged_release
                .release_group_id
                .eq_ignore_ascii_case(&pinned.release_group_id))
            || (!target.release_group_mbid.is_empty()
                && tagged_release
                    .release_group_id
                    .eq_ignore_ascii_case(&target.release_group_mbid)));
    if !same_group {
        summary.other_album = Some(tagged.to_owned());
        return TaggedReleaseLookup::checked(Some(tagged_release));
    }
    let (equivalent, resolved) =
        match releases_content_equivalent(library, &pinned, &tagged_release, aliases).await {
            Ok(outcome) => outcome,
            Err(detail) => {
                summary.state = MatchState::Unavailable(detail);
                summary.found = None;
                summary.sibling_check = SiblingCheck::None;
                return TaggedReleaseLookup::checked(Some(tagged_release));
            }
        };
    if !equivalent {
        summary.sibling_check = SiblingCheck::TracklistDiffers {
            source_release_id: tagged.to_owned(),
        };
        return TaggedReleaseLookup::checked(Some(tagged_release));
    }
    let mut stripped = local.clone();
    for track in &mut stripped.tracks {
        track.release_mbid = None;
        track.release_track_mbid = None;
    }
    let hints = PositionHint::read_all(&landing.audio, target);
    let scored = match score_positions(&stripped, &hints, &pinned, Some(&tagged_release), &resolved)
    {
        Ok(scored) => scored,
        Err(detail) => {
            summary.state = MatchState::UnsafePositions(detail);
            summary.found = None;
            return TaggedReleaseLookup::checked(Some(tagged_release));
        }
    };
    let fits = scored.conflicts.is_empty()
        && scored.missing.is_empty()
        && scored.unmatched.is_empty()
        && scored.library_distance() <= ACCEPT_ALBUM
        && scored
            .pairs
            .iter()
            .all(|pair| pair.distance <= ACCEPT_TRACK);
    if !fits {
        summary.sibling_check = SiblingCheck::TracklistDiffers {
            source_release_id: tagged.to_owned(),
        };
        return TaggedReleaseLookup::checked(Some(tagged_release));
    }
    let all_writable = target.writes_tags
        && landing
            .audio
            .iter()
            .all(|file| droppedneedle_library::tags::save::writable(file.format));
    summary.state = MatchState::Matched;
    summary.found = Some(FoundRelease {
        release: pinned,
        scored,
    });
    summary.other_album = None;
    summary.sibling_check = if all_writable {
        SiblingCheck::EquivalentRetag {
            source_release_id: tagged.to_owned(),
        }
    } else {
        SiblingCheck::EquivalentReadOnlyTags {
            source_release_id: tagged.to_owned(),
        }
    };
    TaggedReleaseLookup::checked(Some(tagged_release))
}

/// Maximum number of `canonical_recording` lookups performed while checking
/// whether two sibling pressings share identical canonical recordings.
const MAX_SIBLING_MERGE_LOOKUPS: usize = 30;

/// Whether `pinned` and `tagged` have the exact same non-empty track count
/// and identical canonical MusicBrainz `recording_id` at every `(disc, position)`.
async fn releases_content_equivalent(
    library: &dyn LandingLibrary,
    pinned: &Release,
    tagged: &Release,
    aliases: &HashMap<String, String>,
) -> Result<(bool, HashMap<String, String>), String> {
    let mut resolved = aliases.clone();
    if pinned.tracks.is_empty() || pinned.tracks.len() != tagged.tracks.len() {
        return Ok((false, resolved));
    }
    let mut pinned_tracks: Vec<&ReleaseTrack> = pinned.tracks.iter().collect();
    let mut tagged_tracks: Vec<&ReleaseTrack> = tagged.tracks.iter().collect();
    pinned_tracks.sort_by_key(|track| (track.disc, track.position));
    tagged_tracks.sort_by_key(|track| (track.disc, track.position));

    let mut looked_up: HashSet<String> = resolved.keys().cloned().collect();
    let mut lookups = 0usize;
    for (p_track, t_track) in pinned_tracks.iter().zip(tagged_tracks.iter()) {
        let p_id = p_track.recording_id.trim().to_ascii_lowercase();
        let t_id = t_track.recording_id.trim().to_ascii_lowercase();
        if p_id.is_empty() || t_id.is_empty() {
            return Ok((false, resolved));
        }
        let mut p_canon = resolved.get(&p_id).cloned().unwrap_or_else(|| p_id.clone());
        let mut t_canon = resolved.get(&t_id).cloned().unwrap_or_else(|| t_id.clone());
        if p_canon == t_canon {
            continue;
        }
        if looked_up.insert(t_id.clone()) {
            if lookups >= MAX_SIBLING_MERGE_LOOKUPS {
                return Ok((false, resolved));
            }
            lookups += 1;
            if let Some(canonical) = library
                .canonical_recording(&t_id, PRIORITY)
                .await
                .map_err(|error| error.0)?
            {
                let canonical = canonical.trim().to_ascii_lowercase();
                if !canonical.is_empty() && canonical != t_id {
                    resolved.insert(t_id.clone(), canonical.clone());
                    t_canon = canonical;
                }
            }
        }
        if p_canon == t_canon {
            continue;
        }
        if looked_up.insert(p_id.clone()) {
            if lookups >= MAX_SIBLING_MERGE_LOOKUPS {
                return Ok((false, resolved));
            }
            lookups += 1;
            if let Some(canonical) = library
                .canonical_recording(&p_id, PRIORITY)
                .await
                .map_err(|error| error.0)?
            {
                let canonical = canonical.trim().to_ascii_lowercase();
                if !canonical.is_empty() && canonical != p_id {
                    resolved.insert(p_id.clone(), canonical.clone());
                    p_canon = canonical;
                }
            }
        }
        if p_canon != t_canon {
            return Ok((false, resolved));
        }
    }
    Ok((true, resolved))
}

/// For a song request with a pinned edition: the files that are the song
/// from another edition of its album ([`song_from_another_edition`]).
/// Their release ids are set aside, so they pair with the pinned release
/// like untagged files, and are filed and tagged as it. Answers each
/// one's release id. Nothing is set aside while the pin did not load.
fn set_aside_editions(
    target: &Target,
    files: &[LandedFile],
    local: &mut LocalAlbum,
    releases: &[Release],
) -> HashMap<usize, String> {
    let mut set_aside = HashMap::new();
    let (Some(_), Some(pinned)) = (target.release_mbid.as_deref(), releases.first()) else {
        return set_aside;
    };
    for (index, (file, track)) in files.iter().zip(local.tracks.iter_mut()).enumerate() {
        if let Some(release) = song_from_another_edition(target, file, pinned) {
            track.release_mbid = None;
            track.release_track_mbid = None;
            set_aside.insert(index, release);
        }
    }
    set_aside
}

/// A song request's file from another edition of `release`'s album, as
/// its own tags say: tagged with the album's group and another release,
/// carrying its own recording id, in a format whose tags the import
/// writes. An upgrade replaces a library file and keeps to the album's
/// edition. Answers the release the file's tags name. The landing and a
/// held file's import both read it, so the album's match is left alone
/// either way.
pub fn song_from_another_edition(
    target: &Target,
    file: &LandedFile,
    release: &Release,
) -> Option<String> {
    if !target.is_track || target.origin == crate::dispatch::DispatchOrigin::Upgrade.as_str() {
        return None;
    }
    let tag = &file.tag;
    let same_group = tag
        .musicbrainz_release_group_id
        .as_deref()
        .is_some_and(|tagged| {
            tagged
                .trim()
                .eq_ignore_ascii_case(&release.release_group_id)
        });
    let has_recording = usable_mbid(tag.musicbrainz_recording_id.as_deref(), &mut 0).is_some();
    let tagged = usable_mbid(tag.musicbrainz_release_id.as_deref(), &mut 0)?;
    (same_group
        && has_recording
        && droppedneedle_library::tags::save::writable(file.format)
        && !release.answers_to(&tagged))
    .then_some(tagged)
}

/// For a single the person chose to take from its album: files tagged as
/// a track of the release their tags name, when that release belongs to
/// another group and the track's title agrees with the requested song's,
/// are that album's copy of the song. A recording MusicBrainz has since
/// retired is found by the file's release track id. Their MusicBrainz ids
/// are set aside so they pair with the single by title and length, and the
/// album track's recordings are answered by file index.
async fn take_album_copies(
    library: &dyn LandingLibrary,
    target: &Target,
    local: &mut LocalAlbum,
    releases: &[Release],
) -> Result<HashMap<usize, String>, String> {
    let mut copies = HashMap::new();
    if !target.is_track || !target.album_version || target.release_group_mbid.is_empty() {
        return Ok(copies);
    }
    let Some(tagged) = local.tagged_release() else {
        return Ok(copies);
    };
    if releases.iter().any(|release| release.answers_to(&tagged)) {
        return Ok(copies);
    }
    let Some(album) = library
        .release(&tagged, PRIORITY)
        .await
        .map_err(|error| error.0)?
    else {
        return Ok(copies);
    };
    let requested = target.track_title.as_deref().or_else(|| {
        let recording = target.recording_mbid.as_deref()?;
        releases
            .iter()
            .flat_map(|release| &release.tracks)
            .find(|track| track.recording_id.eq_ignore_ascii_case(recording))
            .map(|track| track.title.as_str())
    });
    let Some(requested) = requested else {
        return Ok(copies);
    };
    if album
        .release_group_id
        .eq_ignore_ascii_case(&target.release_group_mbid)
    {
        return Ok(copies);
    }
    for (index, track) in local.tracks.iter_mut().enumerate() {
        let on_album = track
            .release_mbid
            .as_deref()
            .is_some_and(|id| album.answers_to(id));
        let tagged = |id: Option<&str>, on: &str| id.is_some_and(|id| on.eq_ignore_ascii_case(id));
        let recording = album
            .tracks
            .iter()
            .find(|on| tagged(track.recording_mbid.as_deref(), &on.recording_id))
            .or_else(|| {
                album
                    .tracks
                    .iter()
                    .find(|on| tagged(track.release_track_mbid.as_deref(), &on.id))
            })
            .filter(|on| same_song_title(&on.title, requested))
            .map(|on| on.recording_id.to_ascii_lowercase());
        let (true, Some(recording)) = (on_album, recording) else {
            continue;
        };
        track.recording_mbid = None;
        track.release_track_mbid = None;
        track.release_mbid = None;
        copies.insert(index, recording);
    }
    Ok(copies)
}

/// Whether two titles name one song, whatever edition words they carry.
fn same_song_title(a: &str, b: &str) -> bool {
    string_dist(&strip_edition_words(a), &strip_edition_words(b)) <= NAME_GATE
}

/// Whether a single's file that looks like its album's copy
/// ([`album_version`]) is shown to be one by more than its album tag: its
/// own MusicBrainz release group or release names another group, or
/// MusicBrainz lists an album of that title by the requested artist with
/// a track of the file's title. A lookup that fails shows nothing.
pub async fn album_copy_proven(
    library: &dyn LandingLibrary,
    target: &Target,
    landing: &Landing,
    matched: &MatchSummary,
) -> bool {
    let group = target.release_group_mbid.as_str();
    if !target.is_track || target.album_version || group.is_empty() {
        return false;
    }
    let Some(found) = matched.best() else {
        return false;
    };
    let (Some(album), Some(pair)) = (
        album_version(target, landing, found),
        found.requested_pair(target),
    ) else {
        return false;
    };
    let Some(file) = landing.audio.get(pair.local) else {
        return false;
    };
    let other_group =
        |id: &str| usable_mbid(Some(id), &mut 0).is_some_and(|id| !id.eq_ignore_ascii_case(group));
    let tag = &file.tag;
    if tag
        .musicbrainz_release_group_id
        .as_deref()
        .is_some_and(other_group)
    {
        return true;
    }
    if let Some(tagged) = tag
        .musicbrainz_release_id
        .as_deref()
        .and_then(|id| usable_mbid(Some(id), &mut 0))
        .filter(|id| !found.release.answers_to(id))
    {
        match library.release(&tagged, PRIORITY).await {
            Ok(Some(release)) if other_group(&release.release_group_id) => return true,
            Ok(_) => {}
            Err(error) => {
                tracing::debug!(
                    error = error.0,
                    "tagged release unreadable; not proof of an album copy"
                );
            }
        }
    }
    let various = is_various(&target.artist_name);
    let artist = if various {
        ""
    } else {
        target.artist_name.as_str()
    };
    let hits = match library.search(&album, artist, PRIORITY).await {
        Ok(hits) => hits,
        Err(error) => {
            tracing::debug!(
                error = error.0,
                "album search failed; not proof of an album copy"
            );
            return false;
        }
    };
    let Some(hit) = hits
        .iter()
        .filter(|hit| other_group(&hit.release_group_id) && same_song_title(&hit.title, &album))
        .max_by_key(|hit| hit.score)
    else {
        return false;
    };
    let release = match library.release(&hit.id, PRIORITY).await {
        Ok(Some(release)) => release,
        Ok(None) => return false,
        Err(error) => {
            tracing::debug!(
                error = error.0,
                "album release unreadable; not proof of an album copy"
            );
            return false;
        }
    };
    let credit = release.artist_text();
    let same_artist = various
        || string_dist(&credit, &target.artist_name) <= NAME_GATE
        || artist_subset(&target.artist_name, &credit);
    let title = match tag.title.trim() {
        "" => file_name_parts(file).2,
        tagged => tagged.to_owned(),
    };
    same_artist
        && release
            .tracks
            .iter()
            .any(|track| same_song_title(&track.title, &title))
}

/// Whether the person chose the single's album copy for this file, or a
/// 1-track single was proven from its parent album, and AcoustID heard the
/// recording its own tags name.
pub fn heard_own_album_recording(summary: &MatchSummary, file: usize, heard: &[String]) -> bool {
    let from_album_copy = summary.album_copies.get(&file).is_some_and(|own| {
        heard
            .iter()
            .any(|recording| recording.eq_ignore_ascii_case(own))
    });
    let from_single_retag = file == 0
        && matches!(
            &summary.single_from_parent,
            Some(SingleFromParent::Retag {
                parent_recording_id: Some(parent_rec),
                ..
            }) if heard
                .iter()
                .any(|recording| recording.eq_ignore_ascii_case(parent_rec))
        );
    from_album_copy || from_single_retag
}

/// Album tags taggers write when they know none, read as no album tag.
const PLACEHOLDER_ALBUMS: [&str; 2] = ["unknown album", "unknown"];

/// The file's album tag, empty when it is blank or a placeholder.
pub fn album_tag(file: &LandedFile) -> &str {
    let album = file.tag.album.trim();
    if PLACEHOLDER_ALBUMS
        .iter()
        .any(|placeholder| album.eq_ignore_ascii_case(placeholder))
    {
        ""
    } else {
        album
    }
}

/// The ids MusicBrainz merged the files' recording MBIDs into, for every
/// one no candidate carries: a single retired id left unresolved vetoes
/// the release the files are. MusicBrainz is asked at `priority`.
pub async fn merged_recordings(
    library: &dyn LandingLibrary,
    local: &LocalAlbum,
    releases: &[Release],
    priority: RequestPriority,
) -> Result<HashMap<String, String>, String> {
    let mut aliases = HashMap::new();
    for mbid in unknown_recordings(local, releases) {
        if let Some(canonical) = library
            .canonical_recording(&mbid, priority)
            .await
            .map_err(|error| error.0)?
            && canonical != mbid
        {
            aliases.insert(mbid, canonical);
        }
    }
    Ok(aliases)
}

/// What [`recall`] found: the candidates, and for a preferred edition the
/// tagged release MusicBrainz places in another group.
struct Recalled {
    releases: Vec<Release>,
    other_album: Option<String>,
    tagged_release: TaggedReleaseLookup,
    preferred_group: Option<String>,
}

/// Candidate releases of the requested group. A pinned edition is the
/// only candidate: the files are judged against its tracklist and nothing
/// else. A preferred edition comes first, and its own group counts as the
/// requested one (MusicBrainz may have merged the group asked for). Then
/// the release the files' tags name: when MusicBrainz places it in the
/// group the two are the candidates, and when it places it in another
/// group only the preferred one is, with that release recorded. Files
/// the tags do not settle that make up the preferred edition whole have
/// it as their only candidate. Otherwise: the tagged release, then the
/// group's editions from its listing (closest track count first), else
/// from a title search.
async fn recall(
    library: &dyn LandingLibrary,
    target: &Target,
    local: &LocalAlbum,
) -> Result<Recalled, String> {
    let mut releases: Vec<Release> = Vec::new();
    let error = |error: droppedneedle_library::identify::sources::SourceError| error.0;
    let mut preferred_group: Option<String> = None;
    let in_group = |release: &Release, preferred_group: &Option<String>| {
        target.release_group_mbid.is_empty()
            || release
                .release_group_id
                .eq_ignore_ascii_case(&target.release_group_mbid)
            || preferred_group
                .as_deref()
                .is_some_and(|group| release.release_group_id.eq_ignore_ascii_case(group))
    };
    let mut tagged_release = TaggedReleaseLookup::NotChecked;
    if let Some(pinned) = target.release_mbid.as_deref() {
        fetch(
            library.release(pinned, PRIORITY).await.map_err(error)?,
            &mut releases,
        );
        if target.edition_mode == EditionMode::Pinned {
            return Ok(Recalled {
                releases,
                other_album: None,
                tagged_release: TaggedReleaseLookup::NotChecked,
                preferred_group: None,
            });
        }
        preferred_group = releases
            .first()
            .map(|preferred| preferred.release_group_id.clone());
        let only = |releases: Vec<Release>,
                    other_album: Option<String>,
                    tagged_release: TaggedReleaseLookup,
                    preferred_group: Option<String>|
         -> Result<Recalled, String> {
            Ok(Recalled {
                releases,
                other_album,
                tagged_release,
                preferred_group,
            })
        };
        if let Some(tagged) = local.tagged_release() {
            if let Some(known) = releases.iter().find(|known| known.answers_to(&tagged)) {
                let known = known.clone();
                return only(
                    releases,
                    None,
                    TaggedReleaseLookup::checked(Some(known)),
                    preferred_group,
                );
            }
            // A preferred release MusicBrainz did not know is not asked
            // for twice.
            if tagged.eq_ignore_ascii_case(pinned) {
                tagged_release = TaggedReleaseLookup::Checked(None);
            } else {
                match library.release(&tagged, PRIORITY).await.map_err(error)? {
                    Some(found) if in_group(&found, &preferred_group) => {
                        let checked = found.clone();
                        fetch(Some(found), &mut releases);
                        return only(
                            releases,
                            None,
                            TaggedReleaseLookup::checked(Some(checked)),
                            preferred_group,
                        );
                    }
                    Some(found) => {
                        return only(
                            releases,
                            Some(tagged),
                            TaggedReleaseLookup::checked(Some(found)),
                            preferred_group,
                        );
                    }
                    // A release MusicBrainz does not know is no evidence.
                    None => {
                        tagged_release = TaggedReleaseLookup::Checked(None);
                    }
                }
            }
        }
        if releases
            .first()
            .is_some_and(|preferred| makes_up_whole(local, preferred))
        {
            return only(releases, None, tagged_release, preferred_group);
        }
    } else if let Some(tagged) = local.tagged_release() {
        match library.release(&tagged, PRIORITY).await.map_err(error)? {
            Some(found) => {
                if in_group(&found, &preferred_group) {
                    let checked = found.clone();
                    fetch(Some(found), &mut releases);
                    tagged_release = TaggedReleaseLookup::checked(Some(checked));
                } else {
                    tagged_release = TaggedReleaseLookup::checked(Some(found));
                }
            }
            None => {
                tagged_release = TaggedReleaseLookup::Checked(None);
            }
        }
    }
    releases.retain(|release| in_group(release, &preferred_group));
    let mut hits = Vec::new();
    if !target.release_group_mbid.is_empty() {
        hits = library
            .group_releases(&target.release_group_mbid, PRIORITY)
            .await
            .map_err(error)?;
    }
    let listed = !hits.is_empty();
    if !listed && !target.album_title.trim().is_empty() {
        let artist = if is_various(&target.artist_name) {
            ""
        } else {
            target.artist_name.as_str()
        };
        hits = library
            .search(&target.album_title, artist, PRIORITY)
            .await
            .map_err(error)?;
    }
    for id in pick_hits(&hits, target, local.tracks.len(), &releases, listed) {
        fetch(
            library.release(&id, PRIORITY).await.map_err(error)?,
            &mut releases,
        );
    }
    releases.retain(|release| in_group(release, &preferred_group));
    Ok(Recalled {
        releases,
        other_album: None,
        tagged_release,
        preferred_group,
    })
}

/// Whether the files make up `release` whole: every file pairs with one
/// of its tracks, none of its tracks is left over and no file's ids
/// contradict it.
fn makes_up_whole(local: &LocalAlbum, release: &Release) -> bool {
    let scored = match_release(local, release, &HashMap::new());
    scored.unmatched.is_empty() && scored.missing.is_empty() && scored.conflicts.is_empty()
}

/// Keep a fetched release unless it is already in the list.
fn fetch(found: Option<Release>, releases: &mut Vec<Release>) {
    if let Some(release) = found
        && !releases.iter().any(|known| known.id == release.id)
    {
        releases.push(release);
    }
}

/// Group editions worth a tracklist fetch. From the group's listing
/// (`listed`), the closest track count first, then the best score; from a
/// title search, the best score first.
fn pick_hits(
    hits: &[ReleaseHit],
    target: &Target,
    local_tracks: usize,
    known: &[Release],
    listed: bool,
) -> Vec<String> {
    let mut ranked: Vec<&ReleaseHit> = hits
        .iter()
        .filter(|hit| {
            target.release_group_mbid.is_empty()
                || hit
                    .release_group_id
                    .eq_ignore_ascii_case(&target.release_group_mbid)
        })
        .filter(|hit| !known.iter().any(|release| release.answers_to(&hit.id)))
        .collect();
    let gap = |hit: &ReleaseHit| {
        hit.track_count
            .map_or(usize::MAX, |count| (count as usize).abs_diff(local_tracks))
    };
    ranked.sort_by(|a, b| {
        let score = b.score.cmp(&a.score);
        if listed {
            gap(a).cmp(&gap(b)).then(score)
        } else {
            score.then_with(|| gap(a).cmp(&gap(b)))
        }
    });
    ranked
        .into_iter()
        .take(if listed { GROUP_FETCH } else { PER_GROUP })
        .map(|hit| hit.id.clone())
        .collect()
}

#[derive(Default)]
struct PositionHint {
    disc: Option<u32>,
    track: Option<u32>,
    compact: Option<u32>,
}

impl PositionHint {
    fn read_all(files: &[LandedFile], target: &Target) -> Vec<Option<Self>> {
        files.iter().map(|file| Self::read(file, target)).collect()
    }

    fn read(file: &LandedFile, target: &Target) -> Option<Self> {
        let tag = &file.tag;
        let mut hint = Self {
            disc: (tag.disc_number_tagged || tag.disc_number > 1).then_some(tag.disc_number),
            track: (tag.track_number > 0).then_some(tag.track_number),
            compact: None,
        };
        hint.add_name(file.path.to_str()?)?;
        if let Some(names) = target.original_names.get(&file.path) {
            // Multiple transfers resolving to one local path are not independent files.
            let [name] = names.as_slice() else {
                return None;
            };
            hint.add_name(name)?;
        }
        Some(hint)
    }

    fn add_name(&mut self, name: &str) -> Option<()> {
        fn merge(slot: &mut Option<u32>, value: Option<u32>) -> Option<()> {
            if let Some(number) = value
                && *slot.get_or_insert(number) != number
            {
                return None;
            }
            Some(())
        }
        let mut parts = name.rsplit(['/', '\\']);
        let stem = std::path::Path::new(parts.next()?).file_stem()?.to_str()?;
        let (disc, track, _) = number_and_title(stem);
        merge(&mut self.disc, disc)?;
        merge(&mut self.disc, parts.next().and_then(disc_in_folder))?;
        if disc.is_none() && track.is_some_and(|n| n >= 100) {
            merge(&mut self.compact, track)
        } else {
            merge(&mut self.track, track)
        }
    }

    fn resolve<'a>(
        &self,
        release: &'a Release,
        multi: bool,
    ) -> Result<&'a ReleaseTrack, &'static str> {
        if self.track.is_none() && self.compact.is_none() {
            return Err("A file has no track number for this multi-disc release");
        }
        let mut matches = release.tracks.iter().filter(|track| {
            self.disc.is_none_or(|disc| disc == track.disc)
                && self.track.is_none_or(|n| n == track.position)
                && self.compact.is_none_or(|n| {
                    n == track.position
                        || (multi && (n / 100, n % 100) == (track.disc, track.position))
                })
        });
        let track = matches
            .next()
            .ok_or("A file names a disc or track outside this release")?;
        if matches.next().is_some() {
            return Err("A file could belong to more than one disc or track on this release");
        }
        Ok(track)
    }
}

pub(crate) fn multidisc(release: &Release) -> bool {
    release.tracks.iter().any(|track| track.disc > 1)
}

/// Normalize against this edition only. The scorer must independently agree
/// with every position; never move a file to improve its distance.
fn score_positions(
    local: &LocalAlbum,
    hints: &[Option<PositionHint>],
    release: &Release,
    equivalent_source: Option<&Release>,
    aliases: &HashMap<String, String>,
) -> Result<ReleaseMatch, &'static str> {
    let source = equivalent_source.unwrap_or(release);
    let multi = multidisc(source);
    if !multi
        && (equivalent_source.is_none() || !multidisc(release))
        && !hints.iter().any(|hint| {
            hint.as_ref()
                .is_none_or(|h| h.compact.is_some() || h.disc.is_some_and(|d| d > 1))
        })
    {
        return Ok(match_release(local, release, aliases));
    }
    let mut normalized = std::borrow::Cow::Borrowed(local);
    let mut seen = HashSet::new();
    for (index, track) in local.tracks.iter().enumerate() {
        let file = track
            .id
            .parse::<usize>()
            .map_err(|_| "Missing file position evidence")?;
        let hint = hints
            .get(file)
            .and_then(Option::as_ref)
            .ok_or("Conflicting disc or track evidence in tags, filenames or transfer paths")?;
        let source_track = hint.resolve(source, multi)?;
        // Equivalent pressings share a recording sequence, not necessarily
        // a disc layout. Only translate after validating the source position.
        let destination = if equivalent_source.is_some() {
            release
                .tracks
                .iter()
                .find(|track| track.absolute_position == source_track.absolute_position)
                .ok_or("The pinned edition has no corresponding track")?
        } else {
            source_track
        };
        let at = (destination.disc, destination.position);
        if !seen.insert(at) {
            return Err("Two files claim the same disc and track on this release");
        }
        if (track.disc_number, track.track_number) != at {
            let track = &mut normalized.to_mut().tracks[index];
            (track.disc_number, track.track_number) = at;
        }
    }
    let scored = match_release(&normalized, release, aliases);
    if scored.pairs.len() != local.tracks.len()
        || scored.pairs.iter().any(|pair| {
            let file = &normalized.tracks[pair.local];
            let track = &release.tracks[pair.track];
            (file.disc_number, file.track_number) != (track.disc, track.position)
        })
    {
        return Err("Matched recordings disagree with the files' disc and track positions");
    }
    Ok(scored)
}

/// Score every candidate and pick the edition: the closest conflict-free
/// release by library distance, and among editions within
/// [`EDITION_COHORT`] of it the pinned one, then the one the tags name,
/// then the closest full tracklist (the matching engine's edition rule).
/// A preferred edition gives way to the one the tags name and to one the
/// files make up whole.
/// `aliases` maps retired recording MBIDs to the ones they were merged
/// into.
pub fn choose(
    local: &LocalAlbum,
    files: &[LandedFile],
    releases: Vec<Release>,
    aliases: &HashMap<String, String>,
    target: &Target,
) -> MatchSummary {
    if releases.is_empty() {
        return MatchSummary {
            state: MatchState::NoCandidate,
            found: None,
            considered: Vec::new(),
            owned: OwnedTracks::default(),
            album_copies: HashMap::new(),
            set_aside: HashMap::new(),
            other_album: None,
            preferred_group: None,
            sibling_check: SiblingCheck::None,
            single_from_parent: None,
        };
    }
    // A song from another pressing has that pressing's numbering. Let the
    // identity gates decide it; ordinary song requests still need valid positions.
    let other_edition = target.is_track
        && target.release_mbid.is_some()
        && matches!((files, releases.as_slice()), ([file], [pin])
            if usable_mbid(file.tag.musicbrainz_release_id.as_deref(), &mut 0)
                .is_some_and(|id| !pin.answers_to(&id)));
    let scored: Vec<_> = if other_edition {
        releases
            .iter()
            .map(|release| Ok(match_release(local, release, aliases)))
            .collect()
    } else {
        let hints = PositionHint::read_all(files, target);
        releases
            .iter()
            .map(|release| score_positions(local, &hints, release, None, aliases))
            .collect()
    };
    let considered = releases
        .iter()
        .zip(&scored)
        .filter_map(|(release, scored)| {
            Some((release.id.clone(), scored.as_ref().ok()?.library_distance()))
        })
        .collect();
    let tagged = local.tagged_release();
    let selected_error = releases.iter().zip(&scored).find_map(|(release, result)| {
        let selected = target.edition_mode == EditionMode::Pinned
            && target
                .release_mbid
                .as_deref()
                .is_some_and(|id| release.answers_to(id))
            || tagged.as_deref().is_some_and(|id| release.answers_to(id));
        result.as_ref().err().copied().filter(|_| selected)
    });
    let eligible = |score: &ReleaseMatch| score.conflicts.is_empty();
    let Some(best) = scored
        .iter()
        .filter_map(|result| result.as_ref().ok())
        .filter(|score| selected_error.is_none() && eligible(score))
        .map(ReleaseMatch::library_distance)
        .min_by(f64::total_cmp)
    else {
        return MatchSummary {
            state: selected_error
                .or_else(|| scored.iter().find_map(|s| s.as_ref().err().copied()))
                .map_or(MatchState::Contradictory, MatchState::UnsafePositions),
            found: None,
            considered,
            owned: OwnedTracks::default(),
            album_copies: HashMap::new(),
            set_aside: HashMap::new(),
            other_album: None,
            preferred_group: None,
            sibling_check: SiblingCheck::None,
            single_from_parent: None,
        };
    };
    let rank = |candidate: &FoundRelease| {
        let release = &candidate.release;
        let pinned = target
            .release_mbid
            .as_deref()
            .is_some_and(|pin| release.answers_to(pin));
        let named = tagged.as_deref().is_some_and(|id| release.answers_to(id));
        if target.edition_mode == EditionMode::AnyOfGroup {
            // The tags' release first, then an edition the files make up
            // whole, then the preferred one.
            let complete = candidate.scored.missing.is_empty();
            (!named, !complete, !pinned)
        } else {
            (!pinned, !named, false)
        }
    };
    let Some(chosen) = releases
        .into_iter()
        .zip(scored)
        .filter_map(|(release, result)| {
            let scored = result.ok()?;
            (eligible(&scored) && scored.library_distance() <= best + EDITION_COHORT)
                .then_some(FoundRelease { release, scored })
        })
        .min_by(|a, b| {
            rank(a)
                .cmp(&rank(b))
                .then_with(|| {
                    a.scored
                        .album_distance()
                        .total_cmp(&b.scored.album_distance())
                })
                .then_with(|| a.release.id.cmp(&b.release.id))
        })
    else {
        return MatchSummary {
            state: MatchState::Contradictory,
            found: None,
            considered,
            owned: OwnedTracks::default(),
            album_copies: HashMap::new(),
            set_aside: HashMap::new(),
            other_album: None,
            preferred_group: None,
            sibling_check: SiblingCheck::None,
            single_from_parent: None,
        };
    };
    MatchSummary {
        state: MatchState::Matched,
        found: Some(chosen),
        considered,
        owned: OwnedTracks::default(),
        album_copies: HashMap::new(),
        set_aside: HashMap::new(),
        other_album: None,
        preferred_group: None,
        sibling_check: SiblingCheck::None,
        single_from_parent: None,
    }
}

/// What happens to each landed file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FilePlan {
    /// (landed file, release track) pairs to publish.
    pub import: Vec<(usize, usize)>,
    /// Landed files whose release track the library already holds.
    pub owned: Vec<usize>,
    /// (landed file, release track) pairs too far apart: their tags name
    /// another track. Held for a person.
    pub held: Vec<(usize, usize)>,
    /// Landed files the release does not account for; left out.
    pub extra: Vec<usize>,
    /// Every requested track is now in the library (imported or held
    /// before).
    pub complete: bool,
}

/// Plan the files against the chosen release.
pub fn plan(summary: &MatchSummary, target: &Target, files: usize) -> FilePlan {
    plan_holding(summary, target, files, &HashSet::new())
}

/// [`plan`], holding the paired files in `hold` as well, wherever they
/// would have gone.
pub fn plan_holding(
    summary: &MatchSummary,
    target: &Target,
    files: usize,
    hold: &HashSet<usize>,
) -> FilePlan {
    let Some(found) = summary.best() else {
        return FilePlan {
            extra: (0..files).collect(),
            ..FilePlan::default()
        };
    };
    let mut out = FilePlan::default();
    let requested = if target.is_track {
        found.requested_pair(target).map(|pair| pair.local)
    } else {
        None
    };
    let mut paired = HashSet::new();
    for pair in &found.scored.pairs {
        paired.insert(pair.local);
        if target.is_track && Some(pair.local) != requested {
            out.extra.push(pair.local);
            continue;
        }
        let track = &found.release.tracks[pair.track];
        // A file too far from its track is held even when the library
        // owns that track: it may be another song, and an upgrade must
        // never replace the owned copy with it.
        if pair.distance > ACCEPT_TRACK || hold.contains(&pair.local) {
            out.held.push((pair.local, pair.track));
        } else if summary.owns(track) {
            out.owned.push(pair.local);
        } else {
            out.import.push((pair.local, pair.track));
        }
    }
    out.extra
        .extend((0..files).filter(|index| !paired.contains(index)));
    out.extra.sort_unstable();
    let covered: HashSet<usize> = found
        .scored
        .pairs
        .iter()
        .filter(|pair| {
            out.import.contains(&(pair.local, pair.track)) || out.owned.contains(&pair.local)
        })
        .map(|pair| pair.track)
        .collect();
    out.complete = if target.is_track {
        requested.is_some_and(|local| {
            out.import.iter().any(|(file, _)| *file == local) || out.owned.contains(&local)
        })
    } else {
        found
            .release
            .tracks
            .iter()
            .enumerate()
            .all(|(index, track)| covered.contains(&index) || summary.owns(track))
    };
    out
}

/// "03 - Title.flac" -> (None, 3, "Title"); "203 Title.flac" -> disc 2,
/// track 3; a name without a number keeps its whole stem as the title.
pub(super) fn file_name_parts(file: &LandedFile) -> (Option<u32>, Option<u32>, String) {
    let stem = file
        .path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let (disc, track, title) = number_and_title(stem);
    (disc, track, title.to_owned())
}

fn number_and_title(stem: &str) -> (Option<u32>, Option<u32>, &str) {
    fn separator(ch: char) -> bool {
        matches!(ch, '.' | '-' | '_' | ')')
    }
    let trimmed = stem.trim();
    let digits = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    if !(1..=3).contains(&digits) {
        return (None, None, trimmed);
    }
    let (head, tail) = trimmed.split_at(digits);
    let number = head.parse::<u32>().ok().filter(|&n| n > 0);
    let strip = |ch: char| ch.is_whitespace() || separator(ch);
    // Require adjacent numbers: in "01 - 99 Luftballons", 99 starts the title.
    if digits <= 2
        && number.is_some()
        && let Some(after) = tail.strip_prefix(separator)
    {
        let count = after.bytes().take_while(u8::is_ascii_digit).count();
        if (1..=3).contains(&count)
            && after[count..].chars().next().is_none_or(strip)
            && let Ok(track @ 1..) = after[..count].parse::<u32>()
        {
            return (
                number,
                Some(track),
                after[count..].trim_start_matches(strip),
            );
        }
    }
    // A compact prefix like 203 needs a release to distinguish 2/03 from track 203.
    (None, number, tail.trim_start_matches(strip))
}

fn disc_folder(file: &LandedFile) -> Option<u32> {
    disc_in_folder(&file.path.parent()?.file_name()?.to_string_lossy())
}

fn disc_in_folder(folder: &str) -> Option<u32> {
    let words = super::specs::words(&folder.to_lowercase());
    for (index, word) in words.iter().enumerate() {
        for prefix in ["cd", "disc", "disk"] {
            if let Some(number) = word.strip_prefix(prefix)
                && !number.is_empty()
            {
                return number.parse().ok();
            }
            if word == prefix {
                return words.get(index + 1).and_then(|next| next.parse().ok());
            }
        }
    }
    None
}

/// A bare track number can narrow a refill without assuming it belongs to disc 1.
/// Keep unresolved names for the full check once the release and tags are known.
pub(crate) fn matches_missing(filename: &str, missing: &[(u32, u32)]) -> bool {
    let mut hint = PositionHint::default();
    if hint.add_name(filename).is_none() {
        return true;
    }
    missing.iter().any(|&(disc, track)| {
        hint.disc.is_none_or(|d| d == disc)
            && hint.track.is_none_or(|n| n == track)
            && hint
                .compact
                .is_none_or(|n| n == track || (n / 100, n % 100) == (disc, track))
    })
}

fn most_common<'a>(values: impl Iterator<Item = &'a str>) -> Option<String> {
    let mut counts: Vec<(&str, usize)> = Vec::new();
    for value in values.filter(|value| !value.is_empty()) {
        match counts.iter_mut().find(|(seen, _)| *seen == value) {
            Some((_, count)) => *count += 1,
            None => counts.push((value, 1)),
        }
    }
    counts
        .into_iter()
        .max_by_key(|(_, count)| *count)
        .map(|(value, _)| value.to_owned())
}

pub(crate) fn is_various(name: &str) -> bool {
    matches!(fold(name).as_str(), "variousartists" | "various" | "va")
}

#[cfg(test)]
mod tests {
    use super::{matches_missing, number_and_title};

    #[test]
    fn multidisc_refill_selects_only_possible_missing_positions() {
        let missing = [(2, 3)];
        for name in [
            r"@@peer\Album\CD2\03 - Title.flac",
            "Album/02-03. Title.flac",
            "2_03 Title.flac",
            "03 Title.flac",
            "203 Title.flac",
            "1999.flac",
        ] {
            assert!(matches_missing(name, &missing), "{name}");
        }
        for name in [
            "1-03 Title.flac",
            "CD1/03 Title.flac",
            "02 Title.flac",
            "103 Title.flac",
        ] {
            assert!(!matches_missing(name, &missing), "{name}");
        }
        assert!(matches_missing("203 Title.flac", &[(1, 203)]));
        assert_eq!(number_and_title("1999"), (None, None, "1999"));
        assert_eq!(
            number_and_title("01 - 99 Luftballons"),
            (None, Some(1), "99 Luftballons")
        );
        assert_eq!(
            number_and_title("02-03. Title"),
            (Some(2), Some(3), "Title")
        );
    }
}
