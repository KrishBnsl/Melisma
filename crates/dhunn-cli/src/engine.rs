//! `dhunn engine`: the recommendation engine for another player (such as the Elsewhere
//! terminal player). The player does the playing; the engine chooses what comes next and
//! learns from what happens. They talk in JSON lines: one request per line on stdin, one
//! reply per line on stdout.
//!
//! Requests (`pos` is seconds into the current song; `path` defaults to the current song):
//!
//! ```text
//! {"op":"hello"}                     who is listening, how big the library is, "protocol"
//! {"op":"next"}                      the engine's next pick
//! {"op":"next","from":["…"]}         the next pick from these songs only (measured ones)
//! {"op":"rank","paths":["…"]}        scores and reasons ("why") for these songs
//!                                    ("measured":false if not); changes nothing
//! {"op":"measure","path":"…","title":"…","artists":["…"],"duration":…,"summary":{…}}
//!                                    a song the player analyzed itself (`dhunn inspect
//!                                    --json`'s summary), from then on known by that path
//!                                    with "audio" (a base64 WAV), it also gets a CLAP
//!                                    embedding in the background when the model is installed
//! {"op":"hello","clap_share":0.5}     a streaming player can ask CLAP to count for more;
//!                                    hello says "clap" (model installed) and "clap_share"
//! {"op":"upcoming","n":5}            what it would play next if you listen through
//! {"op":"played","path":"…"}         a song started (picked by the engine or by you)
//! {"op":"finished"}                  it played to the end
//! {"op":"skip","pos":12.5}           skipped
//! {"op":"choose","pos":12.5}         you chose something else (not counted as a skip)
//! {"op":"like","path":"…"}           liked
//! {"op":"dislike"}                   never again
//! {"op":"further"} {"op":"back"}     wander further out / come back toward home
//! {"op":"surprise"}                  a surprise next
//! {"op":"pause","pos":…} {"op":"resume","pos":…} {"op":"seek","pos":…}
//! {"op":"from","path":"…"}           start choosing from this song (the one playing)
//! {"op":"mode","mode":"usual"}       drift, usual, new or surprise; or
//!   {"op":"mode","to":"…"} / {"op":"mode","vibe":"…"} / {"op":"mode","friend":"…"}
//! {"op":"recording","path":"…"}     decoded audio hash of a local track
//! {"op":"locate","hash":"…"}         local paths for that decoded audio hash
//! {"op":"library"}                   the paths of every song it knows
//! {"op":"likes","paths":["…"]}       songs you like elsewhere (adds the ones it hasn't heard of)
//! {"op":"unlike","path":"…"}         a like taken back
//! {"op":"timecapsule"}              past favorites from the listener's imported history
//! {"op":"profile"}                   what it has learned about you, as lines of text
//! {"op":"quit","pos":…}              end the session (also on end of input)
//! ```
//!
//! Every reply has `"ok"`; failures have `"error"`. A song the engine hasn't analyzed is
//! accepted (`"known":false`) and otherwise ignored.
//!
//! Protocol 2 (`hello` says `"protocol":2`) lets a player that streams music bring its own
//! songs: a path can be any ref the player chooses, such as `yt:<video id>`, as long as it
//! isn't an absolute file path. The engine starts even with an empty library; until it has
//! two analyzed songs it only measures and ranks (`next` answers `"learning":true`).

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;
use std::time::Duration;

use anyhow::Result;
use dhunn_core::TrackId;
use dhunn_index::places::Places;
use dhunn_index::{AspectWeights, SoundSpace};
use dhunn_profile::Friend;
use dhunn_steer::{Feedback, Mode, Session};
use dhunn_store::{EventKind, SessionId, Store, User};
use serde_json::{Value, json};

use crate::library::open;
use crate::listen::{self, SteerArgs};

struct Engine<'a> {
    store: Store,
    space: &'a SoundSpace,
    sess: Session<'a>,
    known: Option<&'a listen::Known>,
    listener: Option<User>,
    friends: Vec<Friend>,
    remote: Vec<(String, TrackId)>,
    solo: bool,
    session: SessionId,
    user: Option<dhunn_core::UserId>,
    who: String,
    st: State,
    /// Where this session started, until a player first offers its own songs.
    seeds: Vec<TrackId>,
}

/// What outlives a rebuild of the sound space: the session so far, and the song playing.
#[derive(Default)]
struct State {
    session: Option<SessionId>,
    /// Everything that steered this session, replayed after a rebuild.
    steps: Vec<Step>,
    /// The engine's last pick, so a `played` for it isn't taken as your own choice.
    offered: Option<TrackId>,
    /// The song playing now, with its length.
    current: Option<(TrackId, Duration)>,
    /// A song was measured since the sound space was built.
    dirty: bool,
    /// Share of "sounds like" from CLAP, if the player asked for one (`hello`).
    clap_share: Option<f32>,
    /// Where the CLAP model is looked for, and the library (for the embedding thread).
    models: std::path::PathBuf,
    db: std::path::PathBuf,
    /// Computes CLAP embeddings for measured songs in the background, once started.
    embedder: Option<Embedder>,
    /// An embedding was saved since the sound space was built.
    embedded: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

/// A thread that loads CLAP once and embeds songs players measured, so the engine keeps
/// answering while it works (an embedding takes a second or two of every core).
struct Embedder {
    tx: std::sync::mpsc::Sender<(String, dhunn_audio::MonoAudio)>,
    handle: std::thread::JoinHandle<()>,
}

impl Embedder {
    fn spawn(
        db: std::path::PathBuf,
        models: std::path::PathBuf,
        done: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<(String, dhunn_audio::MonoAudio)>();
        let handle = std::thread::spawn(move || {
            // Two cores: embeddings take longer, but music playing alongside doesn't spin
            // the fans up; picks don't wait for them.
            let clap = match dhunn_embed::Clap::load_with_threads(&models, 2) {
                Ok(c) => c,
                Err(e) => return eprintln!("engine: CLAP unavailable: {e}"),
            };
            let mut store = match open(&db) {
                Ok(s) => s,
                Err(e) => return eprintln!("engine: CLAP can't open the library: {e}"),
            };
            for (path, audio) in rx {
                let saved = clap
                    .embed_track(&audio)
                    .map_err(|e| e.to_string())
                    .and_then(|v| {
                        let t = store
                            .track_by_path(&path)
                            .map_err(|e| e.to_string())?
                            .ok_or("not measured")?;
                        store
                            .save_embedding(t, dhunn_embed::MODEL, clap.version(), &v)
                            .map_err(|e| e.to_string())
                    });
                match saved {
                    Ok(()) => done.store(true, std::sync::atomic::Ordering::Relaxed),
                    Err(e) => eprintln!("engine: no CLAP embedding for {path}: {e}"),
                }
            }
        });
        Self { tx, handle }
    }

    /// Embeds what is still queued, then stops.
    fn finish(self) {
        drop(self.tx);
        let _ = self.handle.join();
    }
}

impl State {
    fn clap_available(&self) -> bool {
        self.models.join("clap.json").exists()
    }

    /// With the model installed, a song counts as measured only once it has its CLAP
    /// embedding too; one that missed it (the player quit first) gets measured again.
    fn complete(&self, store: &Store) -> Option<std::collections::HashSet<TrackId>> {
        self.clap_available()
            .then(|| store.tracks_with_any_embedding(dhunn_embed::MODEL).ok())
            .flatten()
    }

    fn clap_share(&self) -> f32 {
        self.clap_share.unwrap_or(dhunn_index::DEFAULT_CLAP_SHARE)
    }

    /// `hello` may set the CLAP share (a streaming player asks for more than a local one).
    fn hello(&mut self, req: &Value) {
        if let Some(share) = req["clap_share"]
            .as_f64()
            .filter(|s| (0.0..=1.0).contains(s))
            && self.clap_share != Some(share as f32)
        {
            self.clap_share = Some(share as f32);
            self.dirty = true;
        }
    }

    /// Queues the audio a player sent with `measure` for a CLAP embedding.
    fn queue_audio(&mut self, req: &Value) {
        let (Some(path), Some(audio)) = (req["path"].as_str(), req["audio"].as_str()) else {
            return;
        };
        if !self.clap_available() {
            return;
        }
        let audio = match decode_wav(audio) {
            Ok(a) => a,
            Err(e) => return eprintln!("engine: audio for {path}: {e}"),
        };
        let (db, models, done) = (self.db.clone(), self.models.clone(), self.embedded.clone());
        let e = self
            .embedder
            .get_or_insert_with(|| Embedder::spawn(db, models, done));
        let _ = e.tx.send((path.to_owned(), audio));
    }
}

/// A WAV written to a pipe (as ffmpeg does) leaves its sizes unknown: set them to what
/// the bytes hold, whole frames only, so it reads like any other.
fn fill_in_sizes(wav: &mut [u8]) {
    let u32_at = |w: &[u8], i: usize| u32::from_le_bytes([w[i], w[i + 1], w[i + 2], w[i + 3]]);
    if wav.len() < 12 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return;
    }
    let riff = (wav.len() - 8) as u32;
    if u32_at(wav, 4) > riff {
        wav[4..8].copy_from_slice(&riff.to_le_bytes());
    }
    let (mut i, mut frame) = (12, 1);
    while i + 8 <= wav.len() {
        let size = u32_at(wav, i + 4) as usize;
        if &wav[i..i + 4] == b"fmt " && i + 22 <= wav.len() {
            frame = u16::from_le_bytes([wav[i + 20], wav[i + 21]]).max(1) as usize;
        }
        if &wav[i..i + 4] == b"data" {
            let held = wav.len() - i - 8;
            if size > held {
                wav[i + 4..i + 8].copy_from_slice(&((held - held % frame) as u32).to_le_bytes());
            }
            return;
        }
        i += 8 + size + size % 2;
    }
}

/// A base64 WAV (16-bit or float, any rate; channels are mixed) as mono samples.
fn decode_wav(b64: &str) -> std::result::Result<dhunn_audio::MonoAudio, String> {
    use base64::Engine as _;
    let mut bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| e.to_string())?;
    fill_in_sizes(&mut bytes);
    let mut r = hound::WavReader::new(std::io::Cursor::new(bytes)).map_err(|e| e.to_string())?;
    let spec = r.spec();
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<std::result::Result<_, _>>(),
        hound::SampleFormat::Int => {
            let scale = (1u64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<std::result::Result<_, _>>()
        }
    }
    .map_err(|e| e.to_string())?;
    let ch = spec.channels.max(1) as usize;
    let samples = raw
        .chunks(ch)
        .map(|c| c.iter().sum::<f32>() / ch as f32)
        .collect();
    Ok(dhunn_audio::MonoAudio {
        samples,
        sample_rate: spec.sample_rate,
    })
}

#[derive(Clone)]
enum Step {
    From(TrackId),
    Observe(TrackId),
    Feedback(TrackId, Feedback),
    Mode(Value),
    Surprise,
}

pub fn run(db: &Path, args: &SteerArgs) -> Result<()> {
    serve(db, args, std::io::stdin().lock(), std::io::stdout().lock())
}

/// Answers requests from `input` until it ends or says quit. After a song is measured,
/// the next request that needs the sound space rebuilds it (and replays the session).
pub(crate) fn serve<R: BufRead, W: Write>(
    db: &Path,
    args: &SteerArgs,
    input: R,
    out: W,
) -> Result<()> {
    serve_with(db, args, &crate::embed::model_dir(None), input, out)
}

/// `serve`, with the CLAP model looked for in `models`.
pub(crate) fn serve_with<R: BufRead, W: Write>(
    db: &Path,
    args: &SteerArgs,
    models: &Path,
    input: R,
    mut out: W,
) -> Result<()> {
    let mut lines = input.lines();
    let mut st = State {
        models: models.to_owned(),
        db: db.to_owned(),
        ..State::default()
    };
    let mut pending = None;
    loop {
        let store = open(db)?;
        let space =
            SoundSpace::from_store_blended(&store, &AspectWeights::default(), st.clap_share())?;
        st.dirty = false;
        st.embedded
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let rebuild = if space.len() < 2 {
            learning(
                store,
                &space,
                args,
                &mut st,
                &mut lines,
                &mut pending,
                &mut out,
            )?
        } else {
            steering(
                store,
                &space,
                args,
                &mut st,
                &mut lines,
                &mut pending,
                &mut out,
            )?
        };
        if !rebuild {
            if let Some(e) = st.embedder.take() {
                e.finish();
            }
            return Ok(());
        }
    }
}

/// The next request, or None at the end of input. A request that needs a rebuild first
/// is put back in `pending` and returned as `Err(())`.
fn request<R: BufRead, W: Write>(
    lines: &mut std::io::Lines<R>,
    pending: &mut Option<String>,
    st: &State,
    out: &mut W,
) -> Result<Option<std::result::Result<Value, ()>>> {
    loop {
        let line = match pending.take() {
            Some(l) => l,
            None => match lines.next() {
                Some(l) => l?,
                None => return Ok(None),
            },
        };
        if line.trim().is_empty() {
            continue;
        }
        let req = match serde_json::from_str::<Value>(&line) {
            Ok(req) => req,
            Err(err) => {
                reply(
                    out,
                    &json!({"ok": false, "error": format!("bad request: {err}")}),
                )?;
                continue;
            }
        };
        let op = req["op"].as_str().unwrap_or("");
        let changed = st.dirty || st.embedded.load(std::sync::atomic::Ordering::Relaxed);
        if changed && op != "measure" && op != "quit" {
            *pending = Some(line);
            return Ok(Some(Err(())));
        }
        return Ok(Some(Ok(req)));
    }
}

fn reply<W: Write>(out: &mut W, v: &Value) -> Result<()> {
    writeln!(out, "{v}")?;
    out.flush()?;
    Ok(())
}

/// Stores a song a player analyzed (`dhunn inspect --json`'s summary), under the path or
/// ref the player knows it by, e.g. `yt:<video id>`.
fn measure(store: &mut Store, req: &Value) -> std::result::Result<(), String> {
    let path = req["path"]
        .as_str()
        .filter(|p| !p.is_empty())
        .ok_or("measure needs a path")?;
    let summary: dhunn_dsp::DspSummary = serde_json::from_value(req["summary"].clone())
        .map_err(|e| format!("not a DSP summary: {e}"))?;
    let artists = req["artists"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(|name| dhunn_core::ArtistCredit {
            name: name.to_owned(),
            role: dhunn_core::ArtistRole::Primary,
            mb_artist_id: None,
        })
        .collect();
    let meta = dhunn_core::TrackMeta {
        title: req["title"].as_str().unwrap_or(path).to_owned(),
        album: None,
        year: None,
        duration_s: req["duration"].as_f64().unwrap_or(0.0),
        mb_recording_id: None,
        artists,
    };
    let analysis = dhunn_store::NewAnalysis {
        content_hash: path.to_owned(),
        meta,
        features: summary.feature_vec(),
        summary_json: Some(req["summary"].to_string()),
    };
    let stamp = dhunn_store::FileStamp {
        size: 0,
        mtime_ns: 0,
    };
    store
        .save_analysis(path, stamp, &analysis)
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Requests before there are two analyzed songs: measuring works, picking doesn't yet.
fn learning<R: BufRead, W: Write>(
    mut store: Store,
    space: &SoundSpace,
    args: &SteerArgs,
    st: &mut State,
    lines: &mut std::io::Lines<R>,
    pending: &mut Option<String>,
    out: &mut W,
) -> Result<bool> {
    let known = |store: &Store, p: &str| store.track_by_path(p).ok().flatten().is_some();
    let who = listen::resolve_user(&store, args.user.as_deref())?
        .map_or_else(|| "guest".to_owned(), |u| u.name);
    loop {
        let req = match request(lines, pending, st, out)? {
            None => return Ok(false),
            Some(Err(())) => return Ok(true),
            Some(Ok(req)) => req,
        };
        let v = match req["op"].as_str().unwrap_or("") {
            "hello" => {
                st.hello(&req);
                json!({"ok": true, "protocol": PROTOCOL, "user": who,
                       "tracks": space.len(), "mode": "learning", "exploration": 0.0,
                       "clap": st.clap_available(), "clap_share": st.clap_share()})
            }
            "measure" => match measure(&mut store, &req) {
                Ok(()) => {
                    st.dirty = true;
                    st.queue_audio(&req);
                    json!({"ok": true})
                }
                Err(e) => json!({"ok": false, "error": e}),
            },
            "rank" => {
                let complete = st.complete(&store);
                let ranks: Vec<Value> = req["paths"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(|p| {
                        let t = store.track_by_path(p).ok().flatten();
                        let measured =
                            t.is_some_and(|t| complete.as_ref().is_none_or(|c| c.contains(&t)));
                        json!({"path": p, "measured": measured, "score": null})
                    })
                    .collect();
                json!({"ok": true, "ranks": ranks})
            }
            "played" => json!({"ok": true,
                               "known": req["path"].as_str().is_some_and(|p| known(&store, p))}),
            "quit" => {
                reply(out, &json!({"ok": true}))?;
                return Ok(false);
            }
            "finished" | "skip" | "choose" | "pause" | "resume" | "seek" | "from" | "like"
            | "unlike" | "likes" | "dislike" => json!({"ok": true}),
            _ => json!({"ok": false, "learning": true, "error": format!(
                "Melisma needs at least 2 analyzed songs to choose; it has {}", space.len())}),
        };
        reply(out, &v)?;
    }
}

/// Requests with a sound space to steer in. Returns true when it needs rebuilding.
fn steering<R: BufRead, W: Write>(
    store: Store,
    space: &SoundSpace,
    args: &SteerArgs,
    st: &mut State,
    lines: &mut std::io::Lines<R>,
    pending: &mut Option<String>,
    out: &mut W,
) -> Result<bool> {
    let places = Places::build(space);
    let user = listen::resolve_user(&store, args.user.as_deref())?;
    let seeds = listen::resolve_seeds(&store, space, &args.seeds, user.as_ref())?;
    let known = listen::know(&store, space, user.as_ref())?;
    let friends = listen::session_friends(&store, space, user.as_ref(), known.as_ref())?;
    let cfg = listen::session_config(
        &store,
        space,
        user.as_ref(),
        known.as_ref(),
        &friends,
        args,
        listen::now_ms() as u64,
    )?;
    let retainer = listen::retainer(space, known.as_ref());
    let sess = listen::start(space, &places, &seeds, cfg, retainer.as_ref())?;
    let mut store = store;
    let session = match st.session {
        Some(s) => s,
        None => {
            let params = json!({
                "seeds": seeds.iter().map(|t| t.0).collect::<Vec<_>>(),
                "exploration": sess.exploration(),
                "client": "engine",
                "private": args.private,
            });
            let s = store.start_session(
                user.as_ref().map(|u| u.id),
                sess.mode().name(),
                &params.to_string(),
            )?;
            st.session = Some(s);
            s
        }
    };
    let mut e = Engine {
        store,
        space,
        sess,
        known: known.as_ref(),
        listener: user.clone(),
        friends,
        remote: Vec::new(),
        solo: args.solo,
        session,
        user: user.as_ref().map(|u| u.id),
        who: user
            .as_ref()
            .map_or_else(|| "guest".into(), |u| u.name.clone()),
        st: std::mem::take(st),
        seeds,
    };
    e.replay();
    let tracks = space.len();
    let rebuild = loop {
        let req = match request(lines, pending, &e.st, out)? {
            None => break false,
            Some(Err(())) => break true,
            Some(Ok(req)) => req,
        };
        let (v, quit) = e.handle(&req, tracks);
        reply(out, &v)?;
        if quit {
            break false;
        }
    };
    if !rebuild {
        e.store.end_session(e.session)?;
    }
    *st = std::mem::take(&mut e.st);
    Ok(rebuild)
}

/// The engine protocol version (2: songs can be measured by the player, and chosen from
/// a set it offers).
const PROTOCOL: u32 = 2;

impl Engine<'_> {
    /// Applies a step to the session and remembers it for the next rebuild.
    fn step(&mut self, step: Step) {
        self.apply(&step);
        self.st.steps.push(step);
    }

    fn apply(&mut self, step: &Step) {
        match step {
            Step::From(t) => self.sess.start_from(*t),
            Step::Observe(t) => self.sess.observe(*t),
            Step::Feedback(t, fb) => self.sess.feedback(*t, *fb),
            Step::Mode(req) => {
                let _ = self.set_mode(req);
            }
            Step::Surprise => self.sess.set_mode(Mode::Surprise),
        }
    }

    /// Steers a freshly built session the way this one has been steered so far.
    fn replay(&mut self) {
        for step in self.st.steps.clone() {
            if let Step::Observe(t) | Step::From(t) | Step::Feedback(t, _) = step
                && !self.space.contains(t)
            {
                continue;
            }
            self.apply(&step);
        }
    }

    fn log(&mut self, t: Option<TrackId>, kind: EventKind, pos: Option<Duration>) {
        let pos = pos.map(|d| d.as_millis() as i64);
        if let Err(err) = self
            .store
            .log_event(self.session, self.user, t, kind, pos, None)
        {
            eprintln!("engine: could not log {}: {err}", kind.as_str());
        }
    }

    /// The track for a path: exactly as analyzed, or after resolving links.
    fn track_at(&self, path: &str) -> Option<TrackId> {
        if let Ok(Some(t)) = self.store.track_by_path(path) {
            return Some(t);
        }
        let real = std::fs::canonicalize(path).ok()?;
        self.store
            .track_by_path(&real.to_string_lossy())
            .ok()
            .flatten()
    }

    fn handle(&mut self, req: &Value, tracks: usize) -> (Value, bool) {
        let op = req["op"].as_str().unwrap_or("");
        let pos = req["pos"]
            .as_f64()
            .map(|s| Duration::from_secs_f64(s.max(0.0)));
        // The song a request is about: the given path, or the current song.
        let target = match req["path"].as_str() {
            Some(p) => self.track_at(p),
            None => self.st.current.map(|c| c.0),
        };
        let ok = json!({"ok": true});
        let reply = match op {
            "hello" => {
                self.st.hello(req);
                json!({
                    "ok": true,
                    "protocol": PROTOCOL,
                    "clap": self.st.clap_available(),
                    "clap_share": self.st.clap_share(),
                    "user": self.who,
                    "tracks": tracks,
                    "mode": self.mode(),
                    "exploration": self.sess.exploration(),
                })
            }
            "next" => match req["from"].as_array() {
                Some(from) => self.next_from(from),
                None => self.next(),
            },
            "rank" => self.rank(req["paths"].as_array().map_or(&[][..], |v| v.as_slice())),
            "measure" => match measure(&mut self.store, req) {
                Ok(()) => {
                    self.st.dirty = true;
                    self.st.queue_audio(req);
                    json!({"ok": true})
                }
                Err(e) => json!({"ok": false, "error": e}),
            },
            "from" => {
                let Some(t) = target else {
                    return (json!({"ok": true, "known": false}), false);
                };
                self.step(Step::From(t));
                json!({"ok": true, "known": true})
            }
            "mode" => match self.set_mode(req) {
                Ok(()) => {
                    self.st.steps.push(Step::Mode(req.clone()));
                    json!({"ok": true, "mode": self.mode(),
                           "exploration": self.sess.exploration()})
                }
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            },
            "taste-export" => match self.taste_export() {
                Ok(taste) => json!({"ok":true, "taste":taste}),
                Err(err) => json!({"ok":false, "error":err.to_string()}),
            },
            "taste-import" => {
                self.taste_import(req["tastes"].as_array().map_or(&[][..], |v| v.as_slice()));
                ok
            }
            "timecapsule" => match self.timecapsule() {
                Ok(songs) => json!({"ok": true, "songs": songs}),
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            },
            "recording" => match target.and_then(|t| self.store.recording_hash(t).ok().flatten()) {
                Some(hash) => json!({"ok": true, "hash": hash,
                    "duration_ms": target.and_then(|t| self.store.track(t).ok().flatten())
                        .map(|row| (row.duration_s * 1000.0) as u64).unwrap_or_default()}),
                None => json!({"ok": false, "error": "Melisma has not analyzed this track"}),
            },
            "locate" => match self
                .store
                .recording_paths(req["hash"].as_str().unwrap_or(""))
            {
                Ok(paths) => json!({"ok": true, "paths": paths}),
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            },
            "library" => match self.store.track_paths() {
                Ok(rows) => {
                    let paths: Vec<String> = rows
                        .into_iter()
                        .filter(|(t, _)| self.space.contains(*t))
                        .map(|(_, p)| p)
                        .collect();
                    json!({"ok": true, "paths": paths})
                }
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            },
            "likes" => {
                let liked = match self.user {
                    Some(u) => self.store.liked_tracks(u).unwrap_or_default(),
                    None => Default::default(),
                };
                let mut added = 0;
                for p in req["paths"].as_array().into_iter().flatten() {
                    if let Some(t) = p.as_str().and_then(|p| self.track_at(p))
                        && !liked.contains(&t)
                    {
                        self.log(Some(t), EventKind::Like, None);
                        added += 1;
                    }
                }
                json!({"ok": true, "added": added})
            }
            "unlike" => {
                if let Some(t) = target {
                    self.log(Some(t), EventKind::Unlike, None);
                }
                ok
            }
            "profile" => match &self.listener {
                Some(u) => match crate::profile::profile_lines(&self.store, self.space, u) {
                    Ok(lines) => json!({"ok": true, "lines": lines}),
                    Err(err) => json!({"ok": false, "error": err.to_string()}),
                },
                None => json!({"ok": false,
                               "error": "no listener: set DHUNN_USER (see `dhunn user list`)"}),
            },
            "upcoming" => self.upcoming(req["n"].as_u64().unwrap_or(5) as usize),
            "played" => {
                let Some(t) = target else {
                    self.st.current = None;
                    return (json!({"ok": true, "known": false}), false);
                };
                if self.st.offered != Some(t) {
                    // You chose it yourself: the session follows you there.
                    self.step(Step::Observe(t));
                }
                self.st.offered = None;
                let length = self
                    .store
                    .track(t)
                    .ok()
                    .flatten()
                    .map_or(Duration::ZERO, |r| {
                        Duration::from_secs_f64(r.duration_s.max(0.0))
                    });
                self.st.current = Some((t, length));
                self.log(Some(t), EventKind::Play, Some(Duration::ZERO));
                json!({"ok": true, "known": true})
            }
            "finished" => {
                if let Some((t, length)) = self.st.current.take() {
                    self.log(Some(t), EventKind::Complete, Some(length));
                    self.step(Step::Feedback(t, Feedback::Finished));
                }
                ok
            }
            "skip" => {
                if let Some((t, length)) = self.st.current.take() {
                    let at = match (pos, length.is_zero()) {
                        (Some(p), false) => (p.as_secs_f32() / length.as_secs_f32()).min(1.0),
                        _ => 0.0,
                    };
                    self.log(Some(t), EventKind::Skip, pos);
                    self.step(Step::Feedback(t, Feedback::Skipped { at }));
                }
                ok
            }
            "choose" => {
                if let Some((t, _)) = self.st.current.take() {
                    self.log(Some(t), EventKind::Choose, pos);
                }
                ok
            }
            "like" | "dislike" | "further" | "back" | "surprise" => {
                let Some(t) = target else {
                    let error = if req["path"].is_string() {
                        "melisma hasn't analyzed this song yet"
                    } else {
                        "nothing is playing"
                    };
                    return (json!({"ok": false, "error": error}), false);
                };
                let message = match op {
                    "like" => {
                        self.log(Some(t), EventKind::Like, pos);
                        self.step(Step::Feedback(t, Feedback::Like));
                        "loved · more like this".to_owned()
                    }
                    "dislike" => {
                        self.log(Some(t), EventKind::Dislike, pos);
                        self.step(Step::Feedback(t, Feedback::Dislike));
                        if self.st.current.is_some_and(|c| c.0 == t) {
                            self.st.current = None;
                        }
                        "never again".to_owned()
                    }
                    "further" => {
                        self.log(Some(t), EventKind::Further, pos);
                        self.step(Step::Feedback(t, Feedback::Further));
                        format!("further out · exploration {:.2}", self.sess.exploration())
                    }
                    "back" => {
                        self.log(Some(t), EventKind::Back, pos);
                        self.step(Step::Feedback(t, Feedback::Back));
                        format!(
                            "back toward home · exploration {:.2}",
                            self.sess.exploration()
                        )
                    }
                    _ => {
                        self.log(Some(t), EventKind::Surprise, pos);
                        self.step(Step::Surprise);
                        "a surprise is coming up next".to_owned()
                    }
                };
                json!({"ok": true, "message": message, "mode": self.mode(),
                       "exploration": self.sess.exploration()})
            }
            "pause" | "resume" | "seek" => {
                let kind = match op {
                    "pause" => EventKind::Pause,
                    "resume" => EventKind::Resume,
                    _ => EventKind::Seek,
                };
                if let Some((t, _)) = self.st.current {
                    self.log(Some(t), kind, pos);
                }
                ok
            }
            "quit" => {
                if let Some((t, _)) = self.st.current.take() {
                    self.log(Some(t), EventKind::Quit, pos);
                }
                return (ok, true);
            }
            other => json!({"ok": false, "error": format!("unknown op {other:?}")}),
        };
        (reply, false)
    }

    /// A new direction: a mode by name, or toward a song/artist, a described sound, or
    /// the part of a friend's taste you don't share yet.
    fn set_mode(&mut self, req: &Value) -> Result<()> {
        let mode = if let Some(words) = req["to"].as_str() {
            listen::destination(&self.store, self.space, words)?
        } else if let Some(text) = req["vibe"].as_str() {
            listen::vibe_target(self.space, text)?.0
        } else if let Some(who) = req["friend"].as_str() {
            let name = dhunn_core::normalize_name(who);
            if let Some((name, track)) = self
                .remote
                .iter()
                .find(|(n, _)| dhunn_core::normalize_name(n) == name)
            {
                Mode::Toward {
                    target: self.space.vector(*track).unwrap_or_default().to_vec(),
                    label: format!("{name}'s taste"),
                }
            } else {
                let f = crate::friends::find_friend(&self.store, &self.friends, who)?;
                let me = self.known.map(|k| k.profile.clone()).unwrap_or_default();
                Mode::Toward {
                    target: dhunn_profile::beyond_me(&me, &f.profile)
                        .ok_or_else(|| anyhow::anyhow!("{} has no taste profile yet", f.name))?,
                    label: format!("{}'s taste", f.name),
                }
            }
        } else {
            match req["mode"].as_str().unwrap_or("") {
                "drift" => Mode::Drift,
                "usual" => Mode::Usual,
                "new" => Mode::New,
                "surprise" => Mode::Surprise,
                other => anyhow::bail!("unknown mode {other:?} (drift, usual, new, surprise)"),
            }
        };
        self.sess.set_mode(mode);
        Ok(())
    }

    fn taste_export(&self) -> Result<Value> {
        let mut regions = Vec::new();
        if let Some(user) = &self.listener {
            let sessions = crate::friends::sessions_of(&self.store, user, false)?;
            let profile = crate::friends::profile_from(&self.store, self.space, &sessions)?;
            for region in profile.regions.iter().take(3) {
                if let Some(sound) = self.taste_mean(&region.top)? {
                    regions.push(json!({"weight":region.share, "sound":sound}));
                }
            }
            if regions.is_empty() {
                let mut weighted: Vec<_> = profile
                    .weight
                    .into_iter()
                    .filter(|(_, weight)| *weight > 0.0)
                    .collect();
                weighted.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.0.cmp(&b.0.0)));
                let tracks: Vec<_> = weighted
                    .into_iter()
                    .take(5)
                    .map(|(track, _)| track)
                    .collect();
                if let Some(sound) = self.taste_mean(&tracks)? {
                    regions.push(json!({"weight":1.0, "sound":sound}));
                }
            }
        }
        Ok(json!({"version":dhunn_dsp::DSP_VERSION, "regions":regions}))
    }

    fn taste_mean(&self, tracks: &[TrackId]) -> Result<Option<Vec<f32>>> {
        let mut samples = Vec::new();
        for &track in tracks {
            if let Some(row) = self
                .store
                .track_features(track, "dsp", dhunn_dsp::DSP_VERSION)?
            {
                samples.push(row);
            }
        }
        // Publish aggregates only. Sparse histories stay on the device.
        if samples.len() < 3 {
            return Ok(None);
        }
        let mut mean = vec![0.0; samples[0].len()];
        for row in &samples {
            for (sum, value) in mean.iter_mut().zip(row) {
                *sum += value / samples.len() as f32;
            }
        }
        Ok(Some(mean))
    }

    fn taste_import(&mut self, cards: &[Value]) {
        let mut signal = dhunn_profile::friend_signal(&self.friends);
        self.remote.clear();
        for card in cards.iter().take(99) {
            let Some(name) = card["name"].as_str().filter(|n| !n.is_empty()) else {
                continue;
            };
            let taste = &card["taste"];
            if taste["version"].as_u64() != Some(dhunn_dsp::DSP_VERSION as u64) {
                continue;
            }
            let Some(regions) = taste["regions"].as_array() else {
                continue;
            };
            let mut matches = Vec::new();
            for region in regions.iter().take(3) {
                let Ok(raw) = serde_json::from_value::<Vec<f32>>(region["sound"].clone()) else {
                    continue;
                };
                let weight = region["weight"]
                    .as_f64()
                    .unwrap_or_default()
                    .clamp(0.0, 1.0) as f32;
                for (track, similarity) in self.space.nearest_raw_dsp(&raw, 4) {
                    if weight > 0.0 && similarity >= 0.45 {
                        matches.push((track, similarity * (0.40 + 0.20 * weight)));
                    }
                }
            }
            if let Some(&(target, _)) = matches.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                let who = (self.friends.len() + self.remote.len()) as u32;
                self.remote.push((name.to_owned(), target));
                for (track, strength) in matches {
                    let prior = signal.entry(track).or_insert((0.0, who));
                    if strength > prior.0 {
                        *prior = (strength, who);
                    }
                }
            }
        }
        self.sess.set_friend_signal(if self.solo {
            Default::default()
        } else {
            signal
        });
    }

    fn timecapsule(&self) -> Result<Vec<Value>> {
        let Some(user) = self.user else {
            return Ok(Vec::new());
        };
        let cutoff = listen::now_ms() - 30 * 24 * 60 * 60 * 1000;
        let recent = self.store.recently_played(user, cutoff)?;
        let mut tracks = self.store.track_play_stats(user)?;
        tracks.retain(|(track, plays, _, ts)| {
            *plays > 0 && *ts <= cutoff / 1000 && !recent.contains(track)
        });
        tracks
            .sort_unstable_by_key(|&(track, plays, _, ts)| (std::cmp::Reverse(plays), ts, track.0));
        let mut songs = Vec::new();
        for (track, plays, _, ts) in tracks {
            if let Some(path) = self.store.track_path(track)? {
                songs.push(json!({"path": path, "play_count": plays, "last_played": ts}));
                if songs.len() == 20 {
                    break;
                }
            }
        }
        Ok(songs)
    }

    fn mode(&self) -> String {
        match self.sess.mode() {
            Mode::Toward { label, .. } => format!("toward {label}"),
            m => m.name().to_owned(),
        }
    }

    fn next(&mut self) -> Value {
        // A few tries, in case a pick's file has gone missing.
        for _ in 0..25 {
            let Some(pick) = self.sess.next_pick() else {
                return json!({"ok": false, "error": "that's the whole library", "done": true});
            };
            let t = pick.track;
            let Some(mut song) = self.describe(&pick) else {
                self.log(Some(t), EventKind::Error, None);
                continue;
            };
            self.st.offered = Some(t);
            self.st.steps.push(Step::Observe(t));
            song["ok"] = json!(true);
            song["mode"] = json!(self.mode());
            song["exploration"] = json!(self.sess.exploration());
            return song;
        }
        json!({"ok": false, "error": "couldn't find a playable song"})
    }

    /// A player offering its own songs means the engine's seeds were only a starting
    /// point: they can be picked like any other song (unless they really played).
    fn release_seeds(&mut self) {
        let played: Vec<TrackId> = self
            .st
            .steps
            .iter()
            .filter_map(|s| match s {
                Step::Observe(t) => Some(*t),
                _ => None,
            })
            .collect();
        let seeds: Vec<TrackId> = std::mem::take(&mut self.seeds)
            .into_iter()
            .filter(|t| !played.contains(t))
            .collect();
        self.sess.forget_heard(&seeds);
    }

    /// The next pick from songs a player offers (only those it has measured).
    fn next_from(&mut self, from: &[Value]) -> Value {
        self.release_seeds();
        let only = self.measured(from);
        if only.is_empty() {
            return json!({"ok": false, "error": "none of these songs have been measured"});
        }
        self.sess
            .set_only(Some(only.into_iter().map(|(_, t)| t).collect()));
        let pick = self.next();
        self.sess.set_only(None);
        pick
    }

    /// Scores for songs a player offers; songs not measured (or already heard in this
    /// session) have no score.
    fn rank(&mut self, paths: &[Value]) -> Value {
        let complete = self.st.complete(&self.store);
        self.release_seeds();
        let measured: HashMap<String, TrackId> = self.measured(paths).into_iter().collect();
        self.sess
            .set_only(Some(measured.values().copied().collect()));
        let scores: HashMap<TrackId, f32> = self
            .sess
            .ranked(measured.len().max(1))
            .into_iter()
            .collect();
        self.sess.set_only(None);
        let ranks: Vec<Value> = paths
            .iter()
            .filter_map(Value::as_str)
            .map(|p| {
                let t = measured.get(p);
                let done = t.is_some_and(|t| complete.as_ref().is_none_or(|c| c.contains(t)));
                let why: Vec<String> = t
                    .and_then(|&t| self.sess.reason(t))
                    .map(|r| listen::reason_text(&self.store, &r))
                    .into_iter()
                    .collect();
                json!({"path": p, "measured": done,
                       "score": t.and_then(|t| scores.get(t)), "why": why})
            })
            .collect();
        json!({"ok": true, "ranks": ranks})
    }

    /// The paths among these that are measured songs in the sound space.
    fn measured(&self, paths: &[Value]) -> Vec<(String, TrackId)> {
        paths
            .iter()
            .filter_map(Value::as_str)
            .filter_map(|p| Some((p.to_owned(), self.track_at(p)?)))
            .filter(|(_, t)| self.space.contains(*t))
            .collect()
    }

    /// What melisma would play next if you listen straight through (a forecast: skipping
    /// or steering changes it).
    fn upcoming(&self, n: usize) -> Value {
        let current = self.st.current.map(|c| c.0);
        let songs: Vec<Value> = self
            .sess
            .forecast(current, n.clamp(1, 20))
            .iter()
            .filter_map(|p| self.describe(p))
            .collect();
        json!({"ok": true, "songs": songs, "mode": self.mode()})
    }

    /// A pick as JSON: its file, details and reasons. None if the file is gone.
    fn describe(&self, pick: &dhunn_steer::Pick) -> Option<Value> {
        let t = pick.track;
        let path = self.store.track_path(t).ok().flatten()?;
        // A player's ref (`yt:…`) isn't a file; a file must still be there.
        if Path::new(&path).is_absolute() && !Path::new(&path).exists() {
            return None;
        }
        let row = self.store.track(t).ok().flatten();
        let mut why = Vec::new();
        if let Some(r) = &pick.reason {
            why.push(listen::reason_text(&self.store, r));
        }
        let leg = listen::leg_text(pick.leg.as_ref());
        if !leg.is_empty() {
            why.push(leg);
        }
        if let Some(f) = pick.friend.and_then(|(w, s)| {
            if (w as usize) < self.friends.len() {
                crate::friends::friend_text(&self.friends, w, s)
            } else {
                self.remote
                    .get(w as usize - self.friends.len())
                    .map(|(name, _)| format!("Close to {name}'s taste"))
            }
        }) {
            why.push(f);
        }
        if let Some(k) = pick.keep {
            why.push(format!("{:.0}% likely you keep listening", k * 100.0));
        }
        Some(json!({
            "path": path,
            "track": t.0,
            "title": row.as_ref().map(|r| r.title.clone()),
            "artist": row.as_ref().map(|r| r.artists.join(", ")),
            "album": row.as_ref().and_then(|r| r.album.clone()),
            "why": why,
            "leg": pick.leg.as_ref().map(|leg| json!({
                "step": leg.step, "of": leg.of, "hop": leg.hop
            })),
            "facts": listen::facts(&self.store, t),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::listen::ModeArg;

    fn args() -> SteerArgs {
        SteerArgs {
            seeds: vec![],
            user: None,
            adventure: None,
            mode: ModeArg::Drift,
            to: None,
            vibe: None,
            friend: None,
            with: vec![],
            solo: false,
            private: false,
        }
    }

    /// The summary `dhunn inspect --json` would print for a tone at `hz`, pulsing at `bpm`.
    fn summary(hz: f32, bpm: f32) -> Value {
        let sr = dhunn_core::ANALYSIS_SAMPLE_RATE;
        let samples: Vec<f32> = (0..sr * 8)
            .map(|i| {
                let t = i as f32 / sr as f32;
                let pulse = 0.5 + 0.5 * (std::f32::consts::TAU * bpm / 60.0 * t).sin().max(0.0);
                pulse
                    * (0.5 * (std::f32::consts::TAU * hz * t).sin()
                        + 0.2 * (std::f32::consts::TAU * 2.0 * hz * t).sin())
            })
            .collect();
        let (s, _) = dhunn_dsp::analyze(&samples, sr, &Default::default()).unwrap();
        serde_json::to_value(s).unwrap()
    }

    fn measure(path: &str, hz: f32) -> Value {
        json!({"op": "measure", "path": path, "title": path, "artists": ["Someone"],
               "duration": 200.0, "summary": summary(hz, 60.0 + hz / 10.0)})
    }

    /// Runs one engine on a fresh database with these requests; returns its replies.
    fn talk(requests: &[Value]) -> Vec<Value> {
        talk_as(None, requests)
    }

    /// Like `talk`, with this listener already added to the library.
    fn talk_as(listener: Option<&str>, requests: &[Value]) -> Vec<Value> {
        let dir = tempfile::tempdir().unwrap();
        talk_in(
            dir.path(),
            listener,
            &dir.path().join("no-models"),
            requests,
        )
    }

    /// Runs one engine on the library in `dir`, with CLAP looked for in `models`.
    fn talk_in(
        dir: &Path,
        listener: Option<&str>,
        models: &Path,
        requests: &[Value],
    ) -> Vec<Value> {
        if let Some(name) = listener {
            open(&dir.join("lib.db"))
                .unwrap()
                .add_user(name, 0.5)
                .unwrap();
        }
        let input: String = requests.iter().map(|r| format!("{r}\n")).collect();
        let mut out = Vec::new();
        serve_with(
            &dir.join("lib.db"),
            &args(),
            models,
            input.as_bytes(),
            &mut out,
        )
        .unwrap();
        String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    const TONES: [(&str, f32); 6] = [
        ("yt:aaaaaaaaaaa", 110.0),
        ("yt:bbbbbbbbbbb", 220.0),
        ("yt:ccccccccccc", 330.0),
        ("yt:ddddddddddd", 440.0),
        ("yt:eeeeeeeeeee", 880.0),
        ("yt:fffffffffff", 1760.0),
    ];

    fn measure_all() -> Vec<Value> {
        TONES.iter().map(|(p, hz)| measure(p, *hz)).collect()
    }

    #[test]
    fn an_empty_library_starts_and_speaks_protocol_2() {
        let r = talk(&[json!({"op": "hello"})]);
        assert_eq!(r[0]["ok"], true, "{}", r[0]);
        assert_eq!(r[0]["protocol"], 2);
        assert_eq!(r[0]["tracks"], 0);
    }

    #[test]
    fn an_empty_library_still_says_who_is_listening() {
        let r = talk_as(Some("Krish"), &[json!({"op": "hello"})]);
        assert_eq!(r[0]["user"], "Krish", "{}", r[0]);
    }

    /// 8 s of a tone as a 48 kHz WAV, base64, as a player sends it with `measure`.
    fn wav_base64(hz: f32) -> String {
        use base64::Engine as _;
        let mut cursor = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::new(&mut cursor, spec).unwrap();
        for i in 0..48_000 * 8 {
            let t = i as f32 / 48_000.0;
            w.write_sample(((std::f32::consts::TAU * hz * t).sin() * 12_000.0) as i16)
                .unwrap();
        }
        w.finalize().unwrap();
        base64::engine::general_purpose::STANDARD.encode(cursor.into_inner())
    }

    /// ffmpeg writing WAV to a pipe can't go back to fill in the sizes, so it leaves
    /// them unknown (0xFFFFFFFF), as here, with the LIST chunk it adds.
    #[test]
    fn streamed_wavs_decode() {
        use base64::Engine as _;
        let mut wav = Vec::new();
        wav.extend(b"RIFF\xff\xff\xff\xffWAVE");
        wav.extend(b"fmt \x10\0\0\0\x01\0\x01\0");
        wav.extend(48_000u32.to_le_bytes());
        wav.extend(96_000u32.to_le_bytes());
        wav.extend(b"\x02\0\x10\0");
        wav.extend(b"LIST\x04\0\0\0INFO");
        wav.extend(b"data\xff\xff\xff\xff");
        for i in 0..48_000i32 {
            wav.extend(((i % 100) as i16 * 100).to_le_bytes());
        }
        let audio = decode_wav(&base64::engine::general_purpose::STANDARD.encode(&wav)).unwrap();
        assert_eq!(audio.sample_rate, 48_000);
        assert_eq!(audio.samples.len(), 48_000);
    }

    #[test]
    fn hello_says_whether_clap_can_be_used_and_takes_a_share() {
        let r = talk(&[json!({"op": "hello", "clap_share": 0.5})]);
        assert_eq!(r[0]["clap"], false, "{}", r[0]);
        assert_eq!(r[0]["clap_share"], 0.5, "{}", r[0]);
        let r = talk(&[json!({"op": "hello"})]);
        assert_eq!(
            r[0]["clap_share"], 0.25,
            "the default stays for local players: {}",
            r[0]
        );
    }

    #[test]
    fn audio_without_a_model_is_measured_without_clap() {
        let mut m = measure("yt:aaaaaaaaaaa", 220.0);
        m["audio"] = json!(wav_base64(220.0));
        let r = talk(&[m, json!({"op": "hello"})]);
        assert_eq!(r[0]["ok"], true, "{}", r[0]);
        assert_eq!(r[1]["tracks"], 1);
    }

    #[test]
    fn with_the_model_a_song_needs_clap_to_count_as_measured() {
        let models = dhunn_embed::default_dir(dirs::data_dir().as_deref());
        if !models.join("clap.json").exists() {
            eprintln!("skipped: no CLAP model installed");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut a = measure("yt:aaaaaaaaaaa", 220.0);
        a["audio"] = json!(wav_base64(220.0));
        let b = measure("yt:bbbbbbbbbbb", 880.0); // no audio: no embedding
        talk_in(dir.path(), None, &models, &[a, b]);
        let r = talk_in(
            dir.path(),
            None,
            &models,
            &[json!({"op": "rank", "paths": ["yt:aaaaaaaaaaa", "yt:bbbbbbbbbbb"]})],
        );
        assert_eq!(r[0]["ranks"][0]["measured"], true, "{}", r[0]);
        assert_eq!(
            r[0]["ranks"][1]["measured"], false,
            "without its embedding, measure it again: {}",
            r[0]
        );
    }

    #[test]
    fn audio_with_the_model_gets_a_clap_embedding() {
        let models = dhunn_embed::default_dir(dirs::data_dir().as_deref());
        if !models.join("clap.json").exists() {
            eprintln!("skipped: no CLAP model installed");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut a = measure("yt:aaaaaaaaaaa", 220.0);
        a["audio"] = json!(wav_base64(220.0));
        let mut b = measure("yt:bbbbbbbbbbb", 880.0);
        b["audio"] = json!(wav_base64(880.0));
        let r = talk_in(dir.path(), None, &models, &[json!({"op": "hello"}), a, b]);
        assert_eq!(r[0]["clap"], true, "{}", r[0]);
        // The engine finishes queued embeddings before it exits.
        let store = open(&dir.path().join("lib.db")).unwrap();
        let embedded = store.latest_embeddings(dhunn_embed::MODEL).unwrap();
        assert_eq!(embedded.len(), 2, "both songs should have CLAP embeddings");
    }

    #[test]
    fn a_measured_song_is_known_by_its_ref() {
        let r = talk(&[
            measure("yt:aaaaaaaaaaa", 220.0),
            json!({"op": "played", "path": "yt:aaaaaaaaaaa"}),
            json!({"op": "hello"}),
        ]);
        assert_eq!(r[0]["ok"], true, "{}", r[0]);
        assert_eq!(r[1]["known"], true, "{}", r[1]);
        assert_eq!(r[2]["tracks"], 1);
    }

    #[test]
    fn measuring_a_song_again_updates_it() {
        let r = talk(&[
            measure("yt:aaaaaaaaaaa", 220.0),
            measure("yt:aaaaaaaaaaa", 440.0),
            json!({"op": "hello"}),
        ]);
        assert_eq!(r[2]["tracks"], 1);
    }

    #[test]
    fn a_summary_that_is_not_one_is_refused() {
        let r = talk(&[
            json!({"op": "measure", "path": "yt:aaaaaaaaaaa", "title": "x",
                              "summary": {"nope": 1}}),
        ]);
        assert_eq!(r[0]["ok"], false);
    }

    #[test]
    fn next_picks_only_from_the_offered_songs() {
        let mut reqs = measure_all();
        reqs.push(json!({"op": "from", "path": "yt:aaaaaaaaaaa"}));
        reqs.push(json!({"op": "next", "from": ["yt:ccccccccccc", "yt:eeeeeeeeeee"]}));
        let r = talk(&reqs);
        let pick = &r[r.len() - 1];
        assert_eq!(pick["ok"], true, "{pick}");
        let path = pick["path"].as_str().unwrap();
        assert!(
            ["yt:ccccccccccc", "yt:eeeeeeeeeee"].contains(&path),
            "{path}"
        );
        // The reason names one of your taste anchors, and says so.
        let why = pick["why"][0].as_str().unwrap_or("");
        assert!(why.ends_with("(from your taste)"), "{why}");
    }

    #[test]
    fn next_from_songs_it_has_not_measured_says_so() {
        let mut reqs = measure_all();
        reqs.push(json!({"op": "next", "from": ["yt:zzzzzzzzzzz"]}));
        let r = talk(&reqs);
        assert_eq!(r[r.len() - 1]["ok"], false);
    }

    #[test]
    fn songs_measured_during_a_session_can_be_picked() {
        let mut reqs: Vec<Value> = measure_all()[..4].to_vec();
        reqs.push(json!({"op": "next", "from": ["yt:bbbbbbbbbbb"]}));
        reqs.push(measure("yt:fffffffffff", 1760.0));
        reqs.push(json!({"op": "next", "from": ["yt:fffffffffff"]}));
        let r = talk(&reqs);
        assert_eq!(r[4]["path"], "yt:bbbbbbbbbbb", "{}", r[4]);
        assert_eq!(r[6]["path"], "yt:fffffffffff", "{}", r[6]);
    }

    #[test]
    fn a_dislike_lasts_through_a_rebuild() {
        let mut reqs: Vec<Value> = measure_all()[..5].to_vec();
        reqs.push(json!({"op": "from", "path": "yt:aaaaaaaaaaa"}));
        reqs.push(json!({"op": "dislike", "path": "yt:bbbbbbbbbbb"}));
        reqs.push(measure("yt:fffffffffff", 1760.0)); // forces a rebuild
        for _ in 0..5 {
            reqs.push(json!({"op": "next", "from": ["yt:bbbbbbbbbbb", "yt:fffffffffff"]}));
        }
        let r = talk(&reqs);
        for pick in &r[8..] {
            assert_ne!(pick["path"], "yt:bbbbbbbbbbb", "{pick}");
        }
    }

    #[test]
    fn rank_scores_measured_songs_and_marks_the_rest() {
        let mut reqs = measure_all();
        reqs.push(json!({"op": "from", "path": "yt:aaaaaaaaaaa"}));
        reqs.push(json!({"op": "rank", "paths": ["yt:bbbbbbbbbbb", "yt:zzzzzzzzzzz"]}));
        let r = talk(&reqs);
        let ranks = r[r.len() - 1]["ranks"].as_array().unwrap().clone();
        let by: HashMap<&str, &Value> = ranks
            .iter()
            .map(|x| (x["path"].as_str().unwrap(), x))
            .collect();
        assert_eq!(by["yt:bbbbbbbbbbb"]["measured"], true);
        assert!(by["yt:bbbbbbbbbbb"]["score"].is_number());
        let why = by["yt:bbbbbbbbbbb"]["why"][0].as_str().unwrap_or("");
        assert!(
            why.ends_with("(from your taste)"),
            "rank explains its scores: {why:?}"
        );
        assert_eq!(by["yt:zzzzzzzzzzz"]["measured"], false);
    }

    #[test]
    fn the_song_the_engine_started_from_can_still_be_picked() {
        // With two songs, one of them is the session's starting point.
        let r = talk(&[
            measure("yt:aaaaaaaaaaa", 220.0),
            measure("yt:bbbbbbbbbbb", 880.0),
            json!({"op": "next", "from": ["yt:aaaaaaaaaaa"]}),
            json!({"op": "next", "from": ["yt:bbbbbbbbbbb"]}),
        ]);
        assert_eq!(r[2]["path"], "yt:aaaaaaaaaaa", "{}", r[2]);
        assert_eq!(r[3]["path"], "yt:bbbbbbbbbbb", "{}", r[3]);
    }

    #[test]
    fn rank_with_one_song_says_it_is_measured() {
        let r = talk(&[
            measure("yt:aaaaaaaaaaa", 220.0),
            json!({"op": "rank", "paths": ["yt:aaaaaaaaaaa", "yt:zzzzzzzzzzz"]}),
        ]);
        assert_eq!(r[1]["ranks"][0]["measured"], true, "{}", r[1]);
        assert_eq!(r[1]["ranks"][1]["measured"], false, "{}", r[1]);
    }

    #[test]
    fn rank_before_there_is_a_library_marks_everything_unmeasured() {
        let r = talk(&[json!({"op": "rank", "paths": ["yt:aaaaaaaaaaa"]})]);
        assert_eq!(r[0]["ok"], true);
        assert_eq!(r[0]["ranks"][0]["measured"], false);
    }
}
