//! Cross-process MPC/MHE cycle state persistence (`CycleState`).
//!
//! Stores both human-readable grid-level entity state (values, biases, reference trajectory
//! starts, frozen default set points) and full-fidelity collocation/MHE/dual warm-start state
//! so that scheduled/cron MPC and MHE processes (restarting every few minutes) achieve exact
//! parity with in-memory cycling while remaining resilient to model edits.
//!
//! Two formats are supported with automatic detection on load:
//!
//! * **Binary (default, `.gkstate`)**: compact little-endian IEEE-754 layout with a 4-byte magic
//!   header (`GKST`), schema version, payload length, and 64-bit FNV-1a integrity checksum.
//!   Requires zero external dependencies and preserves `NaN` bit-for-bit.
//! * **JSON (`.json`, feature `serde`)**: human-readable, diffable JSON representation with
//!   `null`-encoded `NaN` support so MHE windows round-trip faithfully.
//!
//! File writes are atomic (write to a sibling temporary file in the same directory, then rename)
//! so an interrupted process never corrupts the last good plant state.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// Current `CycleState` schema version.
pub const STATE_SCHEMA_VERSION: u32 = 1;

/// 4-byte magic header identifying the compact binary state format.
pub const BINARY_MAGIC: [u8; 4] = *b"GKST";

/// Serialization format for [`CycleState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateFormat {
    /// Compact little-endian binary format with integrity checksum (default).
    Binary,
    /// Human-readable JSON format (requires feature `serde`).
    Json,
}

impl StateFormat {
    /// Infer format from a file path extension (`.json` → [`StateFormat::Json`], everything else
    /// → [`StateFormat::Binary`]).
    pub fn from_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("json") => StateFormat::Json,
            _ => StateFormat::Binary,
        }
    }
}

/// Errors produced when encoding, decoding, saving, or loading [`CycleState`].
#[derive(Debug)]
pub enum StateError {
    /// Filesystem I/O failure.
    Io(std::io::Error),
    /// Invalid header, truncated payload, checksum mismatch, or malformed JSON.
    Format(String),
    /// Incompatible schema version.
    UnsupportedVersion(u32),
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StateError::Io(e) => write!(f, "state I/O error: {e}"),
            StateError::Format(m) => write!(f, "invalid cycle state: {m}"),
            StateError::UnsupportedVersion(v) => write!(
                f,
                "unsupported cycle state schema version {v} (supported: {STATE_SCHEMA_VERSION})"
            ),
        }
    }
}

impl std::error::Error for StateError {}

impl From<std::io::Error> for StateError {
    fn from(e: std::io::Error) -> Self {
        StateError::Io(e)
    }
}

/// Grid-level state for one model entity (parameter or variable), keyed by name.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EntityState {
    /// Values on the time grid `t_0 .. t_N` (or length 1 for steady-state).
    #[cfg_attr(feature = "serde", serde(with = "vec_f64_json"))]
    pub values: Vec<f64>,
    /// CV additive bias (IMODE 6/9).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub bias: Option<f64>,
    /// Last implemented / initial value (`LSTVAL`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub lstval: Option<f64>,
    /// Newly computed optimal value (`NEWVAL`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub newval: Option<f64>,
    /// Frozen initial default set point of a CV (A-45).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub default_sp: Option<f64>,
    /// Carried reference trajectory start `[sp, sphi, splo]` for `TR_INIT = 1` (A-28).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub reference_start: Option<[f64; 3]>,
}

/// MHE estimation window state for one measured CV across all collocation nodes (A-27).
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MeasurementWindowState {
    /// Measurements at every collocation node (`NaN` where no measurement exists).
    #[cfg_attr(feature = "serde", serde(with = "vec_f64_json"))]
    pub measurements: Vec<f64>,
    /// Prior model values at every collocation node (`NaN` where no prior exists).
    #[cfg_attr(feature = "serde", serde(with = "vec_f64_json"))]
    pub prior: Vec<f64>,
    /// Solution at every collocation node.
    #[cfg_attr(feature = "serde", serde(with = "vec_f64_json"))]
    pub solution: Vec<f64>,
}

/// Solver-level primal and dual warm-start vectors from the previous solve.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SolverWarmStart {
    /// Number of transcribed variables (for structural compatibility check on load).
    pub n_vars: usize,
    /// Number of transcribed constraints (for structural compatibility check on load).
    pub n_cons: usize,
    /// Final barrier parameter `μ`.
    pub mu: f64,
    /// Full primal vector `x`.
    #[cfg_attr(feature = "serde", serde(with = "vec_f64_json"))]
    pub x: Vec<f64>,
    /// Constraint multipliers `λ`.
    #[cfg_attr(feature = "serde", serde(with = "vec_f64_json"))]
    pub lambda: Vec<f64>,
    /// Variable lower-bound multipliers `z_L`.
    #[cfg_attr(feature = "serde", serde(with = "vec_f64_json"))]
    pub z_lower: Vec<f64>,
    /// Variable upper-bound multipliers `z_U`.
    #[cfg_attr(feature = "serde", serde(with = "vec_f64_json"))]
    pub z_upper: Vec<f64>,
}

/// Complete persisted cycle state for closed-loop MPC, MHE, simulation, or steady-state runs.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CycleState {
    /// Format schema version (always [`STATE_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Model name (informational).
    pub model_name: String,
    /// GEKKO mode (`IMODE`, 1..=9).
    pub imode: i64,
    /// Collocation nodes per interval (`NODES`, 2..=6; 0 for steady-state).
    pub nodes: usize,
    /// Completed successful cycle count (`CYCLECOUNT`).
    pub cycle_count: u64,
    /// Grid time vector `t_0 .. t_N` (empty for steady-state).
    #[cfg_attr(feature = "serde", serde(default, with = "vec_f64_json"))]
    pub time: Vec<f64>,
    /// Full collocation time vector (empty for steady-state).
    #[cfg_attr(feature = "serde", serde(default, with = "vec_f64_json"))]
    pub collocation_time: Vec<f64>,
    /// Grid-level entity state keyed by entity name.
    #[cfg_attr(feature = "serde", serde(default))]
    pub entities: BTreeMap<String, EntityState>,
    /// Full collocation-node trajectories keyed by variable name (`1 + N * (nodes - 1)` entries).
    #[cfg_attr(feature = "serde", serde(default, with = "map_vec_f64_json"))]
    pub collocation_nodes: BTreeMap<String, Vec<f64>>,
    /// Derivative collocation trajectories after `t_0` keyed by variable name.
    #[cfg_attr(feature = "serde", serde(default, with = "map_vec_f64_json"))]
    pub collocation_derivatives: BTreeMap<String, Vec<f64>>,
    /// IMODE 5/8 MHE estimation windows keyed by CV name.
    #[cfg_attr(feature = "serde", serde(default))]
    pub measurement_windows: BTreeMap<String, MeasurementWindowState>,
    /// Optional solver primal/dual warm start.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub solver_warm_start: Option<SolverWarmStart>,
}

impl Default for CycleState {
    fn default() -> Self {
        Self {
            schema_version: STATE_SCHEMA_VERSION,
            model_name: String::new(),
            imode: 3,
            nodes: 2,
            cycle_count: 0,
            time: Vec::new(),
            collocation_time: Vec::new(),
            entities: BTreeMap::new(),
            collocation_nodes: BTreeMap::new(),
            collocation_derivatives: BTreeMap::new(),
            measurement_windows: BTreeMap::new(),
            solver_warm_start: None,
        }
    }
}

impl CycleState {
    /// Encode to the compact binary format (`GKST` magic + version + length + FNV-1a checksum).
    pub fn to_binary(&self) -> Vec<u8> {
        let mut payload = Vec::with_capacity(512);
        write_str(&mut payload, &self.model_name);
        write_i64(&mut payload, self.imode);
        write_u64(&mut payload, self.nodes as u64);
        write_u64(&mut payload, self.cycle_count);
        write_f64_slice(&mut payload, &self.time);
        write_f64_slice(&mut payload, &self.collocation_time);

        write_u64(&mut payload, self.entities.len() as u64);
        for (name, es) in &self.entities {
            write_str(&mut payload, name);
            write_f64_slice(&mut payload, &es.values);
            write_opt_f64(&mut payload, es.bias);
            write_opt_f64(&mut payload, es.lstval);
            write_opt_f64(&mut payload, es.newval);
            write_opt_f64(&mut payload, es.default_sp);
            match es.reference_start {
                None => payload.push(0),
                Some([a, b, c]) => {
                    payload.push(1);
                    write_f64(&mut payload, a);
                    write_f64(&mut payload, b);
                    write_f64(&mut payload, c);
                }
            }
        }

        write_f64_map(&mut payload, &self.collocation_nodes);
        write_f64_map(&mut payload, &self.collocation_derivatives);

        write_u64(&mut payload, self.measurement_windows.len() as u64);
        for (name, win) in &self.measurement_windows {
            write_str(&mut payload, name);
            write_f64_slice(&mut payload, &win.measurements);
            write_f64_slice(&mut payload, &win.prior);
            write_f64_slice(&mut payload, &win.solution);
        }

        match &self.solver_warm_start {
            None => payload.push(0),
            Some(ws) => {
                payload.push(1);
                write_u64(&mut payload, ws.n_vars as u64);
                write_u64(&mut payload, ws.n_cons as u64);
                write_f64(&mut payload, ws.mu);
                write_f64_slice(&mut payload, &ws.x);
                write_f64_slice(&mut payload, &ws.lambda);
                write_f64_slice(&mut payload, &ws.z_lower);
                write_f64_slice(&mut payload, &ws.z_upper);
            }
        }

        let checksum = fnv1a_64(&payload);
        let mut out = Vec::with_capacity(24 + payload.len());
        out.extend_from_slice(&BINARY_MAGIC);
        out.extend_from_slice(&STATE_SCHEMA_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    /// Decode from the compact binary format, validating magic, version, length, and checksum.
    pub fn from_binary(bytes: &[u8]) -> Result<Self, StateError> {
        if bytes.len() < 24 {
            return Err(StateError::Format("binary state too short".into()));
        }
        if bytes[0..4] != BINARY_MAGIC {
            return Err(StateError::Format(
                "missing GKST binary state header".into(),
            ));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
        if version != STATE_SCHEMA_VERSION {
            return Err(StateError::UnsupportedVersion(version));
        }
        let payload_len = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes")) as usize;
        let expected_crc = u64::from_le_bytes(bytes[16..24].try_into().expect("8 bytes"));
        let payload = bytes
            .get(24..24 + payload_len)
            .ok_or_else(|| StateError::Format("truncated binary state payload".into()))?;
        if bytes.len() != 24 + payload_len {
            return Err(StateError::Format(
                "trailing bytes after binary state payload".into(),
            ));
        }
        let actual_crc = fnv1a_64(payload);
        if actual_crc != expected_crc {
            return Err(StateError::Format(format!(
                "binary state checksum mismatch (expected {expected_crc:#018x}, got {actual_crc:#018x})"
            )));
        }

        let mut cur = Reader::new(payload);
        let model_name = cur.read_str()?;
        let imode = cur.read_i64()?;
        let nodes = cur.read_usize()?;
        let cycle_count = cur.read_u64()?;
        let time = cur.read_f64_vec()?;
        let collocation_time = cur.read_f64_vec()?;

        let n_entities = cur.read_usize()?;
        let mut entities = BTreeMap::new();
        for _ in 0..n_entities {
            let name = cur.read_str()?;
            let values = cur.read_f64_vec()?;
            let bias = cur.read_opt_f64()?;
            let lstval = cur.read_opt_f64()?;
            let newval = cur.read_opt_f64()?;
            let default_sp = cur.read_opt_f64()?;
            let reference_start = match cur.read_u8()? {
                0 => None,
                1 => Some([cur.read_f64()?, cur.read_f64()?, cur.read_f64()?]),
                other => {
                    return Err(StateError::Format(format!(
                        "invalid option tag {other} for reference_start"
                    )))
                }
            };
            entities.insert(
                name,
                EntityState {
                    values,
                    bias,
                    lstval,
                    newval,
                    default_sp,
                    reference_start,
                },
            );
        }

        let collocation_nodes = cur.read_f64_map()?;
        let collocation_derivatives = cur.read_f64_map()?;

        let n_windows = cur.read_usize()?;
        let mut measurement_windows = BTreeMap::new();
        for _ in 0..n_windows {
            let name = cur.read_str()?;
            let measurements = cur.read_f64_vec()?;
            let prior = cur.read_f64_vec()?;
            let solution = cur.read_f64_vec()?;
            measurement_windows.insert(
                name,
                MeasurementWindowState {
                    measurements,
                    prior,
                    solution,
                },
            );
        }

        let solver_warm_start = match cur.read_u8()? {
            0 => None,
            1 => Some(SolverWarmStart {
                n_vars: cur.read_usize()?,
                n_cons: cur.read_usize()?,
                mu: cur.read_f64()?,
                x: cur.read_f64_vec()?,
                lambda: cur.read_f64_vec()?,
                z_lower: cur.read_f64_vec()?,
                z_upper: cur.read_f64_vec()?,
            }),
            other => {
                return Err(StateError::Format(format!(
                    "invalid option tag {other} for solver_warm_start"
                )))
            }
        };

        if cur.remaining() != 0 {
            return Err(StateError::Format(format!(
                "unconsumed bytes ({}) in binary state payload",
                cur.remaining()
            )));
        }

        Ok(Self {
            schema_version: version,
            model_name,
            imode,
            nodes,
            cycle_count,
            time,
            collocation_time,
            entities,
            collocation_nodes,
            collocation_derivatives,
            measurement_windows,
            solver_warm_start,
        })
    }

    /// Encode to pretty-printed human-readable JSON (requires feature `serde`).
    #[cfg(feature = "serde")]
    pub fn to_json(&self) -> Result<String, StateError> {
        let mut copy = self.clone();
        copy.schema_version = STATE_SCHEMA_VERSION;
        serde_json::to_string_pretty(&copy)
            .map_err(|e| StateError::Format(format!("JSON encode failed: {e}")))
    }

    /// Decode from JSON (requires feature `serde`).
    #[cfg(feature = "serde")]
    pub fn from_json(text: &str) -> Result<Self, StateError> {
        let st: Self = serde_json::from_str(text)
            .map_err(|e| StateError::Format(format!("JSON decode failed: {e}")))?;
        if st.schema_version != STATE_SCHEMA_VERSION {
            return Err(StateError::UnsupportedVersion(st.schema_version));
        }
        Ok(st)
    }

    /// Encode into `bytes` using the requested [`StateFormat`].
    pub fn encode(&self, format: StateFormat) -> Result<Vec<u8>, StateError> {
        match format {
            StateFormat::Binary => Ok(self.to_binary()),
            #[cfg(feature = "serde")]
            StateFormat::Json => Ok(self.to_json()?.into_bytes()),
            #[cfg(not(feature = "serde"))]
            StateFormat::Json => Err(StateError::Format(
                "JSON state format requires the 'serde' crate feature".into(),
            )),
        }
    }

    /// Decode from raw bytes, automatically detecting binary (`GKST` magic) vs. JSON.
    pub fn decode_auto(bytes: &[u8]) -> Result<Self, StateError> {
        if bytes.starts_with(&BINARY_MAGIC) {
            Self::from_binary(bytes)
        } else {
            #[cfg(feature = "serde")]
            {
                let text = std::str::from_utf8(bytes)
                    .map_err(|e| StateError::Format(format!("invalid UTF-8 JSON state: {e}")))?;
                Self::from_json(text)
            }
            #[cfg(not(feature = "serde"))]
            {
                Err(StateError::Format(
                    "unrecognized binary header (JSON state format requires the 'serde' feature)"
                        .into(),
                ))
            }
        }
    }

    /// Atomically save state to `path`. Format defaults to [`StateFormat::from_path`].
    pub fn save(&self, path: &Path, format: Option<StateFormat>) -> Result<(), StateError> {
        let fmt = format.unwrap_or_else(|| StateFormat::from_path(path));
        let data = self.encode(fmt)?;
        atomic_write(path, &data)?;
        Ok(())
    }

    /// Load state from `path`, automatically detecting binary vs. JSON format.
    pub fn load(path: &Path) -> Result<Self, StateError> {
        let bytes = fs::read(path)?;
        Self::decode_auto(&bytes)
    }
}

/// Write `data` to a sibling temp file in `path`'s parent directory, flush, and rename over `path`.
fn atomic_write(path: &Path, data: &[u8]) -> std::io::Result<()> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !parent.exists() {
        fs::create_dir_all(parent)?;
    }
    let stem = path.file_name().and_then(|n| n.to_str()).unwrap_or("state");
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{stem}.tmp.{}.{seq}", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

// ---- FNV-1a 64-bit checksum ----------------------------------------------------------------

fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

// ---- Binary wire primitives ----------------------------------------------------------------

fn write_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_opt_f64(out: &mut Vec<u8>, v: Option<f64>) {
    match v {
        None => out.push(0),
        Some(x) => {
            out.push(1);
            write_f64(out, x);
        }
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    write_u64(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

fn write_f64_slice(out: &mut Vec<u8>, xs: &[f64]) {
    write_u64(out, xs.len() as u64);
    out.reserve(xs.len() * 8);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

fn write_f64_map(out: &mut Vec<u8>, map: &BTreeMap<String, Vec<f64>>) {
    write_u64(out, map.len() as u64);
    for (k, v) in map {
        write_str(out, k);
        write_f64_slice(out, v);
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], StateError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| StateError::Format("integer overflow reading binary state".into()))?;
        if end > self.buf.len() {
            return Err(StateError::Format("unexpected EOF in binary state".into()));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, StateError> {
        Ok(self.take(1)?[0])
    }

    fn read_u64(&mut self) -> Result<u64, StateError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b.try_into().expect("8 bytes")))
    }

    fn read_usize(&mut self) -> Result<usize, StateError> {
        let v = self.read_u64()?;
        usize::try_from(v)
            .map_err(|_| StateError::Format(format!("length {v} exceeds platform usize")))
    }

    fn read_i64(&mut self) -> Result<i64, StateError> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes(b.try_into().expect("8 bytes")))
    }

    fn read_f64(&mut self) -> Result<f64, StateError> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes(b.try_into().expect("8 bytes")))
    }

    fn read_opt_f64(&mut self) -> Result<Option<f64>, StateError> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_f64()?)),
            other => Err(StateError::Format(format!(
                "invalid option tag {other} for Option<f64>"
            ))),
        }
    }

    fn read_str(&mut self) -> Result<String, StateError> {
        let len = self.read_usize()?;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|e| StateError::Format(format!("invalid UTF-8 string in binary state: {e}")))
    }

    fn read_f64_vec(&mut self) -> Result<Vec<f64>, StateError> {
        let len = self.read_usize()?;
        let byte_len = len
            .checked_mul(8)
            .ok_or_else(|| StateError::Format("f64 array size overflow".into()))?;
        let raw = self.take(byte_len)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(8) {
            out.push(f64::from_le_bytes(chunk.try_into().expect("8 bytes")));
        }
        Ok(out)
    }

    fn read_f64_map(&mut self) -> Result<BTreeMap<String, Vec<f64>>, StateError> {
        let len = self.read_usize()?;
        let mut out = BTreeMap::new();
        for _ in 0..len {
            let k = self.read_str()?;
            let v = self.read_f64_vec()?;
            out.insert(k, v);
        }
        Ok(out)
    }
}

// ---- NaN-preserving serde helpers for JSON -------------------------------------------------

#[cfg(feature = "serde")]
mod vec_f64_json {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(vals: &[f64], s: S) -> Result<S::Ok, S::Error> {
        let wrapped: Vec<Option<f64>> = vals
            .iter()
            .map(|&v| if v.is_finite() { Some(v) } else { None })
            .collect();
        wrapped.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        let wrapped: Vec<Option<f64>> = Vec::deserialize(d)?;
        Ok(wrapped.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect())
    }
}

#[cfg(feature = "serde")]
mod map_vec_f64_json {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<String, Vec<f64>>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let wrapped: BTreeMap<&String, Vec<Option<f64>>> = map
            .iter()
            .map(|(k, vals)| {
                (
                    k,
                    vals.iter()
                        .map(|&v| if v.is_finite() { Some(v) } else { None })
                        .collect(),
                )
            })
            .collect();
        wrapped.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<BTreeMap<String, Vec<f64>>, D::Error> {
        let wrapped: BTreeMap<String, Vec<Option<f64>>> = BTreeMap::deserialize(d)?;
        Ok(wrapped
            .into_iter()
            .map(|(k, vals)| (k, vals.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect()))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_state() -> CycleState {
        let mut entities = BTreeMap::new();
        entities.insert(
            "y".into(),
            EntityState {
                values: vec![1.0, 1.5, 2.0],
                bias: Some(0.25),
                lstval: Some(1.0),
                newval: None,
                default_sp: Some(0.0),
                reference_start: Some([1.2, 1.4, 0.8]),
            },
        );
        let mut collocation_nodes = BTreeMap::new();
        collocation_nodes.insert("y".into(), vec![1.0, 1.25, 1.5, 1.75, 2.0]);
        let mut collocation_derivatives = BTreeMap::new();
        collocation_derivatives.insert("y".into(), vec![0.5, 0.5, 0.5, 0.5]);
        let mut measurement_windows = BTreeMap::new();
        measurement_windows.insert(
            "y".into(),
            MeasurementWindowState {
                measurements: vec![f64::NAN, 1.2, f64::NAN, 1.8, 2.1],
                prior: vec![f64::NAN, 1.1, f64::NAN, 1.7, 2.0],
                solution: vec![1.0, 1.25, 1.5, 1.75, 2.0],
            },
        );
        CycleState {
            schema_version: STATE_SCHEMA_VERSION,
            model_name: "reactor_mpc".into(),
            imode: 6,
            nodes: 3,
            cycle_count: 7,
            time: vec![0.0, 1.0, 2.0],
            collocation_time: vec![0.0, 0.5, 1.0, 1.5, 2.0],
            entities,
            collocation_nodes,
            collocation_derivatives,
            measurement_windows,
            solver_warm_start: Some(SolverWarmStart {
                n_vars: 9,
                n_cons: 8,
                mu: 1e-6,
                x: vec![1.0; 9],
                lambda: vec![0.1; 8],
                z_lower: vec![0.0; 9],
                z_upper: vec![0.0; 9],
            }),
        }
    }

    fn assert_nan_eq(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            if x.is_nan() {
                assert!(y.is_nan());
            } else {
                assert_eq!(x, y);
            }
        }
    }

    #[test]
    fn binary_round_trip_preserves_all_fields_and_nans() {
        let st = sample_state();
        let bytes = st.to_binary();
        let decoded = CycleState::decode_auto(&bytes).unwrap();
        assert_eq!(decoded.model_name, st.model_name);
        assert_eq!(decoded.imode, st.imode);
        assert_eq!(decoded.nodes, st.nodes);
        assert_eq!(decoded.cycle_count, st.cycle_count);
        assert_eq!(decoded.time, st.time);
        assert_eq!(decoded.entities, st.entities);
        assert_eq!(decoded.collocation_nodes, st.collocation_nodes);
        assert_eq!(decoded.collocation_derivatives, st.collocation_derivatives);
        assert_eq!(decoded.solver_warm_start, st.solver_warm_start);
        assert_nan_eq(
            &decoded.measurement_windows["y"].measurements,
            &st.measurement_windows["y"].measurements,
        );
        assert_nan_eq(
            &decoded.measurement_windows["y"].prior,
            &st.measurement_windows["y"].prior,
        );
    }

    #[test]
    fn corrupted_binary_checksum_is_rejected() {
        let st = sample_state();
        let mut bytes = st.to_binary();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        let err = CycleState::from_binary(&bytes).unwrap_err();
        assert!(err.to_string().contains("checksum mismatch"), "{err}");
    }

    #[cfg(feature = "serde")]
    #[test]
    fn json_round_trip_preserves_nans_and_auto_detects() {
        let st = sample_state();
        let json = st.to_json().unwrap();
        let decoded = CycleState::decode_auto(json.as_bytes()).unwrap();
        assert_eq!(decoded.entities, st.entities);
        assert_eq!(decoded.solver_warm_start, st.solver_warm_start);
        assert_nan_eq(
            &decoded.measurement_windows["y"].measurements,
            &st.measurement_windows["y"].measurements,
        );
        // Binary is significantly more compact than pretty JSON.
        assert!(st.to_binary().len() < json.len());
    }
}
