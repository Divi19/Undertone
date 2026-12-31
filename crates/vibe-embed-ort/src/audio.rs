//! Hardened `ffmpeg` audio decoder, middle-30s clip slicer, and exact 10s windowing
//! matching `Divi19/vibe-embed`.

use crate::{EmbedError, Result};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tempfile::NamedTempFile;

pub const AUDIO_SAMPLE_RATE: usize = 32_000;
pub const WINDOW_SEC: f32 = 10.0;
pub const WINDOW_MIN_TAIL_SEC: f32 = 2.0;
pub const CLIP_MIN_SEC: f32 = 5.0;
pub const CLIP_MAX_SEC: f32 = 30.0;
pub const MAX_DECODE_SEC: u32 = 600;
pub const MAX_UPLOAD_BYTES: usize = 25 * 1024 * 1024;
pub const FFMPEG_TIMEOUT_SEC: u64 = 60;
pub const SAFE_FORMAT_WHITELIST: &str = "mp3,flac,ogg,wav,mov,matroska,aac,aiff,asf,wv,ape";

/// Decodes uploaded audio bytes into 32 kHz mono `f32` samples using hardened `ffmpeg`.
///
/// - Enforces 25 MB upload cap, `-vn`, `-t 600`, strict `-format_whitelist` (blocking
///   `hls`, `dash`, `concat`, `http`, `https`), and a 60-second kill timeout.
/// - Streams via `stdin` (`-protocol_whitelist pipe`) first; falls back to an auto-deleted
///   RAII `NamedTempFile` (`-protocol_whitelist file`) for `.mp4`/`.m4a` containers whose
///   `moov` atom sits at the end of the file.
pub fn decode_audio_bytes(raw_bytes: &[u8], timeout_sec: u64) -> Result<Vec<f32>> {
    if raw_bytes.is_empty() {
        return Err(EmbedError::AudioDecode("empty audio upload".into()));
    }
    if raw_bytes.len() > MAX_UPLOAD_BYTES {
        return Err(EmbedError::InvalidClip(format!(
            "audio upload exceeds {} MB cap",
            MAX_UPLOAD_BYTES / (1024 * 1024)
        )));
    }
    decode_audio_bytes_unbounded(raw_bytes, timeout_sec)
}

/// Decodes full-song audio bytes fetched from a trusted local media server (Tier 3 stream)
/// without the 25 MB clip-upload cap, using the same hardened `ffmpeg` format whitelist.
pub fn decode_audio_bytes_full(raw_bytes: &[u8], timeout_sec: u64) -> Result<Vec<f32>> {
    if raw_bytes.is_empty() {
        return Err(EmbedError::AudioDecode("empty remote audio stream".into()));
    }
    decode_audio_bytes_unbounded(raw_bytes, timeout_sec)
}

fn decode_audio_bytes_unbounded(raw_bytes: &[u8], timeout_sec: u64) -> Result<Vec<f32>> {
    match run_ffmpeg_pipe(raw_bytes, timeout_sec) {
        Ok(samples) => Ok(samples),
        Err(_) => {
            let mut tmp = NamedTempFile::new()?;
            tmp.write_all(raw_bytes)?;
            tmp.flush()?;
            run_ffmpeg_file(tmp.path(), timeout_sec)
        }
    }
}

/// Decodes a local audio file into 32 kHz mono `f32` samples using hardened `ffmpeg`.
pub fn decode_audio_file(path: &Path, timeout_sec: u64) -> Result<Vec<f32>> {
    if !path.is_file() {
        return Err(EmbedError::AudioDecode(format!(
            "audio file not found: {}",
            path.display()
        )));
    }
    run_ffmpeg_file(path, timeout_sec)
}

fn run_ffmpeg_pipe(raw_bytes: &[u8], timeout_sec: u64) -> Result<Vec<f32>> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "pipe",
            "-format_whitelist",
            SAFE_FORMAT_WHITELIST,
            "-i",
            "pipe:0",
            "-vn",
            "-t",
            &MAX_DECODE_SEC.to_string(),
            "-ac",
            "1",
            "-ar",
            &AUDIO_SAMPLE_RATE.to_string(),
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| EmbedError::AudioDecode(format!("failed to spawn ffmpeg: {e}")))?;

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| EmbedError::AudioDecode("failed to open ffmpeg stdin".into()))?;
    let payload = raw_bytes.to_vec();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&payload);
    });

    let res = collect_ffmpeg_output(child, timeout_sec);
    let _ = writer.join();
    res
}

fn run_ffmpeg_file(path: &Path, timeout_sec: u64) -> Result<Vec<f32>> {
    let path_str = path.to_string_lossy();
    let child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            SAFE_FORMAT_WHITELIST,
            "-i",
            path_str.as_ref(),
            "-vn",
            "-t",
            &MAX_DECODE_SEC.to_string(),
            "-ac",
            "1",
            "-ar",
            &AUDIO_SAMPLE_RATE.to_string(),
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| EmbedError::AudioDecode(format!("failed to spawn ffmpeg: {e}")))?;

    collect_ffmpeg_output(child, timeout_sec)
}

fn collect_ffmpeg_output(mut child: std::process::Child, timeout_sec: u64) -> Result<Vec<f32>> {
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| EmbedError::AudioDecode("failed to open ffmpeg stdout".into()))?;
    let mut stderr = child
        .stderr
        .take()
        .ok_or_else(|| EmbedError::AudioDecode("failed to open ffmpeg stderr".into()))?;

    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout.read_to_end(&mut buf);
        buf
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.read_to_end(&mut buf);
        buf
    });

    let deadline = Instant::now() + Duration::from_secs(timeout_sec.max(1));
    let status = loop {
        match child.try_wait()? {
            Some(status) => break status,
            None => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(EmbedError::AudioDecode(format!(
                        "ffmpeg decode timed out after {timeout_sec}s"
                    )));
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    };

    let out_bytes = out_handle.join().unwrap_or_default();
    let err_bytes = err_handle.join().unwrap_or_default();

    if !status.success() || out_bytes.is_empty() {
        let msg = String::from_utf8_lossy(&err_bytes).trim().to_string();
        return Err(EmbedError::AudioDecode(if msg.is_empty() {
            format!("ffmpeg exited with status {status}")
        } else {
            msg
        }));
    }

    let (chunks, _) = out_bytes.as_chunks::<4>();
    let samples: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
    Ok(samples)
}

/// Validates minimum clip length (`>= 5s`) and slices the **middle 30 seconds** if longer
/// than 30 s (so full-song uploads embed the core of the song rather than the intro).
pub fn slice_middle_clip(waveform: &[f32], sample_rate: usize) -> Result<Vec<f32>> {
    let min_samples = (CLIP_MIN_SEC * sample_rate as f32).round() as usize;
    let max_samples = (CLIP_MAX_SEC * sample_rate as f32).round() as usize;
    if waveform.len() < min_samples {
        return Err(EmbedError::InvalidClip(format!(
            "clip is too short ({:.1}s); minimum is {:.0}s (10-30s recommended)",
            waveform.len() as f32 / sample_rate as f32,
            CLIP_MIN_SEC
        )));
    }
    if waveform.len() <= max_samples {
        return Ok(waveform.to_vec());
    }
    let start = (waveform.len() - max_samples) / 2;
    Ok(waveform[start..start + max_samples].to_vec())
}

/// Splits a 32 kHz mono waveform into non-overlapping 10-second windows (`320,000` samples),
/// keeping a shorter trailing window at its actual length iff it is at least 2 seconds long
/// (or if it is the only window), matching `Divi19/vibe-embed`'s exact reference `vibemodel.py`.
pub fn split_windows(waveform: &[f32], sample_rate: usize) -> Vec<Vec<f32>> {
    let win_len = (WINDOW_SEC * sample_rate as f32).round() as usize;
    let min_tail = (WINDOW_MIN_TAIL_SEC * sample_rate as f32).round() as usize;
    if waveform.is_empty() {
        return Vec::new();
    }
    if waveform.len() <= win_len {
        return vec![waveform.to_vec()];
    }

    let mut windows = Vec::new();
    let mut pos = 0;
    while pos + win_len <= waveform.len() {
        windows.push(waveform[pos..pos + win_len].to_vec());
        pos += win_len;
    }
    let rem = waveform.len() - pos;
    if rem >= min_tail {
        windows.push(waveform[pos..].to_vec());
    }
    windows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pcm_wav_bytes(duration_sec: usize, sample_rate: u32) -> Vec<u8> {
        let num_samples = duration_sec * sample_rate as usize;
        let data_bytes = (num_samples * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1_u16.to_le_bytes()); // mono
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..num_samples {
            let t = i as f32 / sample_rate as f32;
            let s = (2.0 * std::f32::consts::PI * 440.0 * t).sin();
            wav.extend_from_slice(&((s * 16000.0) as i16).to_le_bytes());
        }
        wav
    }

    #[test]
    fn decodes_wav_via_hardened_ffmpeg_pipe_and_slices_middle() {
        let wav_bytes = make_pcm_wav_bytes(6, 16_000);
        let decoded = decode_audio_bytes(&wav_bytes, 30).unwrap();
        // 6s resampled to 32 kHz ~= 192,000 samples
        assert!((decoded.len() as i64 - 192_000).abs() < 2_000);

        let clipped = slice_middle_clip(&decoded, AUDIO_SAMPLE_RATE).unwrap();
        assert_eq!(clipped.len(), decoded.len());

        let wins = split_windows(&clipped, AUDIO_SAMPLE_RATE);
        assert_eq!(wins.len(), 1);
        assert_eq!(wins[0].len(), clipped.len());
    }

    #[test]
    fn rejects_hls_playlist_payload_under_whitelist() {
        let hls = b"#EXTM3U\n#EXT-X-VERSION:3\n#EXTINF:10.0,\nfile:///etc/passwd\n#EXT-X-ENDLIST\n";
        let res = decode_audio_bytes(hls, 15);
        assert!(res.is_err());
    }

    #[test]
    fn middle_clip_slices_center_30s_and_rejects_short() {
        let sr = AUDIO_SAMPLE_RATE;
        assert!(slice_middle_clip(&vec![0.0; 4 * sr], sr).is_err());

        let mut wav = vec![0.0_f32; 45 * sr];
        for s in &mut wav[10 * sr..35 * sr] {
            *s = 1.0;
        }
        let mid = slice_middle_clip(&wav, sr).unwrap();
        assert_eq!(mid.len(), 30 * sr);
        let mean: f32 = mid.iter().sum::<f32>() / mid.len() as f32;
        assert!(mean > 0.7);
    }
}
