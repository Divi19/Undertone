//! Pure Apache-2.0 Extism host-service bindings for Navidrome's `extism:host/user` ABI.
//!
//! Navidrome disables Extism's built-in HTTP in favor of its own netguarded `http_send`
//! host function, and exposes `config`, `users`, `library`, `scrobbleretriever`,
//! `subsonicapi`, and `scheduler` over JSON-serialized Extism memory blocks.

#![cfg(target_arch = "wasm32")]

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use extism_pdk::{Error, Memory};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

unsafe fn host_call<Req: Serialize, Resp: DeserializeOwned>(
    f: unsafe extern "C" fn(u64) -> u64,
    req: &Req,
) -> Result<Resp, Error> {
    let bytes = serde_json::to_vec(req)?;
    let input = Memory::from_bytes(&bytes)?;
    let output_off = unsafe { f(input.offset()) };
    input.free();
    let mem = Memory::find(output_off)
        .ok_or_else(|| Error::msg("Navidrome host function returned empty memory"))?;
    let out_bytes = mem.to_vec();
    mem.free();
    Ok(serde_json::from_slice(&out_bytes)?)
}

#[link(wasm_import_module = "extism:host/user")]
unsafe extern "C" {
    fn config_get(input: u64) -> u64;
    fn http_send(input: u64) -> u64;
    fn users_getusers(input: u64) -> u64;
    fn library_getalllibraries(input: u64) -> u64;
    fn scrobbleretriever_getscrobbles(input: u64) -> u64;
    fn subsonicapi_call(input: u64) -> u64;
    fn scheduler_scheduleonetime(input: u64) -> u64;
    fn scheduler_schedulerecurring(input: u64) -> u64;
    fn task_createqueue(input: u64) -> u64;
    fn task_enqueue(input: u64) -> u64;
}

// --- config ---

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ConfigGetReq<'a> {
    key: &'a str,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ConfigGetResp {
    #[serde(default)]
    value: String,
    #[serde(default)]
    exists: bool,
}

pub fn config_get_str(key: &str) -> Option<String> {
    let resp: ConfigGetResp = unsafe { host_call(config_get, &ConfigGetReq { key }) }.ok()?;
    if resp.exists && !resp.value.is_empty() {
        Some(resp.value)
    } else {
        None
    }
}

// --- http ---

mod base64_bytes {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S>(bytes: &Vec<u8>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&BASE64.encode(bytes))
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        if s.is_empty() {
            return Ok(Vec::new());
        }
        BASE64.decode(&s).map_err(serde::de::Error::custom)
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HostHttpRequest {
    pub method: String,
    pub url: String,
    pub headers: HashMap<String, String>,
    pub no_follow_redirects: bool,
    #[serde(with = "base64_bytes")]
    pub body: Vec<u8>,
    pub timeout_ms: i32,
}

#[allow(dead_code)]
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HostHttpResponse {
    pub status_code: i32,
    #[serde(default)]
    pub headers: HashMap<String, String>,
    #[serde(default, with = "base64_bytes")]
    pub body: Vec<u8>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct HttpSendReq {
    request: HostHttpRequest,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct HttpSendResp {
    #[serde(default)]
    result: Option<HostHttpResponse>,
    #[serde(default)]
    error: Option<String>,
}

pub fn http_request(
    method: &str,
    url: &str,
    headers: HashMap<String, String>,
    body: Vec<u8>,
    timeout_ms: i32,
) -> Result<HostHttpResponse, Error> {
    let req = HttpSendReq {
        request: HostHttpRequest {
            method: method.to_string(),
            url: url.to_string(),
            headers,
            no_follow_redirects: false,
            body,
            timeout_ms,
        },
    };
    let resp: HttpSendResp = unsafe { host_call(http_send, &req) }?;
    if let Some(err) = resp.error {
        return Err(Error::msg(err));
    }
    resp.result
        .ok_or_else(|| Error::msg("http_send returned empty result"))
}

// --- users ---

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NavidromeUser {
    pub user_name: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub is_admin: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct UsersGetResp {
    #[serde(default)]
    result: Vec<NavidromeUser>,
    #[serde(default)]
    error: Option<String>,
}

pub fn get_users() -> Result<Vec<NavidromeUser>, Error> {
    let resp: UsersGetResp = unsafe { host_call(users_getusers, &serde_json::json!({})) }?;
    if let Some(err) = resp.error {
        return Err(Error::msg(err));
    }
    Ok(resp.result)
}

// --- library ---

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NavidromeLibrary {
    pub id: i32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub path: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LibrariesResp {
    #[serde(default)]
    result: Vec<NavidromeLibrary>,
    #[serde(default)]
    error: Option<String>,
}

pub fn get_all_libraries() -> Result<Vec<NavidromeLibrary>, Error> {
    let resp: LibrariesResp =
        unsafe { host_call(library_getalllibraries, &serde_json::json!({})) }?;
    if let Some(err) = resp.error {
        return Err(Error::msg(err));
    }
    Ok(resp.result)
}

// --- scrobbleretriever ---

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ScrobbleOptions {
    descending: bool,
    max_items: i32,
    offset: i32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GetScrobblesReq<'a> {
    username: &'a str,
    options: ScrobbleOptions,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScrobbleRef {
    #[serde(default)]
    pub id: i64,
    pub media_file_id: String,
    pub submission_time: i64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GetScrobblesResp {
    #[serde(default)]
    scrobbles: Vec<ScrobbleRef>,
    #[serde(default)]
    error: Option<String>,
}

pub fn get_scrobbles(
    username: &str,
    max_items: i32,
    offset: i32,
) -> Result<Vec<ScrobbleRef>, Error> {
    let req = GetScrobblesReq {
        username,
        options: ScrobbleOptions {
            descending: true,
            max_items,
            offset,
        },
    };
    let resp: GetScrobblesResp = unsafe { host_call(scrobbleretriever_getscrobbles, &req) }?;
    if let Some(err) = resp.error {
        return Err(Error::msg(err));
    }
    Ok(resp.scrobbles)
}

// --- subsonicapi ---

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SubsonicCallReq<'a> {
    uri: &'a str,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SubsonicCallResp {
    #[serde(default)]
    response_json: String,
    #[serde(default)]
    error: Option<String>,
}

pub fn subsonic_call(uri: &str) -> Result<String, Error> {
    let resp: SubsonicCallResp = unsafe { host_call(subsonicapi_call, &SubsonicCallReq { uri }) }?;
    if let Some(err) = resp.error {
        return Err(Error::msg(err));
    }
    Ok(resp.response_json)
}

// --- scheduler ---

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ScheduleOneTimeReq<'a> {
    delay_seconds: i32,
    payload: &'a str,
    schedule_id: &'a str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ScheduleRecurringReq<'a> {
    cron_expression: &'a str,
    payload: &'a str,
    schedule_id: &'a str,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ScheduleResp {
    #[serde(default)]
    new_schedule_id: String,
    #[serde(default)]
    error: Option<String>,
}

pub fn schedule_one_time(
    delay_seconds: i32,
    payload: &str,
    schedule_id: &str,
) -> Result<String, Error> {
    let resp: ScheduleResp = unsafe {
        host_call(
            scheduler_scheduleonetime,
            &ScheduleOneTimeReq {
                delay_seconds,
                payload,
                schedule_id,
            },
        )
    }?;
    if let Some(err) = resp.error {
        return Err(Error::msg(err));
    }
    Ok(resp.new_schedule_id)
}

pub fn schedule_recurring(
    cron_expression: &str,
    payload: &str,
    schedule_id: &str,
) -> Result<String, Error> {
    let resp: ScheduleResp = unsafe {
        host_call(
            scheduler_schedulerecurring,
            &ScheduleRecurringReq {
                cron_expression,
                payload,
                schedule_id,
            },
        )
    }?;
    if let Some(err) = resp.error {
        return Err(Error::msg(err));
    }
    Ok(resp.new_schedule_id)
}

// --- taskqueue ---

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QueueConfig {
    pub concurrency: i32,
    pub max_retries: i32,
    pub backoff_ms: i64,
    pub delay_ms: i64,
    pub retention_ms: i64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TaskCreateQueueReq<'a> {
    name: &'a str,
    config: QueueConfig,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TaskCreateQueueResp {
    #[serde(default)]
    error: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TaskEnqueueReq<'a> {
    queue_name: &'a str,
    #[serde(with = "base64_bytes")]
    payload: Vec<u8>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TaskEnqueueResp {
    #[serde(default)]
    result: String,
    #[serde(default)]
    error: Option<String>,
}

pub fn task_create_queue(name: &str, config: QueueConfig) -> Result<(), Error> {
    let resp: TaskCreateQueueResp =
        unsafe { host_call(task_createqueue, &TaskCreateQueueReq { name, config }) }?;
    if let Some(err) = resp.error {
        return Err(Error::msg(err));
    }
    Ok(())
}

pub fn task_enqueue_bytes(queue_name: &str, payload: Vec<u8>) -> Result<String, Error> {
    let resp: TaskEnqueueResp = unsafe {
        host_call(
            task_enqueue,
            &TaskEnqueueReq {
                queue_name,
                payload,
            },
        )
    }?;
    if let Some(err) = resp.error {
        return Err(Error::msg(err));
    }
    Ok(resp.result)
}
