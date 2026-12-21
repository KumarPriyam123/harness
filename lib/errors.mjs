import { stripVTControlCharacters } from 'node:util';

// Classify failures so the harness can tell "this participant cannot continue today" apart from one bad turn.
//
//   auth         not signed in, or blocked by an account or organization policy. Retrying will not help.
//   quota        a usage, rate or credit limit. Retrying later may help.
//   config       the CLI wants an approval or setting that a non-interactive call cannot give.
//   transient    a network or server error that a single retry may fix.
//   timeout      the per-call time limit ran out.
//   interrupted  the user cancelled the run.
//   format       the reply never matched the required JSON shape.
//   other        anything else.
// The order matters: a local disk problem is never an account quota, and a server error that mentions an
// authentication service is a server error. A participant is only left out of a run on clear evidence.
const rules = [
  ['interrupted', /^Run interrupted/],
  // A failed web fetch inside a turn says nothing about the participant's own account.
  ['other', /disk quota|EDQUOT|ENOSPC|no space left|\bweb[ _-]?fetch\b/i],
  // An explicit status decides first: 429 is a limit, a 5xx is the server ("HTTP 503 ...: quota check failed").
  ['quota', /\b429\b|too many requests/i],
  ['transient', /\b(status|http|error|code)\W{0,3}(500|502|503|504|529)\b|\((500|502|503|504|529)\b|\b(500|502|503|504|529)\W{0,3}(internal|bad gateway|service unavailable|gateway timeout|overloaded)/i],
  ['quota', /usage limit|rate[ _-]?limit|quota|resource[ _-]?exhausted|insufficient (credits|balance|quota)|credit balance|out of credits/i],
  ['transient', /overloaded|internal server error|service unavailable|bad gateway|gateway timeout|ECONNRESET|ECONNREFUSED|EAI_AGAIN|socket hang up|stream (disconnected|error)|network error|connection (reset|closed|error)/i],
  // Bare "401", "403", "unauthorized" or "forbidden" can come from a web page a participant fetched, so they need a
  // provider's own wording: Codex's "unexpected status 401", Claude's "authentication_error", an expired token.
  ['auth', /organization has disabled|not allowed for (this |your )?organi[sz]ation|oauth_not_allowed|not (logged|signed) in|please (log|sign) ?in|(log|sign)(ging)? in again|login required|run `?(codex|claude|gemini) login|authentication (failed|required|error)|authentication_error|failed to authenticate|not authenticated|unauthenticated|unexpected status 401|token[ _]?(has )?expired|missing bearer|invalid[ _]api[ _]key|incorrect api key|permission_error|auth method/i],
  ['config', /configured to ask a human for approval|approval requests?|approvals?_reviewer|requires? approval/i],
  ['timeout', /timed out/i],
];

export function classify(message) {
  const text = String(message ?? '');
  return rules.find(([, pattern]) => pattern.test(text))?.[0] ?? 'other';
}

// The kind recorded on the error wins; otherwise read it from the message.
export function kindOf(error) {
  return error?.kind ?? classify(error?.message);
}

// A participant with one of these errors is left out of the rest of the run.
export function unavailable(kind) {
  return kind === 'auth' || kind === 'quota' || kind === 'config';
}

export function describe(kind) {
  return {
    auth: 'is not signed in or is blocked by an account or organization policy',
    quota: 'hit a usage or rate limit',
    config: 'needs an approval or setting that a non-interactive call cannot give',
    transient: 'hit a network or server error',
    timeout: 'ran out of time',
    interrupted: 'was interrupted',
    format: 'did not return a valid reply',
  }[kind] ?? 'failed';
}

// "… try again at 4:56 AM." -> "try again at 4:56 AM"
export function retryHint(message) {
  return String(message ?? '').match(/try again (?:at|in|after) [^.\n"]{1,60}/i)?.[0].trim();
}

// One readable sentence from an error message, for the console and the report. The transcript keeps the full
// message; here the "CLI exited 1." prefix is dropped because the provider's own words say more.
export function firstLine(message, max = 400) {
  const line = (String(message ?? '').replace(/^CLI exited -?\d+\.\s+(?=\S)/, '').split(/\r?\n/).find(text => text.trim()) ?? '');
  return line.length > max ? line.slice(0, max - 1) + '…' : line.trim();
}

// The provider's own explanation of a failed call. Claude Code prints one JSON envelope on stdout, Gemini CLI a
// pretty-printed one on stderr, Codex and Antigravity CLI JSONL events on stdout. Falls back to the end of stderr, then of stdout.
function envelopeMessage(text) {
  const candidates = [text, text.slice(text.indexOf('{'), text.lastIndexOf('}') + 1)];
  for (const candidate of candidates) {
    let envelope;
    try { envelope = JSON.parse(candidate); } catch { continue; }
    if (!envelope || typeof envelope !== 'object') continue;
    const message = envelope.error?.message ?? (typeof envelope.error === 'string' ? envelope.error : undefined) ??
      (envelope.is_error ? envelope.result : undefined);
    const code = [envelope.api_error_status, envelope.api_error_code ?? envelope.error?.code].filter(Boolean).join(' ');
    if (message) return String(message).trim() + (code ? ' (' + code + ')' : '');
  }
}
function eventMessage(text) {
  for (const line of text.split(/\r?\n/).reverse()) {
    try {
      const event = JSON.parse(line);
      // Codex: turn.failed or error events. Antigravity CLI (stream-json): a result event with an error field.
      const message = event.type === 'turn.failed' ? event.error?.message : event.type === 'error' ? event.message :
        event.event === 'result' ? event.result?.error : undefined;
      if (message) return String(message).trim();
    } catch { /* not an event line */ }
  }
}
export function failureDetail(stdout, stderr) {
  const out = stripVTControlCharacters(String(stdout ?? '')).trim();
  const err = stripVTControlCharacters(String(stderr ?? '')).trim();
  const found = envelopeMessage(out) ?? eventMessage(out) ?? envelopeMessage(err) ?? eventMessage(err);
  if (found) return found;
  const tail = text => text.split(/\r?\n/).slice(-6).join('\n').slice(-1000);
  return tail(err) || tail(out) || 'no output';
}

// A message from an older transcript, which kept the CLI's raw JSONL output, as the provider's own sentence.
export function readable(message) {
  const text = String(message ?? '');
  return /\{"type":/.test(text) ? failureDetail(text.replace(/^[\s\S]*?CLI exited -?\d+\.\s*/, ''), '') : firstLine(text);
}

export class CliError extends Error {
  constructor(message, { kind, exitCode } = {}) {
    super(message);
    this.name = 'CliError';
    this.kind = kind ?? classify(message);
    if (exitCode !== undefined) this.exitCode = exitCode;
  }
}

// Thrown by debate() when the run cannot continue. `partial` holds everything the panel produced so far.
export class Stopped extends Error {
  constructor(message, { kind, phase, round, agent, detail, partial } = {}) {
    super(message);
    this.name = 'Stopped';
    // detail: the failing participant's own error message, when there is one.
    Object.assign(this, { kind, phase, round, agent, detail: detail ?? message, partial });
  }
}
