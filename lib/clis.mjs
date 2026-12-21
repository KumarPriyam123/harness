import { spawn, spawnSync } from 'node:child_process';
import { accessSync, constants, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { stripVTControlCharacters } from 'node:util';
import { CliError, describe, failureDetail, firstLine, kindOf } from './errors.mjs';

export { failureDetail };
import { schemas } from './schemas.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const packages = { claude: '@anthropic-ai/claude-code', gemini: '@google/gemini-cli', codex: '@openai/codex' };
export const names = Object.keys(packages);
// The Gemini participant can run on Gemini CLI or on Google's Antigravity CLI (`agy`), which replaced Gemini CLI for
// personal Google accounts in June 2026. A command located for agy carries `cli: 'agy'` so calls use its flags.
const AGY = 'agy';
const win = process.platform === 'win32';
const policies = {
  web: fileURLToPath(new URL('./research-policy.toml', import.meta.url)),
  offline: fileURLToPath(new URL('./no-tools-policy.toml', import.meta.url)),
};

function npmBin(folder, name) {
  const manifest = path.join(folder, packages[name], 'package.json');
  if (!existsSync(manifest)) return;
  const { bin } = JSON.parse(readFileSync(manifest, 'utf8'));
  const target = typeof bin === 'string' ? bin : bin?.[name];
  if (!target) return;
  const file = path.resolve(path.dirname(manifest), target);
  if (existsSync(file)) return /\.exe$/i.test(file) ? [file] : [process.execPath, file];
}

function onPath(name, env) {
  for (const dir of (env.PATH || env.Path || '').split(path.delimiter).filter(Boolean).map(entry => path.resolve(entry))) {
    const executable = path.join(dir, name + (win ? '.exe' : ''));
    try {
      accessSync(executable, constants.X_OK);
      return [executable];
    } catch { /* Try the npm package or the next PATH directory. */ }
    if (win && packages[name] && existsSync(path.join(dir, name + '.cmd'))) {
      const modules = path.basename(dir) === '.bin' ? path.dirname(dir) : path.join(dir, 'node_modules');
      const entry = npmBin(modules, name);
      if (entry) return entry;
    }
  }
}

function fromSetting(variable, env) {
  const setting = env[variable];
  if (!setting) return;
  // Calls run in other working directories (the run's work folder, doctor's temporary folder), so resolve now.
  const own = path.resolve(setting);
  if (!existsSync(own)) throw new Error(variable + ' points to a missing file: ' + setting);
  return /\.[cm]?js$/i.test(own) ? [process.execPath, own] : [own];
}

// Antigravity CLI: HARNESS_AGY_BIN, then PATH, then the installers' default folders (~/.local/bin, ~/.gemini/bin).
function locateAgy(env) {
  const found = fromSetting('HARNESS_AGY_BIN', env) ?? onPath(AGY, env) ?? [path.join(os.homedir(), '.local', 'bin'), path.join(os.homedir(), '.gemini', 'bin')]
    .map(dir => path.join(dir, AGY + (win ? '.exe' : ''))).filter(file => existsSync(file)).map(file => [file])[0];
  return found && Object.assign(found, { cli: AGY });
}

// Which CLI serves the Gemini participant: HARNESS_GEMINI_CLI=agy or =gemini, or by default Gemini CLI when it is
// installed and Antigravity CLI otherwise.
export function geminiCli(env = process.env) {
  const choice = (env.HARNESS_GEMINI_CLI || '').trim().toLowerCase();
  if (choice && choice !== AGY && choice !== 'gemini') throw new Error('HARNESS_GEMINI_CLI must be agy or gemini, not ' + env.HARNESS_GEMINI_CLI + '.');
  return choice || undefined;
}

// On Windows an npm .cmd shim needs a shell. Launch its declared bin directly
// so questions, model output and paths never become shell commands.
// HARNESS_CLAUDE_BIN, HARNESS_GEMINI_BIN or HARNESS_CODEX_BIN can name the executable (or .js entry) to use.
export function locate(name, env = process.env) {
  const choice = name === 'gemini' ? geminiCli(env) : undefined;
  if (choice === AGY) {
    const agy = locateAgy(env);
    if (agy) return agy;
    throw new Error('Antigravity CLI (agy) was not found, but HARNESS_GEMINI_CLI=agy asks for it. Install it from https://antigravity.google/docs/install?tab=cli, sign in by starting agy once, or set HARNESS_AGY_BIN (see README.md).');
  }
  const own = fromSetting('HARNESS_' + name.toUpperCase() + '_BIN', env);
  // HARNESS_GEMINI_BIN may name agy itself.
  if (own) return name === 'gemini' && /^agy(\.exe)?$/i.test(path.basename(own.at(-1))) ? Object.assign(own, { cli: AGY }) : own;
  const found = npmBin(path.join(root, '.harness-tools', 'node_modules'), name) ?? onPath(name, env);
  if (found) return found;
  if (name === 'gemini' && !choice) {
    const agy = locateAgy(env);
    if (agy) return agy;
  }
  throw new Error(name + ' CLI was not found. Install ' + packages[name] + (name === 'gemini' ? ' or Antigravity CLI (agy)' : '') + ', sign in, and check it with doctor (see README.md).');
}

// The CLI behind a located command: 'agy' for Antigravity CLI, otherwise the participant's own name.
export function dialect(agent, command) {
  return command?.cli ?? agent;
}

function killTree(child) {
  if (win) spawnSync('taskkill.exe', ['/pid', String(child.pid), '/t', '/f'], { windowsHide: true, stdio: 'ignore', timeout: 10_000 });
  else {
    try { process.kill(-child.pid, 'SIGKILL'); } catch { /* Already exited. */ }
  }
  try { child.kill('SIGKILL'); } catch { /* Already exited. */ }
}

// Runs one CLI call. The promise always settles: after the CLI exits (or is killed) its output streams get
// `closeGrace` ms to finish, because a leftover descendant can hold them open indefinitely.
export function capture(command, args, input, { cwd, signal, timeout = 600_000, maxOutput = 4_000_000, env, closeGrace = 5_000 } = {}) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new CliError('Run interrupted.', { kind: 'interrupted' }));
    const child = spawn(command[0], [...command.slice(1), ...args], {
      cwd, env, windowsHide: true, detached: !win, stdio: ['pipe', 'pipe', 'pipe'],
    });
    let stdout = '', stderr = '', stopped, settled = false, exit, grace;
    function finish(code, signalName) {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      clearTimeout(grace);
      signal?.removeEventListener('abort', interrupt);
      child.stdin.destroy();
      child.stdout.destroy();
      child.stderr.destroy();
      if (stopped) {
        // If even the kill did not end the CLI, say so instead of claiming it stopped, and let this process exit.
        const survived = !exit && child.exitCode === null && child.signalCode === null;
        if (survived) child.unref();
        return reject(new CliError(stopped.reason + (survived ? ' The CLI process (' + child.pid + ') did not exit when stopped; end it in Task Manager or with kill if it is still running.' : ''), { kind: stopped.kind }));
      }
      if (code !== 0) {
        const error = new CliError((code === null ? 'CLI was stopped by ' + signalName : 'CLI exited ' + code) + '. ' + failureDetail(stdout, stderr), { exitCode: code });
        error.stdout = stdout.slice(-20000);
        return reject(error);
      }
      resolve(stdout.trim());
    }
    const afterGrace = () => {
      clearTimeout(grace);
      grace = setTimeout(() => finish(exit?.code ?? null, exit?.signalName ?? 'SIGKILL'), closeGrace);
    };
    function stop(reason, kind) {
      if (stopped || settled || !child.pid) return;
      stopped = { reason, kind };
      killTree(child);
      afterGrace(); // even if the kill did not take, the call ends
    }
    const interrupt = () => stop('Run interrupted.', 'interrupted');
    const timer = setTimeout(() => stop('CLI timed out after ' + timeout / 1000 + ' seconds.', 'timeout'), timeout);
    signal?.addEventListener('abort', interrupt, { once: true });
    child.stdout.setEncoding('utf8').on('data', chunk => {
      stdout += chunk;
      if (stdout.length > maxOutput) stop('CLI output exceeded ' + maxOutput + ' characters.', 'other');
    });
    child.stderr.setEncoding('utf8').on('data', chunk => { stderr = (stderr + chunk).slice(-8000); });
    child.on('error', error => {
      if (settled) return;
      stopped ??= { reason: 'Could not start the CLI: ' + error.message, kind: 'other' };
      finish(null, null);
    });
    child.on('exit', (code, signalName) => {
      exit = { code, signalName };
      if (!stopped) afterGrace();
    });
    child.on('close', (code, signalName) => finish(code, signalName));
    child.stdin.on('error', () => {}); // A CLI that fails early can exit before reading stdin; its exit code reports why.
    child.stdin.end(input, 'utf8');
  });
}

function sum(values) {
  return values.reduce((total, n) => total + (Number.isFinite(n) ? n : 0), 0);
}

// The final message and token usage of one call: { text, usage: { input, cached, output } }.
export function decode(name, raw) {
  if (name === AGY) return decodeAgy(raw);
  if (name === 'codex') {
    const events = raw.split(/\r?\n/).flatMap(line => {
      try { return [JSON.parse(line)]; } catch { return []; }
    });
    // The terminal event decides. Codex can report a recoverable error (for example a dropped stream it retries)
    // and still complete the turn, so an error event only counts when no turn.completed follows it.
    const terminal = events.findLast(event => event.type === 'turn.completed' || event.type === 'turn.failed');
    const failed = terminal?.type === 'turn.failed' ? terminal : terminal ? undefined : events.findLast(event => event.type === 'error');
    if (failed) throw new CliError(failed.error?.message ?? failed.message ?? 'Codex turn failed.');
    const last = events.findLast(event => event.type === 'item.completed' && event.item?.type === 'agent_message');
    if (!last?.item.text) throw new CliError('Codex returned no final message.', { kind: 'format' });
    // Each call is a fresh ephemeral session, so the session-cumulative usage of turn.completed is this call's.
    const usage = events.findLast(event => event.type === 'turn.completed')?.usage;
    return { text: last.item.text, usage: usage && { input: usage.input_tokens ?? 0, cached: usage.cached_input_tokens ?? 0, output: usage.output_tokens ?? 0 } };
  }
  // Tolerate a status line printed before the JSON result (for example "Loaded cached credentials.").
  let envelope;
  for (const candidate of [raw, raw.slice(raw.indexOf('{'), raw.lastIndexOf('}') + 1)]) {
    try {
      envelope = JSON.parse(candidate);
      break;
    } catch { /* try the next candidate */ }
  }
  if (!envelope || typeof envelope !== 'object') throw new CliError(name + ' did not print its JSON result: ' + firstLine(raw, 300), { kind: 'format' });
  if (envelope.is_error || envelope.error) throw new CliError(failureDetail(raw, ''));
  // With --json-schema, Claude Code returns the validated object in structured_output.
  const structured = name === 'claude' && envelope.structured_output && typeof envelope.structured_output === 'object';
  const reply = structured ? JSON.stringify(envelope.structured_output) : name === 'claude' ? envelope.result : envelope.response;
  if (typeof reply !== 'string' || !reply.trim()) throw new CliError(name + ' returned no final message.', { kind: 'format' });
  let usage;
  if (name === 'claude' && envelope.usage) {
    const u = envelope.usage;
    usage = { input: sum([u.input_tokens, u.cache_read_input_tokens, u.cache_creation_input_tokens]), cached: u.cache_read_input_tokens ?? 0, output: u.output_tokens ?? 0 };
  } else if (name === 'gemini' && envelope.stats?.models) {
    const models = Object.values(envelope.stats.models).map(m => m.tokens ?? {});
    usage = { input: sum(models.map(t => t.prompt)), cached: sum(models.map(t => t.cached)), output: sum(models.map(t => t.candidates)) };
  }
  return { text: reply, usage };
}

// Antigravity CLI with --output-format stream-json prints NDJSON events and ends each turn with a `result` event whose
// payload matches its --output-format json envelope: { status, response, error?, structured_output?, usage }.
// Each call is one turn of a fresh conversation, so the session-cumulative usage is this call's.
function decodeAgy(raw) {
  const events = raw.split(/\r?\n/).flatMap(line => {
    try { return [JSON.parse(line)]; } catch { return []; }
  });
  const result = events.findLast(event => event?.event === 'result')?.result;
  if (!result) throw new CliError('agy did not print its result event: ' + firstLine(raw, 300), { kind: 'format' });
  if (result.status !== 'SUCCESS') throw new CliError(String(result.error || 'Antigravity CLI run ended with status ' + result.status + '.').trim());
  const structured = result.structured_output && typeof result.structured_output === 'object';
  const reply = structured ? JSON.stringify(result.structured_output) : result.response;
  if (typeof reply !== 'string' || !reply.trim()) throw new CliError('agy returned no final message.', { kind: 'format' });
  const u = result.usage;
  return { text: reply, usage: u && { input: u.input_tokens ?? 0, cached: u.cache_read_tokens ?? 0, output: u.output_tokens ?? 0 } };
}

// One prompt in Antigravity CLI's stream-json input format. Closing stdin after it ends the session once the turn
// completes. The prompt goes over stdin rather than -p, so a long assignment never hits a command-line length limit.
export function agyInput(prompt) {
  return JSON.stringify({ event: 'user', message: { content: prompt } }) + '\n';
}

// Codex runs with --ignore-user-config, so a personal config (approval reviewers, MCP servers, profiles, hooks)
// cannot change how a research call behaves. The user's model, reasoning effort and Windows sandbox mode are
// passed on explicitly. HARNESS_CODEX_USER_CONFIG=1 loads the user's config instead.
export function codexSettings(env = process.env) {
  const isolated = env.HARNESS_CODEX_USER_CONFIG !== '1';
  let text = '';
  try {
    text = readFileSync(path.join(env.CODEX_HOME || path.join(os.homedir(), '.codex'), 'config.toml'), 'utf8');
  } catch { /* No user config. */ }
  const top = text.split(/^\s*\[/m)[0];
  const get = (section, key) => section.match(new RegExp('^\\s*' + key + '\\s*=\\s*"([^"\\n]*)"', 'm'))?.[1];
  const windows = text.match(/^\s*\[windows\]([\s\S]*?)(?=^\s*\[|$(?![\s\S]))/m)?.[1] ?? '';
  return {
    isolated,
    model: env.HARNESS_CODEX_MODEL || (isolated ? get(top, 'model') : undefined),
    effort: env.HARNESS_CODEX_EFFORT || (isolated ? get(top, 'model_reasoning_effort') : undefined),
    windowsSandbox: isolated && win ? get(windows, 'sandbox') : undefined,
  };
}

// Settings for one agy call, passed with --settings (never saved). Shell commands and file edits are denied whatever the
// user's own settings say. Their other permission rules, such as an allowed read_url, are passed on unchanged.
export function agySettings(file = path.join(os.homedir(), '.gemini', 'antigravity-cli', 'settings.json')) {
  let own = {};
  try { own = JSON.parse(readFileSync(file, 'utf8'))?.permissions ?? {}; } catch { /* no readable settings: agy's defaults */ }
  const rules = key => Array.isArray(own[key]) ? own[key] : [];
  return { agentMode: '', toolPermission: 'request-review',
    permissions: { allow: rules('allow'), ask: rules('ask'), deny: [...new Set([...rules('deny'), 'command(*)', 'write_file(*)'])] } };
}

const toml = value => JSON.stringify(value); // a JSON string is a valid TOML basic string

// schemaFile (Codex) or schema (Claude Code, inline JSON) makes the CLI itself enforce the reply's shape.
// cli: 'agy' when the Gemini participant runs on Antigravity CLI (schemaFile then names its --json-schema file).
export function commandArgs(agent, { phase, web, schemaFile, schema, cli = agent, env = process.env, codex = codexSettings(env), agy = cli === AGY ? agySettings() : undefined }) {
  const model = env['HARNESS_' + agent.toUpperCase() + '_MODEL'];
  const modelArgs = model ? ['--model', model] : [];
  if (cli === AGY) {
    // Antigravity CLI has no per-call tool list, so --settings denies shell commands and file edits for this call only.
    // --no-server keeps the call in its own process instead of a shared server started with other settings.
    // Web page reads follow the read_url rules in ~/.gemini/antigravity-cli/settings.json (see README.md).
    const effort = env.HARNESS_GEMINI_EFFORT;
    return ['--input-format', 'stream-json', '--output-format', 'stream-json', '--no-server', '--settings', JSON.stringify(agy),
      ...modelArgs, ...(effort ? ['--effort', effort] : []), ...(schemaFile ? ['--json-schema', schemaFile] : [])];
  }
  if (agent === 'claude') {
    return ['-p', '--output-format', 'json', '--no-session-persistence', '--strict-mcp-config',
      '--permission-mode', 'dontAsk', '--tools', web ? 'WebSearch,WebFetch' : '',
      ...(web ? ['--allowedTools', 'WebSearch,WebFetch'] : []), ...(schema ? ['--json-schema', schema] : []), ...modelArgs];
  }
  if (agent === 'gemini') {
    return ['--output-format', 'json', '--policy', web ? policies.web : policies.offline, ...modelArgs, '-p', 'Complete the assignment provided on stdin.'];
  }
  // approval_policy=never: `codex exec` cannot ask a human. With the read-only sandbox, commands that need more
  // access fail inside the turn instead of stopping it.
  return ['exec', '--json', '--skip-git-repo-check', '--ephemeral', '--sandbox', 'read-only',
    ...(codex.isolated ? ['--ignore-user-config'] : []),
    '-c', 'approval_policy="never"', '-c', 'web_search=' + toml(web ? 'live' : 'disabled'),
    ...(codex.model ? ['--model', codex.model] : []),
    ...(codex.effort ? ['-c', 'model_reasoning_effort=' + toml(codex.effort)] : []),
    ...(codex.windowsSandbox ? ['-c', 'windows.sandbox=' + toml(codex.windowsSandbox)] : []),
    ...(schemaFile ? ['--output-schema', schemaFile] : []), '-'];
}

export function liveClient(commands, { cwd, timeout, signal, schemaDir, env = process.env } = {}) {
  const codex = codexSettings(env);
  let folder = schemaDir;
  function schemaFile(phase) {
    if (!schemas[phase]) return;
    folder ??= mkdtempSync(path.join(os.tmpdir(), 'harness-schemas-'));
    const file = path.join(folder, phase + '.schema.json');
    if (!existsSync(file)) {
      mkdirSync(folder, { recursive: true });
      writeFileSync(file, JSON.stringify(schemas[phase], null, 1));
    }
    return file;
  }
  return async function ask(agent, { phase, prompt, web, signal: callSignal }) {
    const cli = dialect(agent, commands[agent]);
    const args = commandArgs(agent, { phase, web, env, codex, cli, schemaFile: cli === 'codex' || cli === AGY ? schemaFile(phase) : undefined,
      schema: cli === 'claude' && schemas[phase] ? JSON.stringify(schemas[phase]) : undefined });
    const input = cli === AGY ? agyInput(prompt) : prompt;
    return decode(cli, await capture(commands[agent], args, input, { cwd, timeout, env, signal: callSignal ?? signal }));
  };
}

// A one-line request: proves the CLI starts, is signed in, is allowed to run and has quota left.
export async function ping(ask, agent, { signal } = {}) {
  const started = Date.now();
  const { text } = await ask(agent, { phase: 'ping', prompt: 'Reply with exactly: OK', web: false, signal });
  return { text: String(text).trim(), seconds: (Date.now() - started) / 1000 };
}

// Probe the participants until each answers, or give up. Used by `resume --wait` after a usage limit.
// A sign-in or policy failure ends the wait at once: time will not fix it.
export async function waitUntilReady(agents, probe, { hours, everyMinutes = 15, signal, log = console.log, sleep = ms => delay(ms, undefined, { signal }) } = {}) {
  const deadline = Date.now() + hours * 3_600_000;
  let waiting = [...agents];
  for (;;) {
    const results = await Promise.allSettled(waiting.map(agent => probe(agent)));
    const failures = results.flatMap((r, i) => r.status === 'rejected' ? [[waiting[i], r.reason]] : []);
    if (!failures.length) return;
    for (const [agent, error] of failures) log(new Date().toLocaleTimeString() + '  ' + agent + ' is not ready: ' + firstLine(error.message, 300));
    const hopeless = failures.find(([, error]) => ['auth', 'config'].includes(kindOf(error)));
    if (hopeless) throw new Error(hopeless[0] + ' ' + describe(kindOf(hopeless[1])) + '. Waiting will not fix this.');
    if (Date.now() + everyMinutes * 60_000 > deadline) throw new Error('Gave up after waiting ' + hours + ' hour(s). ' + failures.map(([a]) => a).join(', ') + ' still not ready.');
    waiting = failures.map(([agent]) => agent);
    await sleep(everyMinutes * 60_000);
  }
}
