import { spawn, spawnSync } from 'node:child_process';
import { accessSync, constants, existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { stripVTControlCharacters } from 'node:util';

const root = fileURLToPath(new URL('../', import.meta.url));
const packages = { claude: '@anthropic-ai/claude-code', gemini: '@google/gemini-cli', codex: '@openai/codex' };
export const names = Object.keys(packages);
const win = process.platform === 'win32';
const policy = fileURLToPath(new URL('./research-policy.toml', import.meta.url));

function npmBin(folder, name) {
  const manifest = path.join(folder, packages[name], 'package.json');
  if (!existsSync(manifest)) return;
  const { bin } = JSON.parse(readFileSync(manifest, 'utf8'));
  const target = typeof bin === 'string' ? bin : bin?.[name];
  if (!target) return;
  const file = path.resolve(path.dirname(manifest), target);
  if (existsSync(file)) return /\.exe$/i.test(file) ? [file] : [process.execPath, file];
}

// On Windows an npm .cmd shim needs a shell. Launch its declared bin directly
// so questions, model output and paths never become shell commands.
export function locate(name) {
  const projectBin = npmBin(path.join(root, '.harness-tools', 'node_modules'), name);
  if (projectBin) return projectBin;
  for (const dir of (process.env.PATH || '').split(path.delimiter).filter(Boolean)) {
    const executable = path.join(dir, name + (win ? '.exe' : ''));
    try {
      accessSync(executable, constants.X_OK);
      return [executable];
    } catch { /* Try the npm package or the next PATH directory. */ }
    if (win && existsSync(path.join(dir, name + '.cmd'))) {
      const modules = path.basename(dir) === '.bin' ? path.dirname(dir) : path.join(dir, 'node_modules');
      const entry = npmBin(modules, name);
      if (entry) return entry;
    }
  }
  throw new Error(name + ' CLI was not found. See the setup section in README.md.');
}

export function capture(command, args, input, { cwd, signal, timeout = 180_000 } = {}) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new Error('Run interrupted.'));
    const child = spawn(command[0], [...command.slice(1), ...args], {
      cwd, windowsHide: true, detached: !win, stdio: ['pipe', 'pipe', 'pipe'],
    });
    let stdout = '', stderr = '', stopped;
    function stop(reason) {
      if (stopped || !child.pid) return;
      stopped = reason;
      if (win) {
        spawnSync('taskkill.exe', ['/pid', String(child.pid), '/t', '/f'], { windowsHide: true, stdio: 'ignore' });
      } else {
        try { process.kill(-child.pid, 'SIGKILL'); } catch { /* Already exited. */ }
      }
      child.kill('SIGKILL');
    }
    const interrupt = () => stop('Run interrupted.');
    const timer = setTimeout(() => stop('CLI timed out after ' + timeout / 1000 + ' seconds.'), timeout);
    signal?.addEventListener('abort', interrupt, { once: true });
    child.stdout.setEncoding('utf8').on('data', chunk => {
      stdout += chunk;
      if (stdout.length > 4_000_000) stop('CLI output exceeded the limit.');
    });
    child.stderr.setEncoding('utf8').on('data', chunk => { stderr = (stderr + chunk).slice(-8000); });
    child.on('error', reject);
    child.on('close', code => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', interrupt);
      if (stopped) return reject(new Error(stopped));
      if (code !== 0) {
        let detail;
        try {
          const result = JSON.parse(stdout);
          detail = result.error?.message || result.result || result.response;
        } catch { /* Codex emits JSONL or plain stderr on failure. */ }
        return reject(new Error('CLI exited ' + code + '. ' + stripVTControlCharacters(String(detail || stderr || stdout)).trim().slice(-1000)));
      }
      resolve(stdout.trim());
    });
    child.stdin.on('error', () => {}); // A failed CLI can exit before reading stdin.
    child.stdin.end(input, 'utf8');
  });
}

export function decode(name, raw) {
  if (name === 'codex') {
    const events = raw.split(/\r?\n/).filter(Boolean).map(line => JSON.parse(line));
    const failed = events.findLast(event => event.type === 'turn.failed');
    if (failed) throw new Error(failed.error?.message || 'Codex turn failed.');
    const last = events.findLast(event => event.type === 'item.completed' && event.item?.type === 'agent_message');
    if (!last?.item.text) throw new Error('Codex returned no final message.');
    return last.item.text;
  }
  const envelope = JSON.parse(raw);
  if (envelope.is_error || envelope.error) throw new Error(envelope.error?.message || envelope.result || name + ' failed.');
  const reply = name === 'claude' ? envelope.result : envelope.response;
  if (typeof reply !== 'string' || !reply.trim()) throw new Error(name + ' returned no final message.');
  return reply;
}

export function liveClient(commands, options) {
  return async function ask(agent, { prompt, web }) {
    const model = process.env['HARNESS_' + agent.toUpperCase() + '_MODEL'];
    const modelArgs = model ? ['--model', model] : [];
    const args = {
      claude: ['-p', '--output-format', 'json', '--no-session-persistence', '--strict-mcp-config',
        '--permission-mode', 'dontAsk', '--tools', web ? 'WebSearch,WebFetch' : '',
        ...(web ? ['--allowedTools', 'WebSearch,WebFetch'] : []), ...modelArgs],
      gemini: ['--output-format', 'json', '--policy', policy, ...modelArgs, '-p', 'Complete the assignment provided on stdin.'],
      // approval_policy=never: `codex exec` cannot ask a human, so a user config that requests approval would
      // abort the turn. With the read-only sandbox, commands that need more access simply fail inside the turn.
      codex: ['exec', '--skip-git-repo-check', '--ephemeral', '--sandbox', 'read-only', '--json',
        '-c', 'approval_policy="never"', '-c', 'web_search=' + (web ? 'live' : 'disabled'), ...modelArgs, '-'],
    };
    return decode(agent, await capture(commands[agent], args[agent], prompt, options));
  };
}
