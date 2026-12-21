// Fetch cited public web pages with Node's built-in HTTP clients, check connection and redirect addresses against
// private networks, and capture a bounded text excerpt so reviewers can check whether a source supports its claim.
// Paywalled and bot-blocked pages are kept with `restricted` status rather than rejected.
import { lookup as dnsLookup } from 'node:dns/promises';
import http from 'node:http';
import https from 'node:https';
import net from 'node:net';
import { stripVTControlCharacters } from 'node:util';

function publicIpv4(a, b, c) {
  // This network, private, loopback, link-local, shared (CGNAT), benchmarking, documentation, multicast and reserved.
  return !(a === 0 || a === 10 || a === 127 || a >= 224 || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) ||
    (a === 192 && b === 168) || (a === 100 && b >= 64 && b <= 127) || (a === 198 && (b === 18 || b === 19)) ||
    (a === 192 && b === 0 && (c === 0 || c === 2)) || (a === 198 && b === 51 && c === 100) || (a === 203 && b === 0 && c === 113));
}

export function publicIp(address) {
  const raw = String(address ?? '').trim().toLowerCase().replace(/^\[|\]$/g, '').replace(/%.+$/, '');
  const version = net.isIP(raw);
  if (version === 4) {
    const parts = raw.split('.').map(Number);
    return publicIpv4(parts[0], parts[1], parts[2]);
  }
  if (version !== 6) return false;
  // Expand `::` into explicit 16-bit groups so mapped IPv4 and reserved prefixes cannot hide behind shorthand.
  let text = raw;
  const dotted = text.match(/:(\d+)\.(\d+)\.(\d+)\.(\d+)$/);
  if (dotted) {
    const [, a, b, c, d] = dotted.map(Number);
    text = text.slice(0, dotted.index) + ':' + ((a << 8) | b).toString(16) + ':' + ((c << 8) | d).toString(16);
  }
  const halves = text.split('::');
  if (halves.length > 2) return false;
  const left = halves[0] ? halves[0].split(':') : [];
  const right = halves.length === 2 && halves[1] ? halves[1].split(':') : [];
  const fill = halves.length === 2 ? 8 - left.length - right.length : 0;
  if (fill < 0 || (halves.length === 1 && left.length !== 8)) return false;
  const groups = [...left, ...Array(fill).fill('0'), ...right].map(g => parseInt(g, 16));
  if (groups.length !== 8 || groups.some(n => !Number.isInteger(n) || n < 0 || n > 0xffff)) return false;
  const allZero6 = groups.slice(0, 6).every(g => g === 0);
  // Unspecified (::), loopback (::1), IPv4-compatible (::a.b.c.d) and IPv4-mapped (::ffff:a.b.c.d).
  if (allZero6 && (groups[6] === 0 && groups[7] <= 1)) return false;
  if (allZero6 && (groups[5] === 0 || groups[5] === 0xffff)) {
    return groups[5] === 0xffff && publicIpv4(groups[6] >> 8, groups[6] & 0xff, groups[7] >> 8);
  }
  if (groups.slice(0, 5).every(g => g === 0) && groups[5] === 0xffff) {
    return publicIpv4(groups[6] >> 8, groups[6] & 0xff, groups[7] >> 8);
  }
  const first = groups[0];
  // Unique-local (fc00::/7), link-local (fe80::/10), multicast (ff00::/8), documentation (2001:db8::/32), discard (100::/64).
  if ((first & 0xfe00) === 0xfc00 || (first & 0xffc0) === 0xfe80 || (first & 0xff00) === 0xff00) return false;
  if (first === 0x2001 && groups[1] === 0x0db8) return false;
  if (first === 0x0100 && groups.slice(1, 4).every(g => g === 0)) return false;
  // Well-known NAT64 (64:ff9b::/96) embeds an IPv4 destination in the last 32 bits.
  if (first === 0x0064 && groups[1] === 0xff9b && groups.slice(2, 6).every(g => g === 0)) {
    return publicIpv4(groups[6] >> 8, groups[6] & 0xff, groups[7] >> 8);
  }
  return true;
}

// Sources appear as links in the report, so they must be ordinary public web addresses as written.
export function publicHost(hostname) {
  const host = String(hostname ?? '').toLowerCase().replace(/\.+$/, '');
  if (host.startsWith('[')) {
    return /^\[[0-9a-f:.]+\]$/.test(host) && !/^\[(::|f[cd]|fe[89ab]|ff|2001:0?db8:)/.test(host) && publicIp(host.slice(1, -1));
  }
  if (/^\d+\.\d+\.\d+\.\d+$/.test(host)) return publicIp(host);
  if (!/^[a-z0-9-]+(\.[a-z0-9-]+)+$/.test(host)) return false; // also refuses single-label intranet names
  return !/(^|\.)(localhost|local|internal|home\.arpa|lan)$/.test(host);
}

const ENTITIES = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', mdash: '—', ndash: '–', middot: '·' };
function decodeEntities(text) {
  return text.replace(/&(?:#(\d+)|#x([0-9a-f]+)|([a-z]+));/gi, (full, dec, hex, named) => {
    if (dec) { const n = Number(dec); return n > 0 && n <= 0x10ffff ? String.fromCodePoint(n) : full; }
    if (hex) { const n = parseInt(hex, 16); return n > 0 && n <= 0x10ffff ? String.fromCodePoint(n) : full; }
    return ENTITIES[named.toLowerCase()] ?? full;
  });
}

function normalize(text) {
  return stripVTControlCharacters(String(text ?? '')).replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"').replace(/\s+/g, ' ').trim();
}

export function extractPassage(raw, { contentType = '', claim = '', quote = '', maxExcerpt = 500 } = {}) {
  const html = /html|xml/i.test(contentType) || /^\s*<!doctype|^\s*<html/i.test(raw);
  let title;
  let body = String(raw ?? '');
  if (html) {
    const found = body.match(/<title[^>]*>([\s\S]{0,600}?)<\/title>/i);
    if (found) title = normalize(decodeEntities(found[1].replace(/<[^>]+>/g, ' '))).slice(0, 200) || undefined;
    body = body
      .replace(/<!--[\s\S]*?-->/g, ' ')
      .replace(/<(script|style|noscript|svg|template)\b[^>]*>[\s\S]*?<\/\1>/gi, ' ')
      .replace(/<\/(p|div|li|tr|h[1-6]|section|article|blockquote|br|hr)>/gi, '\n')
      .replace(/<[^>]+>/g, ' ');
    body = decodeEntities(body);
  }
  const text = normalize(body);
  let quoteMatch;
  let anchor = -1;
  const cleanQuote = normalize(quote);
  if (cleanQuote.length >= 8) {
    anchor = text.toLowerCase().indexOf(cleanQuote.toLowerCase());
    quoteMatch = anchor >= 0;
  }
  if (anchor < 0 && text.length > maxExcerpt && claim) {
    const terms = [...new Set(normalize(claim).toLowerCase().split(/[^a-z0-9]+/).filter(w => w.length >= 4))];
    if (terms.length) {
      let bestScore = 0;
      const step = Math.max(120, Math.floor(maxExcerpt / 2));
      for (let pos = 0; pos < Math.min(text.length, 60_000); pos += step) {
        const window = text.slice(pos, pos + maxExcerpt).toLowerCase();
        const score = terms.reduce((n, term) => n + (window.includes(term) ? 1 : 0), 0);
        if (score > bestScore) { bestScore = score; anchor = pos; }
      }
    }
  }
  const start = anchor > 80 ? Math.max(0, anchor - 80) : 0;
  const excerpt = text ? (start > 0 ? '…' : '') + text.slice(start, start + maxExcerpt) + (start + maxExcerpt < text.length ? '…' : '') : '';
  return { ...(title ? { fetchedTitle: title } : {}), ...(excerpt ? { excerpt } : {}), ...(quoteMatch !== undefined ? { quoteMatch } : {}) };
}

async function resolvePublic(hostname, lookupFn, allowPrivate) {
  const bare = hostname.replace(/^\[|\]$/g, '');
  if (net.isIP(bare)) {
    if (!allowPrivate && !publicIp(bare)) throw new Error('Blocked non-public address ' + bare);
    return { address: bare, family: net.isIP(bare) };
  }
  const records = await lookupFn(bare, { all: true, verbatim: true });
  if (!records?.length) throw Object.assign(new Error('Host not found: ' + bare), { code: 'ENOTFOUND' });
  if (!allowPrivate) {
    for (const r of records) {
      if (!publicIp(r.address)) throw new Error('Blocked non-public DNS address ' + r.address + ' for ' + bare);
    }
  }
  return records[0];
}

function fetchOnce(target, { timeout, maxBytes, signal, lookupFn, allowPrivate }) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(Object.assign(new Error('Aborted'), { name: 'AbortError' }));
    const client = target.protocol === 'https:' ? https : http;
    let settled = false;
    const done = (fn, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      fn(value);
    };
    const req = client.request(target, {
      method: 'GET',
      headers: {
        'User-Agent': 'research-harness/2.1 (+https://github.com/KumarPriyam123/harness)',
        Accept: 'text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.5',
        'Accept-Encoding': 'identity',
      },
      lookup(hostname, options, callback) {
        resolvePublic(hostname, lookupFn, allowPrivate).then(
          ({ address, family }) => callback(null, options?.all ? [{ address, family }] : address, family),
          error => callback(error),
        );
      },
    }, res => {
      const status = res.statusCode ?? 0;
      const location = res.headers.location;
      const contentType = String(res.headers['content-type'] ?? '');
      if (status >= 300 && status < 400 && location) {
        res.resume();
        return done(resolve, { status, location, contentType, body: '' });
      }
      if (!/^text\/|html|xml|json/i.test(contentType) && contentType && status >= 200 && status < 300) {
        res.destroy();
        return done(resolve, { status, contentType, body: '', binary: true });
      }
      const chunks = [];
      let bytes = 0;
      res.on('data', chunk => {
        const remaining = maxBytes - bytes;
        if (remaining > 0) chunks.push(chunk.length <= remaining ? chunk : chunk.subarray(0, remaining));
        bytes += chunk.length;
        if (bytes >= maxBytes) res.destroy();
      });
      const finishBody = () => done(resolve, { status, contentType, body: Buffer.concat(chunks).toString('utf8') });
      res.on('end', finishBody);
      res.on('close', finishBody);
      res.on('error', error => {
        if (bytes >= maxBytes) finishBody();
        else done(reject, error);
      });
    });
    const onAbort = () => { req.destroy(); done(reject, Object.assign(new Error('Aborted'), { name: 'AbortError' })); };
    const timer = setTimeout(() => { req.destroy(); done(reject, Object.assign(new Error('Timed out'), { code: 'ETIMEDOUT' })); }, timeout);
    signal?.addEventListener('abort', onAbort, { once: true });
    req.on('error', error => done(reject, error));
    req.end();
  });
}

// Fetches one URL once without throwing, returning raw response metadata + body for passage extraction.
async function fetchUrlRaw(urlText, { timeout = 8_000, maxBytes = 262_144, maxRedirects = 5,
  signal, lookup = dnsLookup, allowPrivate = false } = {}) {
  let current;
  try {
    current = new URL(urlText);
  } catch {
    return { kind: 'done', result: { status: 'not_found', note: 'invalid URL' } };
  }
  for (let hop = 0; hop <= maxRedirects; hop++) {
    if (!['http:', 'https:'].includes(current.protocol) || current.username || current.password || (!allowPrivate && !publicHost(current.hostname))) {
      return { kind: 'done', result: { status: 'unreachable', note: 'blocked non-public redirect or address' } };
    }
    let res;
    try {
      res = await fetchOnce(current, { timeout, maxBytes, signal, lookupFn: lookup, allowPrivate });
    } catch (error) {
      if (signal?.aborted) throw error;
      if (error?.code === 'ENOTFOUND' || error?.code === 'EAI_NONAME') return { kind: 'done', result: { status: 'not_found', note: 'domain not found' } };
      return { kind: 'done', result: { status: 'unreachable', note: String(error?.message ?? 'fetch failed').slice(0, 120) } };
    }
    if (res.status >= 300 && res.status < 400 && res.location) {
      if (hop === maxRedirects) return { kind: 'done', result: { status: 'unreachable', httpStatus: res.status, note: 'too many redirects' } };
      try { current = new URL(res.location, current); } catch { return { kind: 'done', result: { status: 'unreachable', note: 'invalid redirect' } }; }
      continue;
    }
    const finalHost = current.href !== urlText ? { finalUrl: current.href } : {};
    if (res.status === 404 || res.status === 410) return { kind: 'done', result: { status: 'not_found', httpStatus: res.status, ...finalHost, note: 'HTTP ' + res.status } };
    if ([401, 402, 403, 429, 451].includes(res.status)) {
      return { kind: 'done', result: { status: 'restricted', httpStatus: res.status, ...finalHost, note: 'HTTP ' + res.status + ' (access restricted; full text unverified)' } };
    }
    if (res.status < 200 || res.status >= 300) {
      return { kind: 'done', result: { status: 'unreachable', httpStatus: res.status, ...finalHost, note: 'HTTP ' + res.status } };
    }
    if (res.binary) {
      const type = res.contentType.split(';')[0].trim();
      return { kind: 'done', result: { status: 'fetched', httpStatus: res.status, ...finalHost, note: 'non-HTML content (' + type + ')' } };
    }
    return { kind: 'page', httpStatus: res.status, finalHost, contentType: res.contentType, body: res.body };
  }
  return { kind: 'done', result: { status: 'unreachable', note: 'too many redirects' } };
}

function finalizePage(page, { claim = '', quote = '' } = {}) {
  const passage = extractPassage(page.body, { contentType: page.contentType, claim, quote });
  if (!passage.excerpt && /just a moment|enable javascript and cookies|cf-browser-verification|access denied/i.test(page.body)) {
    return { status: 'restricted', httpStatus: page.httpStatus, ...page.finalHost, note: 'bot challenge or JS gate; full text unverified' };
  }
  return { status: 'fetched', httpStatus: page.httpStatus, ...page.finalHost, ...passage };
}

// Checks one URL without throwing: returns { status: 'fetched' | 'restricted' | 'not_found' | 'unreachable', ... }.
export async function verifyUrl(urlText, { claim = '', quote = '', ...options } = {}) {
  const raw = await fetchUrlRaw(urlText, options);
  return raw.kind === 'done' ? raw.result : finalizePage(raw, { claim, quote });
}

// Run-scoped verifier: fetches each URL once (preserving raw body for per-claim quote/excerpt matching) with bounded concurrency.
export function createVerifier({ concurrency = 4, ...options } = {}) {
  const pageCache = new Map();
  let active = 0;
  const queue = [];
  const runLimited = task => new Promise((resolve, reject) => {
    const next = () => {
      active++;
      task().then(resolve, reject).finally(() => {
        active--;
        queue.shift()?.();
      });
    };
    if (active < concurrency) next();
    else queue.push(next);
  });

  return async function verify(item, { signal } = {}) {
    if (item.check) return item.check;
    const key = item.url;
    let rawPromise = pageCache.get(key);
    if (!rawPromise) {
      rawPromise = runLimited(() => fetchUrlRaw(key, { ...options, signal }));
      pageCache.set(key, rawPromise);
    }
    const raw = await rawPromise;
    return raw.kind === 'done' ? raw.result : finalizePage(raw, { claim: item.claim, quote: item.quote });
  };
}
