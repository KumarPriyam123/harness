import assert from 'node:assert/strict';
import http from 'node:http';
import test from 'node:test';
import { createVerifier, extractPassage, publicHost, publicIp, verifyUrl } from '../lib/verify.mjs';

function startServer(t, handler) {
  const server = http.createServer(handler);
  return new Promise(resolve => {
    server.listen(0, '127.0.0.1', () => {
      t.after(() => server.close());
      resolve('http://127.0.0.1:' + server.address().port);
    });
  });
}

test('publicIp and publicHost reject private, loopback, mapped and reserved addresses', () => {
  for (const bad of ['0.0.0.0', '10.0.0.1', '127.0.0.1', '169.254.169.254', '172.16.0.1', '172.31.255.1', '192.168.1.1',
    '100.64.0.1', '198.18.0.1', '203.0.113.5', '224.0.0.1', '255.255.255.255', '::', '::1', '::ffff:127.0.0.1',
    '::ffff:169.254.169.254', '::ffff:10.0.0.1', 'fc00::1', 'fd12:3456::1', 'fe80::1', 'ff02::1', '2001:db8::1',
    '64:ff9b::10.0.0.1', '100::1']) {
    assert.equal(publicIp(bad), false, bad);
  }
  for (const good of ['8.8.8.8', '1.1.1.1', '93.184.216.34', '2606:4700::1111', '2001:4860:4860::8888', '::ffff:8.8.8.8']) {
    assert.equal(publicIp(good), true, good);
  }
  assert.equal(publicHost('localhost'), false);
  assert.equal(publicHost('service.internal'), false);
  assert.equal(publicHost('example.org'), true);
});

test('verifyUrl blocks DNS rebinding and redirects to non-public addresses before connecting', async t => {
  let touched = false;
  const base = await startServer(t, (req, res) => {
    touched = true;
    res.end('secret');
  });
  const port = new URL(base).port;
  const rebind = await verifyUrl('http://rebind.example:' + port + '/secret', {
    lookup: async () => [{ address: '127.0.0.1', family: 4 }],
  });
  assert.equal(rebind.status, 'unreachable');
  assert.match(rebind.note, /non-public/i);
  assert.equal(touched, false);

  const meta = await verifyUrl('http://metadata.example/latest', {
    lookup: async () => [{ address: '169.254.169.254', family: 4 }],
  });
  assert.equal(meta.status, 'unreachable');

  const redirector = await startServer(t, (req, res) => {
    res.writeHead(302, { Location: 'http://127.0.0.1:' + port + '/secret' });
    res.end();
  });
  // Even if the initial hop were reachable, a redirect whose target is a non-public host is refused when allowPrivate is false.
  const redirected = await verifyUrl(redirector.replace('127.0.0.1', 'localhost'));
  assert.equal(redirected.status, 'unreachable');
  assert.equal(touched, false);
});

test('verifyUrl distinguishes fetched passages, quote mismatches, restricted pages and 404s', async t => {
  let hits = 0;
  const base = await startServer(t, (req, res) => {
    hits++;
    if (req.url === '/ok') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end('<html><head><title>SQLite &amp; Locks</title><script>var secret = 1;</script></head>' +
        '<body><p>Intro text.</p><p>SQLite serializes writes across connections cleanly.</p>' +
        '<p>A competing write transaction can return SQLITE_BUSY under load.</p></body></html>');
    } else if (req.url === '/paywall') {
      res.writeHead(403, { 'Content-Type': 'text/html' });
      res.end('<html><body>Paywall</body></html>');
    } else if (req.url === '/missing') {
      res.writeHead(404, { 'Content-Type': 'text/plain' });
      res.end('Not found');
    } else if (req.url === '/redirect') {
      res.writeHead(302, { Location: '/ok' });
      res.end();
    } else if (req.url === '/huge') {
      res.writeHead(200, { 'Content-Type': 'text/plain' });
      res.end('A'.repeat(200_000));
    }
  });

  const ok = await verifyUrl(base + '/redirect', {
    allowPrivate: true,
    claim: 'SQLite serializes writes',
    quote: 'SQLite serializes writes across connections',
  });
  assert.equal(ok.status, 'fetched');
  assert.equal(ok.fetchedTitle, 'SQLite & Locks');
  assert.equal(ok.quoteMatch, true);
  assert.equal(ok.finalUrl, base + '/ok');
  assert.doesNotMatch(ok.excerpt, /var secret/);

  const mismatch = await verifyUrl(base + '/ok', {
    allowPrivate: true,
    claim: 'SQLite allows concurrent writes',
    quote: 'SQLite runs ten concurrent writers in parallel',
  });
  assert.equal(mismatch.status, 'fetched');
  assert.equal(mismatch.quoteMatch, false);

  const paywall = await verifyUrl(base + '/paywall', { allowPrivate: true });
  assert.equal(paywall.status, 'restricted');
  assert.equal(paywall.httpStatus, 403);

  const missing = await verifyUrl(base + '/missing', { allowPrivate: true });
  assert.equal(missing.status, 'not_found');
  assert.equal(missing.httpStatus, 404);

  const huge = await verifyUrl(base + '/huge', { allowPrivate: true, maxBytes: 4096 });
  assert.equal(huge.status, 'fetched');
  assert.ok(huge.excerpt.length <= 510);

  // createVerifier fetches a shared URL once while checking each claim's own quote independently.
  const before = hits;
  const verify = createVerifier({ allowPrivate: true });
  const [first, second] = await Promise.all([
    verify({ url: base + '/ok', claim: 'writes', quote: 'SQLite serializes writes across connections' }),
    verify({ url: base + '/ok', claim: 'busy', quote: 'competing write transaction can return SQLITE_BUSY' }),
  ]);
  assert.equal(hits - before, 1);
  assert.equal(first.quoteMatch, true);
  assert.equal(second.quoteMatch, true);
});

test('extractPassage centers on claim terms when no quote is given', () => {
  const filler = 'unrelated words '.repeat(80);
  const target = 'PostgreSQL MVCC snapshot isolation avoids writer blocking on distinct rows.';
  const passage = extractPassage('<article>' + filler + '<p>' + target + '</p>' + filler + '</article>', {
    contentType: 'text/html',
    claim: 'PostgreSQL MVCC snapshot isolation avoids blocking',
  });
  assert.match(passage.excerpt, /PostgreSQL MVCC snapshot isolation/);
});
