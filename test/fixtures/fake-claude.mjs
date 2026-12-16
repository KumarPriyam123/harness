// The claude CLI, as far as the tests need it.
globalThis.fakeAgent = 'claude';
await import('./fake-cli.mjs');
