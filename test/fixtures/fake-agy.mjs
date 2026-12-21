// The Antigravity CLI (agy), serving the gemini participant, as far as the tests need it.
globalThis.fakeAgent = 'gemini';
globalThis.fakeFlavor = 'agy';
await import('./fake-cli.mjs');
