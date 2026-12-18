// The gemini CLI, as far as the tests need it.
globalThis.fakeAgent = 'gemini';
await import('./fake-cli.mjs');
