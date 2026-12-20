/**
 * A message that a recipient's device could not decrypt is sent again with its own text, never as an empty one.
 *
 * On 2026-12-20 an approval request reached a private chat empty: WhatsApp refused the first copy (stale device session),
 * Baileys asked the bridge for the text to send again, and the bridge answered with an empty placeholder.
 * The last part runs the real Baileys socket: which key it asks with, and that "not here" sends nothing.
 */

import { strict as assert } from 'node:assert';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { once } from 'node:events';
import { WebSocketServer } from 'ws';
import pino from 'pino';
import { makeWASocket, useMultiFileAuthState } from '@whiskeysockets/baileys';

import { createBoundedMessageStore, messageForRetry } from './bridge_helpers.js';

const PHONE = '15550002222@s.whatsapp.net';
const LID = '99990002222@lid';
const OTHER = '15550003333@s.whatsapp.net';
const GROUP = '120363001234567890@g.us';
const LIDS = { 99990002222: '15550002222' };
const text = { conversation: 'the whole request, with its code' };
const sentTo = (remoteJid, extra = {}) => ({ key: { id: 'A1', remoteJid, fromMe: true, ...extra }, message: text });
const ask = (kept, remoteJid, lids = LIDS, id = 'A1') => {
  const store = createBoundedMessageStore(4);
  store.remember(kept);
  return messageForRetry(store, { id, remoteJid, fromMe: true }, lids);
};

// The same chat, under any of its names.
for (const [chat, asked] of [[PHONE, PHONE], [LID, LID], [PHONE, LID], [LID, PHONE], [GROUP, GROUP],
  [PHONE, '15550002222:7@s.whatsapp.net'], [PHONE, '99990002222:7@lid']]) {
  assert.equal(ask(sentTo(chat), asked), text, `${chat} asked as ${asked}`);
}
// Another chat, a name nothing connects, somebody else's message, one without content, an unknown id: nothing.
for (const [kept, asked, lids, id] of [
  [sentTo(PHONE), OTHER], [sentTo(GROUP), PHONE], [sentTo(PHONE), GROUP], [sentTo(PHONE), LID, {}], [sentTo(PHONE), undefined],
  [sentTo(PHONE, { fromMe: false }), PHONE], [{ ...sentTo(PHONE), message: undefined }, PHONE], [sentTo(PHONE), PHONE, LIDS, 'A2'],
  [sentTo(undefined), undefined]]) {
  assert.equal(ask(kept, asked, lids, id), undefined);
}
assert.equal(messageForRetry(createBoundedMessageStore(), undefined), undefined);

// The two stores side by side, as in bridge.js: a message from the owner's phone, and an incoming one that reuses our id.
{
  const sentStore = createBoundedMessageStore();
  const messageStore = createBoundedMessageStore();
  const received = (msg) => messageStore.remember(msg);
  sentStore.remember(sentTo(PHONE));
  messageStore.remember(sentTo(PHONE));
  received({ key: { id: 'PHONE1', remoteJid: PHONE, fromMe: true }, message: { conversation: 'typed on the phone' } });
  received({ key: { id: 'A1', remoteJid: PHONE, fromMe: false }, message: { conversation: 'somebody else' } });
  assert.equal(messageForRetry(sentStore, { id: 'PHONE1', remoteJid: PHONE, fromMe: true }, LIDS), undefined);
  assert.equal(messageForRetry(sentStore, { id: 'A1', remoteJid: PHONE, fromMe: true }, LIDS), text);
}

// bridge.js cannot be imported (it starts a server), so its two lines are checked in the source.
const source = readFileSync(new URL('./bridge.js', import.meta.url), 'utf8');
assert.match(source, /getMessage: async \(key\) => \{\s+const message = messageForRetry\(sentStore, key, lidToPhone\);/);
assert.match(source, /sock\.sendMessage\(chatId, payload, options\)\.then\(\(sent\) => \{\s+sentStore\.remember\(sent\);/);
// What other people wrote, or the owner on another device (also "fromMe"), is never in that store.
assert.equal(source.match(/sentStore\.remember\(/g).length, 1, 'only sendWithTimeout fills the store for resends');
assert.equal(source.match(/messageStore\.remember\(msg\);/g).length, 1, 'received messages go to the other store');
assert.equal(source.match(/sock\.sendMessage\(chatId/g).length, 1, 'every send goes through sendWithTimeout');

// The real socket: a retry receipt from the recipient's device. Baileys handles them one by one, and here nobody answers
// its next step, so each gets a socket of its own.
for (const [id, expected] of [['A1', text], ['A2', undefined]]) {
  const dir = mkdtempSync(path.join(tmpdir(), 'wa-resend-'));
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 });
  await once(server, 'listening');
  const { state } = await useMultiFileAuthState(dir);
  state.creds.me = { id: '15550001111:1@s.whatsapp.net', lid: '99990001111:1@lid' };
  const store = createBoundedMessageStore();
  store.remember(sentTo(PHONE));
  const asked = [];
  const sock = makeWASocket({
    auth: state,
    logger: pino({ level: 'silent' }),
    version: [2, 3000, 1],
    connectTimeoutMs: 1000,
    waWebSocketUrl: `ws://127.0.0.1:${server.address().port}`,
    getMessage: async (key) => {
      const message = messageForRetry(store, key, LIDS);
      asked.push([key.id, key.remoteJid, message]);
      return message;
    },
  });
  const count = Buffer.alloc(4);
  count.writeUInt32BE(1);
  const retry = (from) => sock.ws.emit('CB:receipt', {
    tag: 'receipt',
    attrs: { id, from, type: 'retry', t: '1764700000' },
    content: [{ tag: 'retry', attrs: { count: '1', id, t: '1764700000', v: '1' } }, { tag: 'registration', attrs: {}, content: count }],
  });
  try {
    await once(sock.ws, 'open');
    retry('99990002222:7@lid');
    for (let i = 0; i < 100 && asked.length < 1; i += 1) await new Promise(resolve => setTimeout(resolve, 20));
    assert.deepEqual(asked.map(([askedId, , message]) => [askedId, message]), [[id, expected]]);
  } finally {
    sock.end(undefined);
    server.close();
    rmSync(dir, { recursive: true, force: true });
  }
}

console.log('resend: ok');
process.exit(0);
