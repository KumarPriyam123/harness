import { existsSync, linkSync, readFileSync, readdirSync, unlinkSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';
const session = path.dirname(fileURLToPath(import.meta.url));
const [command, agent, id] = process.argv.slice(2);
try {
  if (!['claude','gemini','codex'].includes(agent) || !existsSync(path.join(session,agent))) throw Error('Choose a participant in this session.');
  const dir = path.join(session, agent);
  if (command === 'next') {
    let message = 'WAIT. Run next again.';
    for (let tick = 0; tick < 30; tick++) {
      if (existsSync(path.join(session, 'DONE'))) { message = 'DONE. ' + readFileSync(path.join(session, 'DONE'),'utf8'); break; }
      const prompt = readdirSync(dir).sort().find(f => f.endsWith('.prompt') && !existsSync(path.join(dir, f.replace(/\.prompt$/, '.reply'))));
      if (prompt) {
        const turn = prompt.split('.')[0];
        message = 'TURN ' + turn + '\nDraft path: ' + path.join(dir, turn + '.json') + '\n\n' + readFileSync(path.join(dir,prompt),'utf8');
        break;
      }
      await delay(500);
    }
    console.log(message);
  } else if (command === 'submit' && /^\d{4}-[a-z]+$/.test(id)) {
    const base = path.join(dir,id);
    if (existsSync(path.join(session,'DONE')) || !existsSync(base+'.prompt')) throw Error('This turn is unavailable.');
    if (!existsSync(base+'.reply')) {
      const raw = readFileSync(base+'.json','utf8').replace(/^\uFEFF/,'');
      JSON.parse(raw);
      const temp = base+'.'+process.pid+'.staged';
      writeFileSync(temp,raw);
      try {
        linkSync(temp,base+'.reply');
      } catch (e) {
        if (e.code !== 'EEXIST') throw e;
      } finally {
        // The winning reply has its own hard link. Both writers can drop theirs.
        unlinkSync(temp);
      }
    }
    console.log('Submitted. Run next again.');
  } else throw Error('Use next NAME or submit NAME TURN_ID.');
} catch (error) { console.error(error.message); process.exitCode=1; }
