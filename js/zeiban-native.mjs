// zeiban.mjs の open が使う、実行ファイルの番をするスレッド（worker_threads）。
// 主のスレッドは、要求を port に送って Atomics.wait で待つ（classify を同期のまま保つため）。ここで実行ファイルに 1 行渡し、1 行の応答を port に返して起こす。
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { workerData } from 'node:worker_threads';

const { bin, args, env, flag, port } = workerData;
let dead = null;
const reply = (m) => {
  port.postMessage(m);
  Atomics.store(flag, 0, 1);
  Atomics.notify(flag, 0);
};
const p = spawn(bin, args, { env, stdio: ['pipe', 'pipe', 'inherit'] });
createInterface({ input: p.stdout }).on('line', reply);
// 実行ファイルが終わった・起動できない: 待っている要求と、このあとの要求に理由を返す
const fail = (why) => {
  if (dead) return;
  dead = why;
  reply({ exit: why });
};
p.on('exit', (code, sig) => fail(`実行ファイルが終わった（${sig ?? code}）`));
p.on('error', (e) => fail(String(e?.message ?? e)));
p.stdin.on('error', (e) => fail(String(e?.message ?? e)));
port.on('message', (line) => {
  if (line === null) {
    // 止める（close）。実行ファイルが終わったら、このスレッドも終える（Deno では、仕事が無くなっても自分では終わらない。process.exit は、このスレッドだけを終える）
    if (dead) process.exit();
    p.on('exit', () => process.exit());
    p.stdin.end();
  } else if (dead) reply({ exit: dead });
  else p.stdin.write(`${line}\n`);
});
