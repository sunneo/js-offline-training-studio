'use strict';
// node renderer/src/studio/studio_host_range.test.js
// P2 範圍讀取（studio_read_range，主行程端的 studio_host）：只讀、限使用者選的資料來源、路徑穿越與目錄連結逃逸都要拒絕。
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const mod = require('../../host/studio_host.js');

const ud = fs.mkdtempSync(path.join(os.tmpdir(), 'sh-range-'));       // 模擬 userData
const hostDir = path.join(ud, 'studio-host');
fs.mkdirSync(hostDir);
const root = path.join(ud, 'src');          // 使用者選的資料來源
const sibling = path.join(ud, 'src2');      // 同名前綴，不在來源之內
const outDir = path.join(ud, 'outdir');     // 來源之外
fs.mkdirSync(root); fs.mkdirSync(sibling); fs.mkdirSync(outDir);
const data = Buffer.from('0123456789abcdefghij', 'utf8');
fs.writeFileSync(path.join(root, 'a.bin'), data);
fs.writeFileSync(path.join(sibling, 'b.bin'), data);
fs.writeFileSync(path.join(outDir, 'c.bin'), data);
fs.writeFileSync(path.join(ud, 'fap-roots.json'), JSON.stringify([{ id: 'r1', label: 'src', rootPath: root, addedAt: 1 }]));

const h = mod.createStudioHost({ fs, path, os, cp: require('child_process'), hostDir, loraDir: path.join(hostDir, 'lora-train'), env: {} });
const read = (p, off, len) => h.handle('studio_read_range', { path: p, offset: off, length: len });

let pass = 0, fail = 0, skip = 0;
async function check(name, fn) {
  try { const r = await fn(); if (r === 'skip') { skip++; console.log('skip ' + name); } else { pass++; console.log('ok   ' + name); } }
  catch (e) { fail++; console.log('FAIL ' + name + '\n     ' + ((e && e.message) || e)); }
}
async function rejects(p, re) {
  const r = await read(p, 0, 4);   // 主行程端的 handle 把錯誤包成 { ok:false, message }
  assert.ok(r && r.ok === false, '應該被拒絕：' + p);
  assert.ok(re.test(r.message), '拒絕原因不對：' + r.message);
}

(async () => {
  await check('來源之內：讀到正確位元組（offset 5、長 4）', async () => {
    const r = await read(path.join(root, 'a.bin'), 5, 4);
    assert.strictEqual(Buffer.from(r.base64, 'base64').toString('utf8'), '5678');
    assert.strictEqual(r.bytesRead, 4);
    assert.strictEqual(r.eof, false);
  });

  await check('讀到檔尾：bytesRead 少於要求、eof 為真；超過檔尾回 0', async () => {
    const r = await read(path.join(root, 'a.bin'), 18, 10);
    assert.strictEqual(r.bytesRead, 2); assert.strictEqual(r.eof, true);
    const z = await read(path.join(root, 'a.bin'), 500, 4);
    assert.strictEqual(z.bytesRead, 0);
  });

  await check('路徑穿越：字串含 .. 段即拒絕（即使最後仍在來源之內）', () => rejects(root + path.sep + '..' + path.sep + 'src' + path.sep + 'a.bin', /\.\./));
  await check('路徑穿越：用 .. 指到來源之外被拒絕', () => rejects(root + path.sep + '..' + path.sep + 'outdir' + path.sep + 'c.bin', /\.\./));
  await check('相對路徑被拒絕', () => rejects('a.bin', /絕對路徑/));
  await check('NUL 字元被拒絕', () => rejects(path.join(root, 'a\0.bin'), /NUL/));
  await check('來源之外的絕對路徑被拒絕', () => rejects(path.join(outDir, 'c.bin'), /不在使用者選的資料來源內/));
  await check('同名前綴不算在內（src2 不在 src 之下）', () => rejects(path.join(sibling, 'b.bin'), /不在使用者選的資料來源內/));
  await check('不存在的檔案：明確拒絕', () => rejects(path.join(root, 'nope.bin'), /不存在/));
  await check('沒有 fap-roots.json：全部拒絕', async () => {
    fs.renameSync(path.join(ud, 'fap-roots.json'), path.join(ud, 'fap-roots.bak'));
    try { await rejects(path.join(root, 'a.bin'), /不在使用者選的資料來源內/); }
    finally { fs.renameSync(path.join(ud, 'fap-roots.bak'), path.join(ud, 'fap-roots.json')); }
  });
  await check('目錄連結：來源之內的 junction 指到來源之外，經由它的路徑被拒絕', async () => {
    const link = path.join(root, 'linkdir');
    try { fs.symlinkSync(outDir, link, 'junction'); } catch (e) { return 'skip'; }
    await rejects(path.join(link, 'c.bin'), /不在使用者選的資料來源內/);
  });
  await check('單次上限 8 MB；offset 負數或非整數被拒絕', async () => {
    const m1 = await read(path.join(root, 'a.bin'), 0, 8 * 1024 * 1024 + 1);
    assert.ok(m1.ok === false && /單次上限/.test(m1.message), JSON.stringify(m1));
    const m2 = await read(path.join(root, 'a.bin'), -1, 4);
    assert.ok(m2.ok === false && /非負整數/.test(m2.message), JSON.stringify(m2));
    const m3 = await read(path.join(root, 'a.bin'), 1.5, 4);
    assert.ok(m3.ok === false && /非負整數/.test(m3.message), JSON.stringify(m3));
  });

  console.log('\n' + pass + ' 通過，' + fail + ' 失敗，' + skip + ' 略過（建不了目錄連結）');
  try { fs.rmSync(ud, { recursive: true, force: true }); } catch (_) { /* */ }
  process.exitCode = fail ? 1 : 0;
})();
