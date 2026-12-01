'use strict';
// 主行程端的擴散檢查點存讀（JS 移植版用：studio_diffusion_ckpt_write／read）：寫成 diffusion-ckpt/<名稱>-js/<標籤>/，讀回位元組相同；名稱與標籤的檢查；不覆寫；讀取只限 diffusion-ckpt 底下；作業資料夾讀步數最大的完整檢查點。
const assert = require('assert');
const fs = require('fs'), os = require('os'), path = require('path'), cp = require('child_process');
const { createStudioHost } = require('../../host/studio_host.js');
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fa-dck-host-'));
const h = createStudioHost({ fs, path, os, cp, hostDir: dir, loraDir: path.join(dir, 'none') });
(async () => {
  const b64 = (s) => Buffer.from(s).toString('base64');
  const ck = (step) => ({ format: 'fa-ckpt', version: 2, kind: 'diffusion', step: step, sha256: { 'params.f32': 'x', 'exact.f64': 'y' } });
  let r = await h.handle('studio_diffusion_ckpt_write', { name: 'guided_draw_ab1', tag: 'auto_00000001', ckpt: ck(1), files: { 'params.f32': b64('P1'), 'exact.f64': b64('E1') } });
  assert.ok(r.ok, JSON.stringify(r)); assert.ok(fs.existsSync(path.join(r.dir, 'ckpt.json')) && !fs.existsSync(r.dir + '.tmp'));
  r = await h.handle('studio_diffusion_ckpt_write', { name: 'guided_draw_ab1', tag: 'fin_00000003', ckpt: ck(3), files: { 'params.f32': b64('P3'), 'exact.f64': b64('E3') } }); assert.ok(r.ok, JSON.stringify(r));
  const again = await h.handle('studio_diffusion_ckpt_write', { name: 'guided_draw_ab1', tag: 'fin_00000003', ckpt: ck(3), files: {} }); assert.ok(!again.ok && /不覆寫/.test(again.error));
  for (const bad of [{ name: '../x', tag: 't' }, { name: 'a/b', tag: 't' }, { name: 'ok', tag: '../t' }, { name: '中文', tag: 't' }]) { const b = await h.handle('studio_diffusion_ckpt_write', Object.assign({ ckpt: ck(1), files: {} }, bad)); assert.ok(!b.ok && /不合法/.test(b.error), JSON.stringify(bad)); }
  const runDir = path.dirname(r.dir);
  const rd1 = await h.handle('studio_diffusion_ckpt_read', { dir: runDir });
  assert.ok(rd1.ok && rd1.ckpt.step === 3 && Buffer.from(rd1.files['params.f32'], 'base64').toString() === 'P3' && Buffer.from(rd1.files['exact.f64'], 'base64').toString() === 'E3', '作業資料夾讀步數最大的檢查點');
  const rd2 = await h.handle('studio_diffusion_ckpt_read', { dir: path.join(runDir, 'auto_00000001') }); assert.ok(rd2.ok && rd2.ckpt.step === 1);
  const out = await h.handle('studio_diffusion_ckpt_read', { dir: dir }); assert.ok(!out.ok && /diffusion-ckpt/.test(out.error), '只能讀 diffusion-ckpt 底下');
  fs.rmSync(dir, { recursive: true, force: true });
  console.log('主行程擴散檢查點存讀（JS 移植版）：寫入、位元組相同、不覆寫、名稱與路徑檢查 通過');
})().catch((e) => { console.log('FAIL', e && e.stack); process.exit(1); });
