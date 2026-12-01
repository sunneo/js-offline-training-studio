// 判定取樣結果（用 core/guided_entry.js 的 judgeShapeImage，不另造標準）。
// 用法：node tests/python/diffusers_shape_judge.js <samples.json> <輸出.json>
// samples.json：{ samples:[{label, image:[16*16*3 個數，列優先、通道相鄰，值域約 -0.5..0.5]}], size:16 }
// label 對應 shapes 的第 label 組（與訓練組相同的 0..41）。
// 輸出：整句（顏色、形狀、位置三者皆對）、各項通過數、每筆的量測（面積、重心、填滿率、平均色）。
'use strict';
const fs = require('fs');
const path = require('path');
const G = require(path.join(__dirname, '..', '..', 'core', 'guided_entry.js'));

function main() {
  const [inp, out, shapesPath] = [process.argv[2], process.argv[3], process.argv[4]];
  if (!inp || !out || !shapesPath) { console.error('用法：node diffusers_shape_judge.js <samples.json> <輸出.json> <shapes.json>'); process.exit(2); }
  const S = JSON.parse(fs.readFileSync(shapesPath, 'utf8'));
  const byLabel = new Map(S.train.map((c) => [c.label, c]));
  const data = JSON.parse(fs.readFileSync(inp, 'utf8'));
  const SIZE = data.size || 16;
  const rows = [];
  let all = 0, color = 0, shape = 0, pos = 0;
  for (const s of data.samples) {
    // 有 color／kind／pos 的樣本（文字條件、留出組）直接用它判；沒有的（類別條件）用 label 對到訓練組
    const c = s.color ? { text: s.text || (s.color + s.kind + (s.pos === '中間' ? '' : '在' + s.pos)), color: s.color, kind: s.kind, pos: s.pos } : byLabel.get(s.label);
    if (!c) throw new Error('未知的 label ' + s.label);
    const j = G.judgeShapeImage(s.image, c.color, c.kind, c.pos, SIZE);
    if (j.all) all++; if (j.color) color++; if (j.shape) shape++; if (j.pos) pos++;
    rows.push({ label: s.label, text: c.text, color: j.color, shape: j.shape, pos: j.pos, all: j.all,
      area: +j.m.area.toFixed(4), cx: j.m.cx == null ? null : +j.m.cx.toFixed(4), fill: +j.m.fill.toFixed(4), rgb: j.m.rgb.map((v) => +v.toFixed(4)) });
  }
  const n = data.samples.length;
  const res = { n, all, color, shape, pos, rows };
  fs.writeFileSync(out, JSON.stringify(res, null, 1));
  console.log('整句 ' + all + '/' + n + '｜顏色 ' + color + '｜形狀 ' + shape + '｜位置 ' + pos);
}
main();
