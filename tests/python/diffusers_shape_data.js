// 形狀資料與判定（給 diffusers_shape_train.py 與 diffusers_shape_judge.js 用）。
// 用法：node tests/python/diffusers_shape_data.js <輸出.json>
// 資料與判定都來自 core/guided_entry.js（drawShapePairs、drawShapeHoldout、judgeShapeImage），不另外造標準。
// 輸出：{ train:[{label,text,color,kind,pos,image}] (42 組，label＝0..41), tune:[…] (6), final:[…] (6), size:16 }
// image 是 16×16×3 列優先、通道相鄰，值域 -0.5 到 0.5（與 guided_entry.js 相同）。
'use strict';
const fs = require('fs');
const path = require('path');
const G = require(path.join(__dirname, '..', '..', 'core', 'guided_entry.js'));

function pack(list) {
  return list.map((c, i) => ({ label: i, text: c.text, color: c.color, kind: c.kind, pos: c.pos, image: c.image || G.shapeImage(c.color, c.kind, c.pos) }));
}

function main() {
  const out = process.argv[2];
  if (!out) { console.error('用法：node diffusers_shape_data.js <輸出.json>'); process.exit(2); }
  const train = pack(G.drawShapePairs());
  const tune = pack(G.drawShapeHoldout('tune'));
  const final = pack(G.drawShapeHoldout('final'));
  if (train.length !== 42) throw new Error('訓練組應為 42，實得 ' + train.length);
  fs.mkdirSync(path.dirname(path.resolve(out)), { recursive: true });
  fs.writeFileSync(out, JSON.stringify({ train, tune, final, size: 16 }));
  console.log('寫出 ' + out + '：train ' + train.length + '、tune ' + tune.length + '、final ' + final.length);
}
main();
