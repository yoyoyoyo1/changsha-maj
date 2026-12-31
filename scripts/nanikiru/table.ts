import { existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { buildSuitTable, TABLE_BYTES } from '../../src/mahjong-core/lookup/suitTable.ts';

const outPath = resolve(process.argv[2] ?? 'build/nanikiru/tables/suit-v1.bin');
if (existsSync(outPath) && statSync(outPath).size === TABLE_BYTES) {
  console.log(`[table] 复用已有单色查表: ${outPath} (${TABLE_BYTES.toLocaleString()} bytes)`);
  process.exit(0);
}
const t0 = performance.now();
const table = buildSuitTable();
mkdirSync(dirname(outPath), { recursive: true });
writeFileSync(outPath, new Uint8Array(table.costs.buffer));
console.log(`[table] 已生成单色查表: ${outPath} (${TABLE_BYTES.toLocaleString()} bytes, ${(performance.now() - t0).toFixed(0)}ms)`);
