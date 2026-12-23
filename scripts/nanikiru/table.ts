import { mkdirSync, writeFileSync } from 'node:fs';
import { buildSuitTable, verifySuitTable } from '../../src/mahjong-core/lookup/suitTable.ts';

console.time('生成并核验单色表');
const table = buildSuitTable();
const checked = verifySuitTable(table);
mkdirSync('build/nanikiru/tables', { recursive: true });
writeFileSync('build/nanikiru/tables/suit-v1.bin', new Uint8Array(table.costs.buffer));
console.log('已核验', checked, '种单色手牌，共', checked * 15, '项距离');
console.timeEnd('生成并核验单色表');
