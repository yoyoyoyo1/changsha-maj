import test from 'node:test';
import assert from 'node:assert/strict';
import { hasCloudSessionHint, setCloudSessionHint } from './cloudSession';

/** 最小 localStorage 替身，用于在 Node 测试环境下模拟浏览器存储。 */
class MemoryStorage {
  private map = new Map<string, string>();
  get length(): number {
    return this.map.size;
  }
  key(index: number): string | null {
    return [...this.map.keys()][index] ?? null;
  }
  getItem(key: string): string | null {
    return this.map.get(key) ?? null;
  }
  setItem(key: string, value: string): void {
    this.map.set(key, value);
  }
  removeItem(key: string): void {
    this.map.delete(key);
  }
  clear(): void {
    this.map.clear();
  }
}

/** 临时替换全局 localStorage，返回还原函数。 */
function withStorage(storage: unknown, fn: () => void): void {
  const g = globalThis as unknown as { localStorage?: unknown };
  const had = 'localStorage' in g;
  const original = g.localStorage;
  Object.defineProperty(g, 'localStorage', { value: storage, configurable: true, writable: true });
  try {
    fn();
  } finally {
    if (had) {
      Object.defineProperty(g, 'localStorage', { value: original, configurable: true, writable: true });
    } else {
      delete g.localStorage;
    }
  }
}

test('云端会话标记默认不存在，设置后可读回并能清除', () => {
  withStorage(new MemoryStorage(), () => {
    assert.equal(hasCloudSessionHint(), false);
    setCloudSessionHint(true);
    assert.equal(hasCloudSessionHint(), true);
    setCloudSessionHint(false);
    assert.equal(hasCloudSessionHint(), false);
  });
});

test('云端会话标记只认精确的 "1"，脏值一律视为无会话', () => {
  withStorage(new MemoryStorage(), () => {
    const storage = new MemoryStorage();
    withStorage(storage, () => {
      storage.setItem('yuelu_cloud_session_hint', 'true');
      assert.equal(hasCloudSessionHint(), false);
      storage.setItem('yuelu_cloud_session_hint', '0');
      assert.equal(hasCloudSessionHint(), false);
      storage.setItem('yuelu_cloud_session_hint', '1');
      assert.equal(hasCloudSessionHint(), true);
    });
  });
});

test('存储不可用或抛错时不崩溃，按无云端会话处理', () => {
  // 隐私模式下访问 localStorage 可能直接抛错
  withStorage(
    {
      getItem() {
        throw new Error('SecurityError: access denied');
      },
      setItem() {
        throw new Error('SecurityError: access denied');
      },
      removeItem() {
        throw new Error('SecurityError: access denied');
      },
    },
    () => {
      assert.equal(hasCloudSessionHint(), false);
      assert.doesNotThrow(() => setCloudSessionHint(true));
      assert.doesNotThrow(() => setCloudSessionHint(false));
    },
  );

  // 完全不存在 localStorage 的环境（如 SSR / Node）
  withStorage(undefined, () => {
    assert.equal(hasCloudSessionHint(), false);
    assert.doesNotThrow(() => setCloudSessionHint(true));
  });
});
