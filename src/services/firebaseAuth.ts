/**
 * 仅重新导出需要的 Firebase Auth 成员。
 *
 * 直接写 `import('@firebase/auth')` 会引入整个模块命名空间，导致打包器无法 tree-shake，
 * 动态加载时反而把整个 Firebase Auth 全部下载下来。这里收窄到具体导出，
 * 保证「按需加载」只带进真正用到的实现。
 */
export { onAuthStateChanged } from '@firebase/auth';
