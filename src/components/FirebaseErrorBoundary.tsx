import React from 'react';

interface State {
  hasError: boolean;
  message: string;
}

export class FirebaseErrorBoundary extends React.Component<
  { children: React.ReactNode },
  State
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error): State {
    let display = error.message || '云端数据同步出现异常';
    try {
      const parsed = JSON.parse(error.message) as { error?: string; operationType?: string; path?: string };
      if (parsed && parsed.error) {
        display = `Firestore 权限或同步异常 (${parsed.operationType ?? 'op'} ${parsed.path ?? ''}): ${parsed.error}`;
      }
    } catch {
      // Plain error message
    }
    return { hasError: true, message: display };
  }

  componentDidCatch(error: Error): void {
    console.error('FirebaseErrorBoundary caught:', error);
  }

  render(): React.ReactNode {
    if (this.state.hasError) {
      return (
        <div className="flex min-h-screen items-center justify-center bg-[#180f0a] p-6 text-[#f5ead6]">
          <div className="w-full max-w-md rounded-xl border border-[#d6ad58]/50 bg-[#24150d] p-6 text-center shadow-2xl">
            <h2 className="mb-2 font-display text-xl font-bold text-[#ffd875]">岳麓茶馆 · 云端连接异常</h2>
            <p className="mb-4 break-words rounded-lg bg-[#160d08] p-3 text-xs text-[#e5c79e]">
              {this.state.message}
            </p>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="rounded-lg bg-[#a82c24] px-5 py-2 text-sm font-bold text-[#fff5e4] hover:bg-[#c2362d]"
            >
              重新进入茶馆
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
