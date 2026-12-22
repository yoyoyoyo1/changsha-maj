import React, { useEffect, useState } from 'react';
import type { User } from 'firebase/auth';
import { api, setAuthToken } from '../services/api';
import { loadOrCreateCloudProfile, signInWithGooglePopup } from '../services/firebaseProfile';
import type { InviteCodeInfo, UserProfile } from '../shared/types';
import { KeyRound, LogIn, UserPlus, Sparkles, Cloud } from 'lucide-react';

interface AuthGatePanelProps {
  pendingRoomCode: string | null;
  onAuthenticated: (user: UserProfile, token: string, firebaseUser?: User | null) => void;
}

export const AuthGatePanel: React.FC<AuthGatePanelProps> = ({
  pendingRoomCode,
  onAuthenticated,
}) => {
  const [tab, setTab] = useState<'login' | 'register'>('register');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [inviteCode, setInviteCode] = useState('');
  const [catName, setCatName] = useState('');
  const [presetCodes, setPresetCodes] = useState<InviteCodeInfo[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    api
      .getPresetCodes()
      .then((res) => setPresetCodes(res.codes))
      .catch(() => {});
  }, []);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const res =
        tab === 'register'
          ? await api.register({ username, password, inviteCode, catName })
          : await api.login({ username, password });
      setAuthToken(res.token);
      onAuthenticated(res.user, res.token);
    } catch (err) {
      setError(err instanceof Error ? err.message : '操作失败，请重试');
    } finally {
      setLoading(false);
    }
  };

  const handleQuickDemo = async () => {
    setError(null);
    setLoading(true);
    try {
      const res = await api.quickDemo();
      setAuthToken(res.token);
      onAuthenticated(res.user, res.token, null);
    } catch (err) {
      setError(err instanceof Error ? err.message : '快捷体验失败');
    } finally {
      setLoading(false);
    }
  };

  const handleGoogleLogin = async () => {
    setError(null);
    setLoading(true);
    try {
      const fbUser = await signInWithGooglePopup();
      const cloudProfile = await loadOrCreateCloudProfile(fbUser);
      const res = await api.syncFirebaseSession(cloudProfile);
      setAuthToken(res.token);
      onAuthenticated(res.user, res.token, fbUser);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Google 云端登录失败';
      if (msg.includes('popup-closed-by-user')) {
        setError('已取消 Google 登录窗口');
      } else {
        setError(msg);
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="w-full max-w-md rounded-xl border border-[#c9a25c]/40 bg-[#1e130c]/95 p-6 shadow-2xl">
      {pendingRoomCode && (
        <div className="mb-4 rounded-lg border border-[#d9a84e]/50 bg-[#3a2212] px-3.5 py-2.5 text-sm text-[#f7dfa6]">
          您正受邀进入房间 <strong className="font-mono tracking-wider text-[#ffd875]">{pendingRoomCode}</strong>，请先完成登录或注册，完成后将自动入座或围观。
        </div>
      )}

      {/* Primary Cloud Sign-In via Firebase Google Auth */}
      <button
        type="button"
        onClick={handleGoogleLogin}
        disabled={loading}
        className="mb-4 flex w-full items-center justify-center gap-2 rounded-lg border border-[#e8c67c]/70 bg-gradient-to-r from-[#2c4f3e] to-[#1f3b2e] py-2.5 text-sm font-bold text-[#f2fff7] shadow-lg transition-colors hover:from-[#36614c] hover:to-[#274b3a] disabled:opacity-50"
      >
        <Cloud className="h-4 w-4 text-[#9be8c2]" />
        {loading ? '正在连接云端存档...' : 'Google 账号登录（云端同步猫咪与战绩）'}
      </button>

      <div className="mb-4 flex items-center gap-2 text-[11px] text-[#9b8468]">
        <div className="h-px flex-1 bg-[#442e1e]" />
        <span>或使用茶馆邀请码账号</span>
        <div className="h-px flex-1 bg-[#442e1e]" />
      </div>

      <div className="mb-5 flex gap-2 rounded-lg bg-[#120b07] p-1">
        <button
          type="button"
          onClick={() => {
            setTab('register');
            setError(null);
          }}
          className={`flex flex-1 items-center justify-center gap-1.5 rounded-md py-2 text-sm font-semibold transition-colors whitespace-nowrap ${
            tab === 'register'
              ? 'bg-[#8f2720] text-[#fdf2dc]'
              : 'text-[#bfa88a] hover:text-[#f5ead6]'
          }`}
        >
          <UserPlus className="h-4 w-4" />
          注册新客
        </button>
        <button
          type="button"
          onClick={() => {
            setTab('login');
            setError(null);
          }}
          className={`flex flex-1 items-center justify-center gap-1.5 rounded-md py-2 text-sm font-semibold transition-colors whitespace-nowrap ${
            tab === 'login'
              ? 'bg-[#8f2720] text-[#fdf2dc]'
              : 'text-[#bfa88a] hover:text-[#f5ead6]'
          }`}
        >
          <LogIn className="h-4 w-4" />
          茶客登录
        </button>
      </div>

      <form onSubmit={handleSubmit} className="space-y-3.5">
        <div>
          <label htmlFor="auth-username" className="mb-1 block text-xs font-medium text-[#d6be9b]">
            茶客用户名
          </label>
          <input
            id="auth-username"
            type="text"
            required
            minLength={2}
            maxLength={18}
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            placeholder="输入 2~18 位中英文用户名"
            className="w-full rounded-lg border border-[#6e4c2e] bg-[#140c08] px-3 py-2 text-sm text-[#f8eedc] placeholder-[#7c644b] focus:border-[#d9ad5b] focus:outline-none"
          />
        </div>

        <div>
          <label htmlFor="auth-password" className="mb-1 block text-xs font-medium text-[#d6be9b]">
            密码
          </label>
          <input
            id="auth-password"
            type="password"
            required
            minLength={4}
            maxLength={64}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="至少 4 位密码"
            className="w-full rounded-lg border border-[#6e4c2e] bg-[#140c08] px-3 py-2 text-sm text-[#f8eedc] placeholder-[#7c644b] focus:border-[#d9ad5b] focus:outline-none"
          />
        </div>

        {tab === 'register' && (
          <>
            <div>
              <label htmlFor="auth-catname" className="mb-1 block text-xs font-medium text-[#d6be9b]">
                猫咪昵称（选填，可在工坊随时改）
              </label>
              <input
                id="auth-catname"
                type="text"
                maxLength={14}
                value={catName}
                onChange={(e) => setCatName(e.target.value)}
                placeholder="如：橘座大当家"
                className="w-full rounded-lg border border-[#6e4c2e] bg-[#140c08] px-3 py-2 text-sm text-[#f8eedc] placeholder-[#7c644b] focus:border-[#d9ad5b] focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="auth-code" className="mb-1 flex items-center gap-1 text-xs font-medium text-[#e8c67c]">
                <KeyRound className="h-3.5 w-3.5" />
                茶馆注册码（必填）
              </label>
              <input
                id="auth-code"
                type="text"
                required
                value={inviteCode}
                onChange={(e) => setInviteCode(e.target.value.toUpperCase())}
                placeholder="例如：YUELU-2026"
                className="w-full rounded-lg border border-[#c9a25c]/70 bg-[#140c08] px-3 py-2 font-mono text-sm uppercase tracking-wider text-[#ffe29e] placeholder-[#7c644b] focus:border-[#f0c86d] focus:outline-none"
              />
              {presetCodes.length > 0 && (
                <div className="mt-2 rounded-lg bg-[#140c08] p-2.5 text-xs">
                  <div className="mb-1.5 text-[#bda584]">测试可用注册码（点击自动填入）：</div>
                  <div className="flex flex-wrap gap-1.5">
                    {presetCodes.map((c) => (
                      <button
                        key={c.code}
                        type="button"
                        disabled={c.used}
                        onClick={() => setInviteCode(c.code)}
                        className={`rounded border px-2 py-0.5 font-mono text-[11px] transition-colors ${
                          c.used
                            ? 'cursor-not-allowed border-[#3c2c20] text-[#6a5746] line-through'
                            : 'border-[#c9a25c]/50 bg-[#2a1b10] text-[#f5d58c] hover:bg-[#3f2818]'
                        }`}
                      >
                        {c.code} {c.used ? '(已用)' : ''}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </>
        )}

        {error && (
          <div role="alert" className="rounded-lg border border-[#c94a44]/60 bg-[#3a1615] px-3 py-2 text-xs text-[#ffb8b4]">
            {error}
          </div>
        )}

        <button
          type="submit"
          disabled={loading}
          className="w-full rounded-lg bg-[#a82c24] py-2.5 text-sm font-bold text-[#fff5e4] transition-colors hover:bg-[#be352c] disabled:opacity-50"
        >
          {loading ? '正在处理...' : tab === 'register' ? '验证注册码并入馆' : '登录岳麓茶馆'}
        </button>
      </form>

      <div className="mt-4 flex items-center justify-between border-t border-[#4b3322] pt-3 text-xs text-[#a99173]">
        <span>想先直接进茶馆逛逛？</span>
        <button
          type="button"
          onClick={handleQuickDemo}
          disabled={loading}
          className="inline-flex items-center gap-1 font-medium text-[#e4be70] hover:text-[#ffdf99]"
        >
          <Sparkles className="h-3.5 w-3.5" />
          快捷茶客体验
        </button>
      </div>
    </div>
  );
};
