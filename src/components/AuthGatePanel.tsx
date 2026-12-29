import React, { useEffect, useState } from 'react';
import type { User } from '@firebase/auth';
import { api, setAuthToken } from '../services/api';
import { setCloudSessionHint } from '../services/cloudSession';
import type { InviteCodeInfo, UserProfile } from '../shared/types';
import { KeyRound, LogIn, UserPlus, Sparkles, Cloud, ChevronDown } from './icons';

interface AuthGatePanelProps {
  pendingRoomCode: string | null;
  onAuthenticated: (user: UserProfile, token: string, firebaseUser?: User | null) => void;
}

export const AuthGatePanel: React.FC<AuthGatePanelProps> = ({
  pendingRoomCode,
  onAuthenticated,
}) => {
  const [tab, setTab] = useState<'login' | 'register'>('login');
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [inviteCode, setInviteCode] = useState('');
  const [catName, setCatName] = useState('');
  const [presetCodes, setPresetCodes] = useState<InviteCodeInfo[]>([]);
  const [showPresetCodes, setShowPresetCodes] = useState(false);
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
      // 点击 Google 登录时才加载 Firebase SDK，此前不进馆的访客无需下载整个云端 SDK
      const { signInWithGooglePopup, loadOrCreateCloudProfile } = await import(
        '../services/firebaseProfile'
      );
      const fbUser = await signInWithGooglePopup();
      const [cloudProfile, idToken] = await Promise.all([
        loadOrCreateCloudProfile(fbUser),
        fbUser.getIdToken(),
      ]);
      const res = await api.syncFirebaseSession({ ...cloudProfile, idToken });
      setAuthToken(res.token);
      // 记录云端会话标记，下次进馆自动恢复该会话
      setCloudSessionHint(true);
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
    <div className="p-4 sm:p-5">
      {pendingRoomCode && (
        <div className="mb-3.5 rounded-lg border border-[#d6b262]/45 bg-[#331e11] px-3 py-2 text-xs text-[#f7dfa6]">
          您正受邀进入包厢{' '}
          <strong className="font-num tracking-wider text-[#ffe18c]">{pendingRoomCode}</strong>
          ，入馆后将自动加入。
        </div>
      )}

      {/* 快捷主入口：一键入馆体验（低摩擦） + 云端账号登录 */}
      <button
        type="button"
        onClick={handleQuickDemo}
        disabled={loading}
        className="th-btn-primary mb-2.5 flex w-full items-center justify-center gap-2 rounded-lg py-2.5 font-display text-sm font-bold disabled:opacity-50"
      >
        <Sparkles className="h-4 w-4" />
        {loading ? '正在推开茶馆木门...' : '快捷茶客体验（直接入馆）'}
      </button>

      <button
        type="button"
        onClick={handleGoogleLogin}
        disabled={loading}
        className="th-btn-secondary mb-3.5 flex w-full items-center justify-center gap-2 rounded-lg py-2 text-xs font-semibold disabled:opacity-50"
      >
        <Cloud className="h-3.5 w-3.5 text-[#90d1b6]" />
        Google 账号云端存档登录
      </button>

      <div className="mb-3.5 flex items-center gap-2 text-[11px] text-[#968167]">
        <div className="h-px flex-1 bg-[#3f2a1b]" />
        <span>茶馆熟客账号</span>
        <div className="h-px flex-1 bg-[#3f2a1b]" />
      </div>

      <div className="mb-3.5 flex gap-1.5 rounded-lg bg-[#130b07] p-1">
        <button
          type="button"
          onClick={() => {
            setTab('login');
            setError(null);
          }}
          className={`flex flex-1 items-center justify-center gap-1.5 rounded-md py-1.5 text-xs font-semibold transition-colors whitespace-nowrap ${
            tab === 'login'
              ? 'bg-[#3c2416] text-[#f7e5be] border border-[#c9a45c]/35'
              : 'text-[#a89277] hover:text-[#f0e3cc]'
          }`}
        >
          <LogIn className="h-3.5 w-3.5" />
          茶客登录
        </button>
        <button
          type="button"
          onClick={() => {
            setTab('register');
            setError(null);
          }}
          className={`flex flex-1 items-center justify-center gap-1.5 rounded-md py-1.5 text-xs font-semibold transition-colors whitespace-nowrap ${
            tab === 'register'
              ? 'bg-[#3c2416] text-[#f7e5be] border border-[#c9a45c]/35'
              : 'text-[#a89277] hover:text-[#f0e3cc]'
          }`}
        >
          <UserPlus className="h-3.5 w-3.5" />
          邀请码注册
        </button>
      </div>

      <form onSubmit={handleSubmit} className="space-y-2.5">
        <div>
          <label htmlFor="auth-username" className="mb-1 block text-[11px] font-medium text-[#cbb697]">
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
            placeholder="2~18 位中英文名"
            className="w-full rounded-lg border border-[#5c4029] bg-[#130b07] px-3 py-1.5 text-xs text-[#f8eedc] placeholder-[#786149] focus:border-[#d9ad5b] focus:outline-none"
          />
        </div>

        <div>
          <label htmlFor="auth-password" className="mb-1 block text-[11px] font-medium text-[#cbb697]">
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
            className="w-full rounded-lg border border-[#5c4029] bg-[#130b07] px-3 py-1.5 text-xs text-[#f8eedc] placeholder-[#786149] focus:border-[#d9ad5b] focus:outline-none"
          />
        </div>

        {tab === 'register' && (
          <>
            <div>
              <label htmlFor="auth-catname" className="mb-1 block text-[11px] font-medium text-[#cbb697]">
                猫咪昵称（选填）
              </label>
              <input
                id="auth-catname"
                type="text"
                maxLength={14}
                value={catName}
                onChange={(e) => setCatName(e.target.value)}
                placeholder="如：橘座大当家"
                className="w-full rounded-lg border border-[#5c4029] bg-[#130b07] px-3 py-1.5 text-xs text-[#f8eedc] placeholder-[#786149] focus:border-[#d9ad5b] focus:outline-none"
              />
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between">
                <label htmlFor="auth-code" className="inline-flex items-center gap-1 text-[11px] font-medium text-[#dfc070]">
                  <KeyRound className="h-3 w-3" />
                  茶馆邀请码
                </label>
                {presetCodes.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setShowPresetCodes((v) => !v)}
                    className="inline-flex items-center gap-0.5 text-[10px] text-[#9b856b] hover:text-[#dfc070]"
                  >
                    体验码
                    <ChevronDown className={`h-3 w-3 transition-transform ${showPresetCodes ? 'rotate-180' : ''}`} />
                  </button>
                )}
              </div>
              <input
                id="auth-code"
                type="text"
                required
                value={inviteCode}
                onChange={(e) => setInviteCode(e.target.value.toUpperCase())}
                placeholder="输入茶馆注册码"
                className="w-full rounded-lg border border-[#c9a25c]/60 bg-[#130b07] px-3 py-1.5 font-num text-xs uppercase tracking-wider text-[#ffe29e] placeholder-[#786149] focus:border-[#f0c86d] focus:outline-none"
              />
              {showPresetCodes && presetCodes.length > 0 && (
                <div className="mt-1.5 flex flex-wrap gap-1 rounded-lg bg-[#130b07] p-2">
                  {presetCodes.map((c) => (
                    <button
                      key={c.code}
                      type="button"
                      disabled={c.used}
                      onClick={() => setInviteCode(c.code)}
                      className={`rounded border px-1.5 py-0.5 font-num text-[10px] ${
                        c.used
                          ? 'cursor-not-allowed border-[#3c2c20] text-[#6a5746] line-through'
                          : 'border-[#c9a25c]/45 bg-[#2a1b10] text-[#f5d58c] hover:bg-[#3f2818]'
                      }`}
                    >
                      {c.code}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </>
        )}

        {error && (
          <div role="alert" className="rounded-lg border border-[#c94a44]/55 bg-[#3a1615] px-3 py-1.5 text-xs text-[#ffb8b4]">
            {error}
          </div>
        )}

        <button
          type="submit"
          disabled={loading}
          className="th-btn-secondary w-full rounded-lg py-2 text-xs font-bold disabled:opacity-50"
        >
          {loading ? '正在处理...' : tab === 'register' ? '验证邀请码并入馆' : '登录茶馆'}
        </button>
      </form>
    </div>
  );
};
