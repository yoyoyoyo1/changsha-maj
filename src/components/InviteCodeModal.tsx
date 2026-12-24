import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { api } from '../services/api';
import type { AdminUserSummary, InviteCodeInfo } from '../shared/types';
import {
  Check,
  Copy,
  KeyRound,
  Lock,
  Plus,
  RefreshCw,
  Shield,
  Users,
  X,
} from './icons';

interface InviteCodeModalProps {
  onClose: () => void;
  isAdmin?: boolean;
  initialTab?: 'codes' | 'users';
}

function generateTempPassword(length = 8): string {
  const alphabet = 'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789';
  const bytes = new Uint8Array(length);
  if (typeof crypto !== 'undefined' && crypto.getRandomValues) {
    crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < length; i++) {
      bytes[i] = Math.floor(Math.random() * 256);
    }
  }
  let out = '';
  for (let i = 0; i < length; i++) {
    out += alphabet[bytes[i] % alphabet.length];
  }
  return out;
}

function formatDateShort(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${d.getFullYear()}-${m}-${day}`;
}

export const InviteCodeModal: React.FC<InviteCodeModalProps> = ({
  onClose,
  isAdmin = false,
  initialTab = 'codes',
}) => {
  const [activeTab, setActiveTab] = useState<'codes' | 'users'>(
    isAdmin && initialTab === 'users' ? 'users' : 'codes',
  );

  // Invite codes state
  const [codes, setCodes] = useState<InviteCodeInfo[]>([]);
  const [codesLoading, setCodesLoading] = useState(true);
  const [codesError, setCodesError] = useState<string | null>(null);
  const [copiedCode, setCopiedCode] = useState<string | null>(null);

  // Admin users & password reset state
  const [users, setUsers] = useState<AdminUserSummary[]>([]);
  const [usersLoading, setUsersLoading] = useState(false);
  const [usersError, setUsersError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [resettingUserId, setResettingUserId] = useState<string | null>(null);
  const [newPasswordInput, setNewPasswordInput] = useState('');
  const [resetSubmitting, setResetSubmitting] = useState(false);
  const [resetError, setResetError] = useState<string | null>(null);
  const [lastResetResult, setLastResetResult] = useState<{
    userId: string;
    username: string;
    password: string;
    revokedSessions: number;
  } | null>(null);
  const [copiedResetPwd, setCopiedResetPwd] = useState(false);

  useEffect(() => {
    let alive = true;
    api
      .getAllCodes()
      .then((res) => {
        if (alive) setCodes(res.codes);
      })
      .catch((err) => {
        if (alive) setCodesError(err instanceof Error ? err.message : '读取注册码失败');
      })
      .finally(() => {
        if (alive) setCodesLoading(false);
      });
    return () => {
      alive = false;
    };
  }, []);

  const loadAdminUsers = useCallback(async () => {
    if (!isAdmin) return;
    setUsersLoading(true);
    setUsersError(null);
    try {
      const res = await api.getAdminUsers();
      setUsers(res.users);
    } catch (err) {
      setUsersError(err instanceof Error ? err.message : '读取玩家列表失败');
    } finally {
      setUsersLoading(false);
    }
  }, [isAdmin]);

  useEffect(() => {
    if (isAdmin && activeTab === 'users') {
      void loadAdminUsers();
    }
  }, [isAdmin, activeTab, loadAdminUsers]);

  const filteredUsers = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return users;
    return users.filter(
      (u) =>
        u.username.toLowerCase().includes(q) ||
        u.catName.toLowerCase().includes(q) ||
        u.id.toLowerCase().includes(q),
    );
  }, [users, searchQuery]);

  const handleGenerate = async () => {
    setCodesError(null);
    try {
      const res = await api.generateCode();
      setCodes(res.codes);
    } catch (err) {
      setCodesError(err instanceof Error ? err.message : '生成注册码失败');
    }
  };

  const handleCopy = (code: string) => {
    navigator.clipboard?.writeText(code).catch(() => {});
    setCopiedCode(code);
    setTimeout(() => setCopiedCode(null), 1500);
  };

  const handleOpenReset = (userId: string) => {
    setResettingUserId(userId);
    setNewPasswordInput('');
    setResetError(null);
  };

  const handleCancelReset = () => {
    setResettingUserId(null);
    setNewPasswordInput('');
    setResetError(null);
  };

  const handleFillRandomPassword = () => {
    setNewPasswordInput(generateTempPassword(8));
    setResetError(null);
  };

  const handleSubmitReset = async (e: React.FormEvent, target: AdminUserSummary) => {
    e.preventDefault();
    if (newPasswordInput.length < 4 || newPasswordInput.length > 64) {
      setResetError('新密码长度需在 4 至 64 位之间');
      return;
    }
    setResetSubmitting(true);
    setResetError(null);
    try {
      const res = await api.resetUserPassword(target.id, newPasswordInput);
      setLastResetResult({
        userId: target.id,
        username: res.user.username,
        password: newPasswordInput,
        revokedSessions: res.revokedSessions,
      });
      setCopiedResetPwd(false);
      setResettingUserId(null);
      setNewPasswordInput('');
    } catch (err) {
      setResetError(err instanceof Error ? err.message : '重置密码失败');
    } finally {
      setResetSubmitting(false);
    }
  };

  const handleCopyResetPassword = (password: string) => {
    navigator.clipboard?.writeText(password).catch(() => {});
    setCopiedResetPwd(true);
    setTimeout(() => setCopiedResetPwd(false), 1800);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4"
      role="dialog"
      aria-modal="true"
      aria-label={isAdmin ? '茶馆注册码与账号管理' : '茶馆注册码管理'}
    >
      <div className="w-full max-w-xl rounded-xl border border-[#c9a25c]/50 bg-[#20140d] p-5 shadow-2xl">
        <div className="mb-4 flex items-center justify-between border-b border-[#4c3422] pb-3">
          <div className="flex items-center gap-2">
            {activeTab === 'users' ? (
              <Shield className="h-5 w-5 text-[#e4be70]" />
            ) : (
              <KeyRound className="h-5 w-5 text-[#e4be70]" />
            )}
            <h2 className="font-display text-lg font-bold text-[#f7ead3]">
              {isAdmin ? '茶馆管理中心' : '茶馆注册码管理'}
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭管理弹窗"
            className="rounded-lg p-1.5 text-[#bda584] hover:bg-[#352216] hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {isAdmin && (
          <div className="mb-4 flex gap-2 border-b border-[#3a2618] pb-3" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'codes'}
              onClick={() => setActiveTab('codes')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                activeTab === 'codes'
                  ? 'bg-[#8f271f] text-[#fdf2dc] shadow-sm'
                  : 'border border-[#4a3322] bg-[#160d08] text-[#cbb38e] hover:text-[#f7ead3]'
              }`}
            >
              <KeyRound className="h-3.5 w-3.5" />
              注册码管理
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'users'}
              onClick={() => setActiveTab('users')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                activeTab === 'users'
                  ? 'bg-[#8f271f] text-[#fdf2dc] shadow-sm'
                  : 'border border-[#4a3322] bg-[#160d08] text-[#cbb38e] hover:text-[#f7ead3]'
              }`}
            >
              <Users className="h-3.5 w-3.5" />
              玩家账号与重置密码
            </button>
          </div>
        )}

        {activeTab === 'codes' ? (
          <>
            <div className="mb-4 flex items-center justify-between">
              <p className="text-xs text-[#bfa786]">
                新玩家注册时必须填写未使用的注册码。您可以随时生成新码分享给牌友。
              </p>
              <button
                type="button"
                onClick={handleGenerate}
                className="ml-3 inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-[#9c2b22] px-3 py-1.5 text-xs font-semibold text-[#fdf2dc] hover:bg-[#b5352b] whitespace-nowrap"
              >
                <Plus className="h-3.5 w-3.5" />
                生成新注册码
              </button>
            </div>

            {codesError && (
              <div className="mb-3 rounded-lg border border-[#a94238]/60 bg-[#3a1613] px-3 py-2 text-xs text-[#f5b6b0]">
                {codesError}
              </div>
            )}

            <div className="teahouse-scroll max-h-72 space-y-2 overflow-y-auto pr-1">
              {codesLoading ? (
                <div className="py-8 text-center text-sm text-[#9c8468]">正在读取注册码列表...</div>
              ) : (
                codes.map((c) => (
                  <div
                    key={c.code}
                    className="flex items-center justify-between rounded-lg border border-[#442e1e] bg-[#160d08] px-3.5 py-2.5"
                  >
                    <div className="flex items-center gap-3">
                      <span className="font-mono text-sm font-bold tracking-wider text-[#f7d88b]">
                        {c.code}
                      </span>
                      <span className="text-xs text-[#a99274]">
                        {c.isPreset ? '预置测试码' : '新生成'}
                      </span>
                    </div>
                    <div className="flex items-center gap-2.5">
                      {c.used ? (
                        <span className="text-xs text-[#9c7868]">
                          已使用 · {c.usedBy || '茶客'}
                        </span>
                      ) : (
                        <>
                          <span className="text-xs font-medium text-[#79c496]">可用</span>
                          <button
                            type="button"
                            onClick={() => handleCopy(c.code)}
                            aria-label={`复制注册码 ${c.code}`}
                            className="rounded border border-[#6e5032] px-2 py-1 text-xs text-[#edd8b2] hover:bg-[#312014]"
                          >
                            {copiedCode === c.code ? (
                              <Check className="h-3.5 w-3.5 text-[#79c496]" />
                            ) : (
                              <Copy className="h-3.5 w-3.5" />
                            )}
                          </button>
                        </>
                      )}
                    </div>
                  </div>
                ))
              )}
            </div>
          </>
        ) : (
          <div>
            <div className="mb-3 flex items-center gap-2">
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                aria-label="搜索玩家账号"
                placeholder="搜索用户名或猫咪昵称..."
                className="flex-1 rounded-lg border border-[#523a26] bg-[#140c07] px-3 py-1.5 text-xs text-[#f7ead3] placeholder-[#866f56] focus:border-[#d8b062] focus:outline-none"
              />
              <button
                type="button"
                onClick={() => void loadAdminUsers()}
                disabled={usersLoading}
                aria-label="刷新玩家列表"
                className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-[#5b412a] bg-[#2a1a10] px-2.5 py-1.5 text-xs text-[#e8d4b4] hover:border-[#d8b062] disabled:opacity-50"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${usersLoading ? 'animate-spin' : ''}`} />
                刷新
              </button>
            </div>

            {lastResetResult && (
              <div className="mb-3 rounded-lg border border-[#4e8a64]/70 bg-[#13261b] px-3.5 py-2.5 text-xs text-[#c9ebd6]">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    已重置 <strong className="text-[#f7ead3]">{lastResetResult.username}</strong>{' '}
                    的密码：
                    <span className="ml-1.5 rounded bg-[#0c1a12] px-2 py-0.5 font-mono font-bold tracking-wider text-[#f7d88b]">
                      {lastResetResult.password}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleCopyResetPassword(lastResetResult.password)}
                    className="inline-flex items-center gap-1 rounded border border-[#589970] px-2 py-1 text-[11px] font-medium text-[#d7f5e2] hover:bg-[#1c3827]"
                  >
                    {copiedResetPwd ? (
                      <>
                        <Check className="h-3 w-3 text-[#79c496]" />
                        已复制
                      </>
                    ) : (
                      <>
                        <Copy className="h-3 w-3" />
                        复制新密码
                      </>
                    )}
                  </button>
                </div>
                <p className="mt-1 text-[11px] text-[#95c4a6]">
                  已使该账号原有 {lastResetResult.revokedSessions} 个登录会话失效，请将新密码发给玩家重新登录。
                </p>
              </div>
            )}

            {usersError && (
              <div className="mb-3 rounded-lg border border-[#a94238]/60 bg-[#3a1613] px-3 py-2 text-xs text-[#f5b6b0]">
                {usersError}
              </div>
            )}

            <div className="teahouse-scroll max-h-80 space-y-2 overflow-y-auto pr-1">
              {usersLoading ? (
                <div className="py-8 text-center text-sm text-[#9c8468]">正在读取玩家列表...</div>
              ) : filteredUsers.length === 0 ? (
                <div className="py-8 text-center text-sm text-[#9c8468]">
                  {searchQuery.trim() ? '未找到匹配的注册玩家' : '暂无已注册玩家账号'}
                </div>
              ) : (
                filteredUsers.map((u) => {
                  const isEditing = resettingUserId === u.id;
                  return (
                    <div
                      key={u.id}
                      className="rounded-lg border border-[#442e1e] bg-[#160d08] px-3.5 py-2.5"
                    >
                      <div className="flex items-center justify-between gap-3">
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="truncate text-sm font-bold text-[#f7ead3]">
                              {u.username}
                            </span>
                            {u.isAdmin && (
                              <span className="rounded bg-[#5c2a1b] px-1.5 py-0.5 text-[10px] font-semibold text-[#f3ca7d]">
                                管理员
                              </span>
                            )}
                            <span className="rounded bg-[#261a12] px-1.5 py-0.5 text-[10px] text-[#b49c7e]">
                              {u.authType === 'firebase' ? 'Google 云端' : '本地密码'}
                            </span>
                          </div>
                          <div className="mt-0.5 text-[11px] text-[#9f896d]">
                            猫咪：{u.catName} · {u.stats.gamesPlayed} 局 / {u.stats.wins} 胜 /{' '}
                            {u.stats.totalScore >= 0 ? `+${u.stats.totalScore}` : u.stats.totalScore} 分
                            {formatDateShort(u.createdAt) ? ` · ${formatDateShort(u.createdAt)}` : ''}
                          </div>
                        </div>

                        {u.authType === 'local' ? (
                          <button
                            type="button"
                            onClick={() => (isEditing ? handleCancelReset() : handleOpenReset(u.id))}
                            aria-label={`重置 ${u.username} 的密码`}
                            className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-[#6e5032] bg-[#26180f] px-2.5 py-1.5 text-xs font-medium text-[#f2dcb5] hover:border-[#d8b062] hover:bg-[#332014]"
                          >
                            <Lock className="h-3.5 w-3.5 text-[#e4be70]" />
                            {isEditing ? '收起' : '重置密码'}
                          </button>
                        ) : (
                          <span className="shrink-0 text-[11px] text-[#8d7960]">无需本地密码</span>
                        )}
                      </div>

                      {isEditing && (
                        <form
                          onSubmit={(e) => void handleSubmitReset(e, u)}
                          className="mt-2.5 border-t border-[#332115] pt-2.5"
                        >
                          <div className="flex flex-wrap items-center gap-2">
                            <input
                              type="text"
                              value={newPasswordInput}
                              onChange={(e) => {
                                setNewPasswordInput(e.target.value);
                                setResetError(null);
                              }}
                              aria-label={`为 ${u.username} 设置新密码`}
                              placeholder="输入 4-64 位新密码"
                              maxLength={64}
                              autoComplete="new-password"
                              className="min-w-[150px] flex-1 rounded-lg border border-[#5b412a] bg-[#0f0905] px-2.5 py-1.5 font-mono text-xs text-[#f7ead3] placeholder-[#7f6951] focus:border-[#d8b062] focus:outline-none"
                            />
                            <button
                              type="button"
                              onClick={handleFillRandomPassword}
                              className="rounded-lg border border-[#5b412a] bg-[#24160e] px-2.5 py-1.5 text-xs text-[#e3cca4] hover:border-[#d8b062]"
                            >
                              随机生成
                            </button>
                            <button
                              type="submit"
                              disabled={resetSubmitting}
                              className="rounded-lg bg-[#9c2b22] px-3 py-1.5 text-xs font-semibold text-[#fdf2dc] hover:bg-[#b5352b] disabled:opacity-50"
                            >
                              {resetSubmitting ? '重置中...' : '确认重置'}
                            </button>
                            <button
                              type="button"
                              onClick={handleCancelReset}
                              className="rounded-lg px-2 py-1.5 text-xs text-[#a89072] hover:text-white"
                            >
                              取消
                            </button>
                          </div>
                          {resetError && (
                            <p className="mt-1.5 text-xs text-[#f59c94]">{resetError}</p>
                          )}
                        </form>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
