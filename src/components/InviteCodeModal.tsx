import React, { useEffect, useState } from 'react';
import { api } from '../services/api';
import type { InviteCodeInfo } from '../shared/types';
import { KeyRound, Plus, Copy, Check, X } from 'lucide-react';

interface InviteCodeModalProps {
  onClose: () => void;
}

export const InviteCodeModal: React.FC<InviteCodeModalProps> = ({ onClose }) => {
  const [codes, setCodes] = useState<InviteCodeInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [copiedCode, setCopiedCode] = useState<string | null>(null);

  useEffect(() => {
    api
      .getAllCodes()
      .then((res) => setCodes(res.codes))
      .finally(() => setLoading(false));
  }, []);

  const handleGenerate = async () => {
    const res = await api.generateCode();
    setCodes(res.codes);
  };

  const handleCopy = (code: string) => {
    navigator.clipboard?.writeText(code).catch(() => {});
    setCopiedCode(code);
    setTimeout(() => setCopiedCode(null), 1500);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
      <div className="w-full max-w-lg rounded-xl border border-[#c9a25c]/50 bg-[#20140d] p-5 shadow-2xl">
        <div className="mb-4 flex items-center justify-between border-b border-[#4c3422] pb-3">
          <div className="flex items-center gap-2">
            <KeyRound className="h-5 w-5 text-[#e4be70]" />
            <h2 className="font-display text-lg font-bold text-[#f7ead3]">茶馆注册码管理</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭注册码管理"
            className="rounded-lg p-1.5 text-[#bda584] hover:bg-[#352216] hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="mb-4 flex items-center justify-between">
          <p className="text-xs text-[#bfa786]">新玩家注册时必须填写未使用的注册码。您可以随时生成新码分享给牌友。</p>
          <button
            type="button"
            onClick={handleGenerate}
            className="ml-3 inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-[#9c2b22] px-3 py-1.5 text-xs font-semibold text-[#fdf2dc] hover:bg-[#b5352b] whitespace-nowrap"
          >
            <Plus className="h-3.5 w-3.5" />
            生成新注册码
          </button>
        </div>

        <div className="teahouse-scroll max-h-72 space-y-2 overflow-y-auto pr-1">
          {loading ? (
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
      </div>
    </div>
  );
};
