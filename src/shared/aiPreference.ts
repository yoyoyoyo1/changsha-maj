/** 将服务端保留四位小数的动作偏好转为百分比，边界用区间表示，避免把舍入值当作确定结论。 */
export function formatPolicyPreference(prob: number): string {
  if (!Number.isFinite(prob) || prob < 0 || prob > 1) return '—';
  if (prob < 0.0001) return '<0.01%';
  if (prob > 0.9999) return '>99.99%';
  return `${Number((prob * 100).toFixed(2))}%`;
}
