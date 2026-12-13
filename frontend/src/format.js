// Small formatting helpers shared by panels.
export const fmt = (v, digits = 1, unit = '') =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : `${Number(v).toFixed(digits)}${unit ? ` ${unit}` : ''}`

export const signed = (v, digits = 1) =>
  v === null || v === undefined ? '' : `${v > 0 ? '+' : v < 0 ? '−' : '±'}${Math.abs(v).toFixed(digits)}`

// Everyday size comparisons for the family explanation (approximate).
export function sizeComparison(mm) {
  if (mm < 3) return 'about the width of a grain of rice'
  if (mm < 5) return 'about the size of a lentil'
  if (mm < 8) return 'about the size of a pea'
  if (mm < 12) return 'about the size of a blueberry'
  return 'about the size of a grape'
}
