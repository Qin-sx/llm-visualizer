/**
 * SVG 里没有自动折行：先把文本按估算折好行，再逐行落笔。
 *
 * 两个坑：
 *  - 不能逐字硬断（`mechanism.json` 会被劈成 `mechani|sm.json`）：先把「一串非中文」
 *    当一个词，只有这个词自己就超宽时才退回逐字断。
 *  - 标点不能落在行首（`，才更新` 这种）：命中小括号/逗号/句号……时不换行，
 *    允许这一行微微超宽，把标点留在上一行。
 *
 * 中文按 1 字 ≈ 1 个 fontSize 估宽，其余按 0.56 倍；只做「别溢出」的保守估计。
 */
const WIDE = /[\u2e80-\u9fff\u3000-\u303f\uff00-\uffef\u2014\u2192\u21ba]/;
const NO_START = '、。，．；：！？）］｝〉》」』】…·’”,;:!?)]}';

function charWidth(ch: string, fs: number): number {
	return WIDE.test(ch) ? fs : fs * 0.56;
}
function runWidth(token: string, fs: number): number {
	let w = 0;
	for (const ch of token) w += charWidth(ch, fs);
	return w;
}
function tokenize(text: string, fs: number, max: number): string[] {
	const out: string[] = [];
	let latin = '';
	const flush = () => {
		if (!latin) return;
		// 单个词本身就超宽时，只能退回逐字断
		if (runWidth(latin, fs) > max) out.push(...Array.from(latin));
		else out.push(latin);
		latin = '';
	};
	for (const ch of text) {
		if (WIDE.test(ch) || ch === ' ') {
			flush();
			out.push(ch);
		} else {
			latin += ch;
		}
	}
	flush();
	return out;
}
export function wrap(text: string, fs: number, max: number): string[] {
	const out: string[] = [];
	let line = '';
	let used = 0;
	const flush = () => {
		const trimmed = line.replace(/\s+$/, '');
		if (trimmed) out.push(trimmed);
		line = '';
		used = 0;
	};
	for (const token of tokenize(text, fs, max)) {
		if (token === ' ' && !line) continue;
		const w = runWidth(token, fs);
		if (used + w > max && line && !NO_START.includes(token[0])) flush();
		line += token;
		used += w;
	}
	flush();
	return out;
}
