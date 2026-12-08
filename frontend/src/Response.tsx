import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeSanitize, { defaultSchema } from 'rehype-sanitize';
import rehypeKatex from 'rehype-katex';
import rehypeHighlight from 'rehype-highlight';
import 'katex/dist/katex.min.css';

// Sanitize before KaTeX: allow only the math marker classes, never model HTML.
const schema = {
  ...defaultSchema,
  attributes: {
    ...defaultSchema.attributes,
    code: [...(defaultSchema.attributes?.code || []), ['className', /^language-./, 'math-inline', 'math-display']],
  },
};
export function normalizeMath(text: string) {
  // Leave fenced and inline code intact. Single dollars remain currency;
  // inline mathematics uses explicit LaTeX delimiters to avoid ambiguity.
  return text.split(/(```[\s\S]*?```|`[^`\n]*`)/g).map((part, i) => i % 2 ? part : part
    .replace(/\\\[([\s\S]*?)\\\]/g, (_, math: string) => '\n$$\n' + math + '\n$$\n')
    .replace(/\\\(([\s\S]*?)\\\)/g, (_, math: string) => '$$' + math + '$$')
    .replace(/(?<![\\$])\$([^$\n]+)\$(?!\d)/g, (full, math: string) => /[\\^_=+*/<>]|^[A-Za-z][A-Za-z0-9{} ]*$/.test(math) ? '$$' + math + '$$' : full)
    .replace(/^⸻$/gm, '---')).join('');
}
export function Response({ text }: { text: string }) {
  return <div className="rendered-response"><ReactMarkdown
    remarkPlugins={[remarkGfm, [remarkMath, { singleDollarTextMath: false }]]}
    rehypePlugins={[[rehypeSanitize, schema], [rehypeKatex, { throwOnError: false, trust: false, strict: 'warn' }], rehypeHighlight]}
    components={{
      table: ({ children }) => <div className="response-table"><table>{children}</table></div>,
      a: ({ children, href }) => <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>,
    }}
  >{normalizeMath(text)}</ReactMarkdown></div>;
}
export function verificationLabel(status?: string) {
  return ({ deterministically_verified: 'Deterministically verified', model_verified: 'Model verified', evidence_supported: 'Source verified', incomplete: 'Incomplete response', failed: 'Verification failed', verification_failed: 'Verification failed' } as Record<string, string>)[status || ''] || 'Not independently verified';
}
