// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import { Response } from './Response';
afterEach(cleanup);
describe('response rendering', () => {
  it('renders comparison tables in a scroll container', () => {
    const { container } = render(<Response text={'| Feature | One | Two |\n| --- | --- | --- |\n| Ordering | Yes | No |'} />);
    expect(screen.getByRole('table').parentElement?.className).toBe('response-table');
    expect(container.querySelectorAll('th').length).toBe(3);
  });
  it('renders inline and block mathematics without treating currency as math', () => {
    const { container } = render(<Response text={'Costs $50 and $100. Formula \\(\\frac{a}{b}\\).\n\n\\[x^2 + \\sqrt{y}\\]'} />);
    expect(container.querySelectorAll('.katex').length).toBe(2);
    expect(container.textContent).toContain('Costs $50 and $100.');
  });
  it('blocks generated HTML and unsafe links while preserving code', () => {
    const { container } = render(<Response text={'<script>alert(1)</script>\n\n[bad](javascript:alert%281%29)\n\n`\\(x\\)`'} />);
    expect(container.querySelector('script')).toBeNull();
    expect((container.querySelector('a')?.getAttribute('href') || '')).not.toMatch(/^javascript:/);
    expect(screen.getByText('\\(x\\)')).toBeTruthy();
  });
  it('renders a complete probability fixture and keeps the final percentage', () => {
    const { container } = render(<Response text={String.raw`### Given
Three independent servers; failure probability 0.10.
### Formula
\[P(X=k)=\binom{3}{k}(0.1)^k(0.9)^{3-k}\]
### Calculation
\[P(X\ge2)=3(0.1)^2(0.9)+(0.1)^3=0.028\]
**Final answer:** 2.8%`} />);
    expect(container.querySelectorAll('.katex').length).toBe(2);
    expect(container.textContent).toContain('2.8%');
    expect(container.querySelector('.katex-error')).toBeNull();
  });
  it('renders conventional inline math and syntax highlighted code', () => {
    const { container } = render(<Response text={'Inline $x^2$ and currency $50.\n\n```python\nprint(42)\n```'} />);
    expect(container.querySelector('.katex')).toBeTruthy();
    expect(container.querySelector('.hljs')).toBeTruthy();
    expect(container.textContent).toContain('currency $50.');
  });

});
