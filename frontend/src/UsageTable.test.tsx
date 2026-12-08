// @vitest-environment jsdom
import {render,screen,within,cleanup} from '@testing-library/react';
import {afterEach,describe,it,expect} from 'vitest';
import {UsageTable} from './UsageTable';
afterEach(cleanup);
describe('recorded usage tables',()=>{
 it('calculates model shares from recorded counts and retains the underlying identifier',()=>{
  render(<UsageTable kind="model" usage={{'gemini-3.1-flash-lite':3,'gemini-3.6-flash':1}}/>);
  const row=screen.getByText('Gemini 3.1 Flash Lite').closest('tr')!;
  expect(within(row).getByText('3')).toBeTruthy();expect(within(row).getByText('75%')).toBeTruthy();
  const indicator=within(row).getByRole('progressbar') as HTMLProgressElement;
  expect(indicator.value).toBe(3);expect(indicator.max).toBe(4);
  expect(screen.getByText('Gemini 3.1 Flash Lite').title).toBe('gemini-3.1-flash-lite');
 });
 it('uses readable tool names and recomputes shares when telemetry refreshes',()=>{
  const {rerender}=render(<UsageTable kind="tool" usage={{retriever:2,conversion:2}}/>);
  expect(screen.getByText('Document Retriever')).toBeTruthy();expect(screen.getByText('Unit Conversion')).toBeTruthy();
  rerender(<UsageTable kind="tool" usage={{retriever:3,conversion:1}}/>);
  expect(within(screen.getByText('Unit Conversion').closest('tr')!).getByText('25%')).toBeTruthy();
 });
 it('shows an honest empty state without fabricated percentages',()=>{
  render(<UsageTable kind="tool" usage={{calculator:0}}/>);
  expect(screen.getByText('No recorded tool executions in this mode yet.')).toBeTruthy();expect(screen.queryByRole('progressbar')).toBeNull();
 });
});
it('excludes retired tools from active usage without changing recorded telemetry',()=>{
 const usage={object_detector:2,calculator:3,audio:1};
 render(<UsageTable kind="tool" usage={usage}/>);
 expect(screen.queryByText('Object Detector')).toBeNull();
 expect(within(screen.getByText('Calculator').closest('tr')!).getByText('75%')).toBeTruthy();
 expect(screen.getByText('Audio')).toBeTruthy();expect(usage.object_detector).toBe(2);
});
