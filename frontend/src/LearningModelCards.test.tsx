// @vitest-environment jsdom
import { render, screen, cleanup, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import { LearningModelCards } from './LearningModelCards';
afterEach(cleanup);
describe('learning model presentation',()=>{
 it('formats actual supplied metrics and separates counts and versions',()=>{
  render(<LearningModelCards mode="live" providerMode="HYBRID_FREE" model={{loaded:true,algorithm:'word/character TF-IDF + svm, group-stratified CV, validation temperature scaling',heldout:{accuracy:.9634567,macro_f1:.9576349},training_samples:2341,evaluation_samples:87,model_version:'model-v2',dataset_version:'data-v3',evaluation_report:{calibration:{method:'temperature scaling'},caveat:'Independent labels; not answer accuracy.'}}} routing={{candidate:{training_samples:18,validation_samples:9,provider_mode:'HYBRID_FREE',validated:true,heldout:{cases:6}},active:{provider_mode:'HYBRID_FREE'}}}/>);
  const classifier=within(screen.getByRole('region',{name:'Intent classification model'}));
  expect(classifier.getByText('96.35%')).toBeTruthy();
  expect(classifier.getByText('0.9576')).toBeTruthy();
  expect(classifier.queryByText('Training examples')).toBeNull();
  expect(screen.getByRole('region',{name:'Confidence calibration'})).toBeTruthy();
  expect(screen.queryByRole('button',{name:/Export training results/i})).toBeNull();
  expect(within(screen.getByRole('region',{name:'Routing policy'})).getAllByText('Active').length).toBeGreaterThan(0);
 });
 it('does not invent missing measurements or claim an unevaluated candidate passed',()=>{
  render(<LearningModelCards mode="sandbox" providerMode="LOCAL_ONLY" model={{loaded:false}} routing={{candidate:{training_samples:0}}}/>);
  expect(screen.getAllByText('Unavailable').length).toBeGreaterThan(0);
  expect(screen.getByText('Trained')).toBeTruthy();
  expect(screen.getByText('Pending')).toBeTruthy();
  expect(screen.queryByText('Passed')).toBeNull();
 });
});
