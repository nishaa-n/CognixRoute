// @vitest-environment jsdom
import {render,screen,cleanup} from '@testing-library/react';
import {afterEach,expect,it} from 'vitest';
import {OfflineCandidateReport} from './OfflineCandidateReport';
afterEach(cleanup);
it('shows provisional results as measured without presenting them as production metrics',()=>{
 render(<OfflineCandidateReport candidate={{status:'Provisional',deployment_eligible:false,production_active:false,pending_review_labels:12,targets:{intent_category:{training:{accuracy:.9},validation:{accuracy:.7,macro_f1:.6},testing:{accuracy:.65,macro_f1:.55}}}}}/>);
 expect(screen.getByText(/Not deployment eligible/)).toBeTruthy();
 expect(screen.getByText('65.00% / 0.5500')).toBeTruthy();expect(screen.queryByRole('button',{name:/activate/i})).toBeNull();
});
