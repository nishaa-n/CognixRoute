// @vitest-environment jsdom
import {render,screen,cleanup} from '@testing-library/react';
import {afterEach,expect,it} from 'vitest';
import {LearningEvaluation} from './LearningEvaluation';
afterEach(cleanup);
it('withholds classification and calibration graphs until their real steps complete',()=>{
 render(<LearningEvaluation model={{heldout:{accuracy:.8}}} routing={{calibration:{deployment_eligible:true}}} steps={{evaluate:{status:'Blocked'},calibrate:{status:'Blocked'}}}/>);
 expect(screen.queryByText('Independent classification evaluation')).toBeNull();
 expect(screen.queryByText('Confidence calibration evaluation')).toBeNull();
 expect(screen.queryByText('Training summary')).toBeNull();
});
it('shows measured sections only with successful evaluation and eligible calibration',()=>{
 render(<LearningEvaluation model={{heldout:{accuracy:.8},evaluation_report:{}}} routing={{candidate:{heldout:{policy_not_worse:true}},calibration:{deployment_eligible:true,test:{samples:20}}}} steps={{evaluate:{status:'Completed'},calibrate:{status:'Completed'}}}/>);
 expect(screen.getByText('Independent classification evaluation')).toBeTruthy();
 expect(screen.getByText('Confidence calibration evaluation')).toBeTruthy();
 expect(screen.queryByText('Training summary')).toBeNull();
});
it('classification summary keeps Metric and Measured without Target or Status',()=>{
 render(<LearningEvaluation model={{heldout:{accuracy:.8}}} routing={{candidate:{heldout:{policy_not_worse:true}}}} steps={{evaluate:{status:'Completed'}}}/>);
 expect(screen.getByRole('columnheader',{name:'Metric'})).toBeTruthy();expect(screen.getByRole('columnheader',{name:'Measured'})).toBeTruthy();
 expect(screen.queryByRole('columnheader',{name:'Target'})).toBeNull();expect(screen.queryByRole('columnheader',{name:'Status'})).toBeNull();
});
