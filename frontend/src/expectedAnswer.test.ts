import {expect,it} from 'vitest';
import {expectedAnswer} from './expectedAnswer';
it('formats expected values and leaves evaluator data intact',()=>{
 const expected={type:'numeric',value:5000,unit:'m',tolerance:.01};
 expect(expectedAnswer(expected,{})).toBe('5,000 m');expect(expected.tolerance).toBe(.01);
 expect(expectedAnswer({type:'numeric',value:156},{})).toBe('156');
 expect(expectedAnswer({value:23466.4},{category:'financial',prompt:'Compound interest on ₹50,000'})).toBe('₹23,466.40');
 expect(expectedAnswer({type:'text',accept:['Paris','PARIS']},{})).toContain('Paris; PARIS');
});
