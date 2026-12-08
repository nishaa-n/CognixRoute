import {expect,it} from 'vitest';
import {removedImageCase} from './benchmarkEligibility';
import {benchmarkPoints} from './ExecutionGraphs';
import {historicalPerformance} from './HistoricalPerformance';
it('excludes retired image cases and retains audio in both comparisons',()=>{
 const rows=['vision','audio_transcription'].flatMap(category=>['adaptive','fixed'].map(arm=>({case_id:category,category,arm,prompt:category,status:'completed',correct:true,duration_ms:12})));
 expect(removedImageCase({attachments:['photo.PNG']})).toBe(true);
 expect(removedImageCase({category:'document_qa'})).toBe(false);
 expect(benchmarkPoints({rows})).toHaveLength(1);
 expect(historicalPerformance([{mode:'live',rows}], 'live').points).toHaveLength(1);
 expect(rows).toHaveLength(4);
});
