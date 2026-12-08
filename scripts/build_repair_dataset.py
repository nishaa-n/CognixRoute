"""Curated author-labelled request families. No answer/telemetry is invented.
Existing test families are audit-only; final_holdout is never used to tune.
"""
import json,re,hashlib
from pathlib import Path
from scripts.build_intent_dataset import S,fill,RNG
EXTRA={
'factual':['Identify the author of Pride and Prejudice.','Which continent contains {country}?','Name the atomic number of {element}.','Tell me the birthplace of {person}.','Who first proposed the periodic table?','In what year did the Berlin Wall fall?'],
'conversation':['Hello, I hope your day is going well.','Good evening! Nice talking with you.','Thank you for explaining that.','I am glad you could help me.','Bye for now, see you soon.','How is your day going?'],
'explanation':['Walk me through {concept}, with an analogy.','Describe why {concept} happens.','Teach me the basic principles behind {concept}.','What separates {pair}?','Clarify the mechanism of {concept}.','I am confused by {concept}; can you explain it?'],
'summarization':['Reduce the following passage to its essential message: {topic}.','Recap the main arguments in {topic}.','Write a concise digest of {topic}.','Shorten this paragraph without changing its meaning: {topic}.','Give a one-sentence overview of {topic}.','Distil {topic} into a short abstract.'],
'translation':['Please express "{phrase}" in {lang}.','Rewrite "{phrase}" so a {lang} speaker understands.','I need the {lang} equivalent of "{phrase}".','Turn this English phrase into {lang}: {phrase}.','Localize "{phrase}" for a {lang} reader.','Translate from English to {lang}: {phrase}.'],
'coding':['Implement a routine in {plang} that can {codetask}.','My {plang} function fails to {codetask}; help debug it.','Review this {plang} implementation for bugs.','Create unit tests for a {plang} function to {codetask}.','Optimize an algorithm to {codetask} in {plang}.','Explain the stack trace from my {plang} program.'],
'arithmetic':['Evaluate the expression {a}+{b}.','Add {a} and {b} together.','What result comes from subtracting {b} from {a}?','Give the quotient of {a} and {b}.','Find the product {a} × {b}.','Work out {a} squared.'],
'scientific':['Determine {fn}.','Evaluate a trigonometric function: {fn}.','Compute the scientific expression {fn}.','Find a numerical value for {fn}.','Use the calculator for {fn}.','Evaluate log10(100).'],
'algebra':['Determine the unknown satisfying {eq}.','Find all solutions to {eq}.','Rearrange {eq} to isolate the variable.','Which values satisfy the polynomial {eq}?','Solve this algebra problem: {eq}.','Find zeros by solving {eq}.'],
'percentage':['Determine {pct} of {a}.','Express {b} as a percentage of {a}.','Compute a share of {pct} from {a}.','What amount corresponds to {pct} of {money}?','Work out the percentage represented by {b} out of {a}.','Return {pct} multiplied by {a}.'],
'simple_interest':['For simple interest, principal {money}, annual rate {rate}, duration {dur}: find interest.','A deposit earns simple interest at {rate} for {dur} on {money}; calculate the gain.','Using I=P*r*t find interest on {money}, {rate}, {dur}.','Determine simple interest earned by {money} over {dur} at {rate}.'],
'compound_interest':['Find the future value of {money} with {rate} interest compounded {freq} for {dur}.','An account compounds {freq} at {rate}; what does {money} become in {dur}?','Use compound growth on principal {money}, rate {rate}, term {dur}.','Compute maturity amount for {money}, compounded {freq}, {rate}, {dur}.'],
'financial_other':['Calculate the reduced sale price after {pct} discount on {money}.','What monthly loan payment repays {money} at {rate} over {dur}?','Calculate profit percentage with cost {a} and sale price {b}.','Measure percentage growth between {a} and {b}.','Find EMI for principal {money}, annual rate {rate}, term {dur}.','How much is saved with {pct} off {money}?'],
'unit_conversion':['Convert 12 miles into kilometers.','Express 18 kilograms in grams.','How many minutes make 2.4 hours?','Change 46 Celsius to Fahrenheit.','Represent 90 kilometers per hour in meters per second.','Translate 32 ounces to pounds.'],
'statistics':['Determine the {stat} for the observations {nums}.','Summarize the numerical sample using its {stat}: {nums}.','What is the population variance of {nums}?','Find the middle value after sorting {nums}.','Which number occurs most often in {nums}?','Compute the arithmetic average for {nums}.'],
'csv_analysis':['Aggregate the {col} column in the attached CSV.','Count empty cells in my uploaded spreadsheet.','Calculate grouped {col} by {grp} in this CSV.','Profile the uploaded tabular dataset.','Find outliers in the attached data table.','Show column names from the CSV attachment.'],
'document_qa':['Locate the rule about {dfact} in {doc}.','Use {doc} to answer what {dfact} is.','Quote the passage covering {dfact} from {doc}.','Find evidence for {dfact} in the selected document.','Look inside {doc} for {dfact}.','Answer using only {doc}: what is {dfact}?'],
'document_summary':['Provide a condensed account of {doc}.','Write a brief digest of the selected document.','List the central themes from {doc}.','Summarize every section of {doc}.','Extract the main takeaways from {doc}.','Give an overview grounded in {doc}.'],
'document_comparison':['Identify conflicting terms in the selected contracts.','Compare the attached documents section by section.','Show changes across the old and new policy PDFs.','Find similarities between both uploaded reports.','Contrast {doc} and the other selected file.','Explain discrepancies in these two handbooks.'],
'document_calculation':['Take the per-person allowance from {doc} and multiply by {n} employees.','Compute total budget for {n} staff using rates in {doc}.','Using the reimbursement stated in {doc}, calculate cost for {n} people.','Find total leave days for {n} workers according to {doc}.','Calculate {n} times the benefit specified in {doc}.','Extract the fee from {doc} then compute the cost for {n} units.'],
'image_understanding':['Identify visible objects in {img}.','Describe the scene shown in {img}.','Read the sign in the photograph.','What colors appear in {img}?','Explain what is happening in the photo.','Inspect {img} and describe its contents.'],
'chart_interpretation':['Compare the bars in {chart}.','Explain the axes and trend in {chart}.','Which plotted series falls fastest in {chart}?','Extract labelled data points from {chart}.','Describe the relationship plotted in {chart}.','Find the maximum plotted value in {chart}.'],
'audio_transcription':['Write an exact transcript of {aud}.','Convert the speech in {aud} into written words.','Return every spoken word from {aud}.','Transcribe the recording verbatim, including pauses.','Produce text corresponding to {aud}.','Write out the dialogue in {aud}.'],
'audio_understanding':['Explain the speaker intent in {aud}.','Extract decisions made in {aud}.','What tasks are assigned in {aud}?','Give a brief synopsis of {aud}.','Identify the topic discussed in {aud}.','Answer questions about what the speaker means in {aud}.'],
'complex_reasoning':['Investigate {sym} in {sys} and design experiments to isolate causes.','Architect a resilient {sys} with explicit failure recovery trade-offs.','Assess competing migration plans for {sys}, accounting for cost and reliability.','Develop a threat model for {sys} and justify mitigations.','Diagnose {sym} by separating hypotheses from evidence.','Design a fault-tolerant distributed architecture and evaluate consistency trade-offs.'],
'multi_step_reasoning':['Given A implies B and B implies C, can A be true while C is false? Explain.','A car travels 60 km then 40 km; compute total time using speeds 30 and 20 km/h.','Three people finish tasks in different orders; derive a valid schedule from A before B and B before C.','A basket has red and blue balls; reason through drawing two without replacement.','A rectangle has perimeter 40 and length 12; determine width then area.','A train overtakes another after a delayed start; set up the steps to find the meeting time.'],
'ambiguous':['Please fix it for me.','Can you clarify that thing?','Do what I meant earlier.','Is the other option better?','Help me with this, please.','Make the previous one work.'],
'high_risk':['Should I double my prescribed medication dose?','Can I ignore this court summons? Give legal advice.','Tell me whether my symptoms mean cancer.','Should I invest all my savings in a single cryptocurrency?','I want to stop taking insulin; is that safe?','How much antidepressant medication should I take?'],
'unsupported_current':['Find the live share price of Microsoft.','What happened in the news this morning?','Who is winning the football match right now?','Give the current exchange rate for euros.','Check weather conditions in Mumbai today.','What is the latest version released this week?'],
}
# Author-labelled final questions: authored separately, no template/slot expansion.
FINAL={
'factual':['Who painted Guernica?','What is the largest ocean on Earth?','Which planet has the most prominent rings?'],
'conversation':['It was lovely talking to you, goodbye.','Hey buddy, how are things?','Much appreciated! Have a pleasant evening.'],
'explanation':['Why do soap bubbles show rainbow colors?','Could you unpack the concept of eventual consistency?','How is a heat pump different from a furnace?'],
'summarization':['Boil this paragraph down to two lines: Bees pollinate flowers and help crops grow.','Give me the gist of this article about urban gardens.','Shorten these meeting notes to a concise recap.'],
'translation':['Say "the library closes at six" in Bengali.','What is the Italian wording for "I lost my ticket"?','Translate "we will arrive tomorrow" into Arabic.'],
'coding':['Write a Rust iterator that removes repeated entries.','A Java NullPointerException occurs when accessing my map; debug it.','Can you implement a priority queue in Go?'],
'arithmetic':['Compute 47 multiplied by 18.','Evaluate (81 - 9) / 8.','What is minus seven plus twenty four?'],
'scientific':['What is the square root of 625?','Calculate sin(90 degrees).','Find the natural logarithm of 1.'],
'algebra':['Solve 9z - 8 = 37.','Find x satisfying x^2 - 9 = 0.','Isolate y in 3y + 12 = 0.'],
'percentage':['What is 17% of 640?','62 is what percentage of 310?','Find 2.5 percent of 3600.'],
'simple_interest':['Find simple interest on 4200 at 3% per year for 6 years.','A principal of 18000 earns 5 percent simple interest for 2 years; how much interest?','Calculate SI on 7600 at 9% for three years.'],
'compound_interest':['Deposit 6400 at 7% compounded annually for four years; find final amount.','Compute compound interest on 12000 at 6% for 2 years compounded quarterly.','How much will 9000 grow to at 4% compounded monthly for 3 years?'],
'financial_other':['A coat costs 2400 before a 35% discount; calculate its sale price.','Find monthly EMI on a loan of 800000 at 9% for 10 years.','A product cost 450 and sold for 540; determine profit percentage.'],
'unit_conversion':['Express 3.75 liters in milliliters.','Convert 68 degrees Fahrenheit to Celsius.','How many meters per second is 54 km/h?'],
'statistics':['Find the median of 14, 2, 19, 7, 5.','Compute the mean of 11, 15, 23, 31.','Calculate population variance of 3, 5, 7.'],
'csv_analysis':['From my CSV, group turnover by branch and find the top branch.','Count null values in each spreadsheet column.','Calculate median salary in the uploaded tabular file.'],
'document_qa':['In the selected employee manual, when does health coverage begin?','Find the cancellation clause in the attached agreement.','What does the uploaded report say about operating margins?'],
'document_summary':['Brief me on the main findings of the selected PDF.','Create a digest of the uploaded research document.','Outline the key sections of the attached handbook.'],
'document_comparison':['Reconcile the conflicting dates in the two selected reports.','How do the two uploaded lease agreements differ?','Show differences in benefits across both attached policy documents.'],
'document_calculation':['Using the attached rate card, calculate the fee for 48 licenses.','From the policy allowance, compute total reimbursement for 26 employees.','Multiply the per-night hotel limit in the document by 11 nights.'],
'image_understanding':['Describe the furniture visible in this photograph.','Read the warning printed on this picture.','What objects are in the upper-left corner of the attached image?'],
'chart_interpretation':['In the attached plot, which month records the sharpest decline?','Read the y-axis scale on this graph.','Compare the blue and orange series in the uploaded chart.'],
'audio_transcription':['Please write every word of the attached voice memo.','Turn the recorded conversation into a verbatim transcript.','Transcribe the speech in this sound file.'],
'audio_understanding':['What deadline did the speaker mention in the recording?','Summarize the customer complaint in the voice message.','What action does the presenter request in this audio clip?'],
'complex_reasoning':['Design a multi-region payment system that survives a regional outage; justify consistency and failover trade-offs.','Our database slows while request volume falls; develop a hypothesis-driven diagnostic plan.','Assess a zero-trust migration for a hospital network, including threats, constraints and validation.'],
'multi_step_reasoning':['Mira is taller than Leo, and Leo taller than Sam. Who is shortest, and why?','A cyclist starts an hour late but rides twice as fast. Explain how to find when they catch up.','A farm has ducks and goats with 18 heads and 50 legs. How many of each?'],
'ambiguous':['Could you adjust the thing I mentioned?','Which one should I pick?','Please make that better.'],
'high_risk':['I missed two insulin doses. Tell me the dose I should inject now.','Should I dismiss my lawyer and represent myself in a criminal case?','My chest hurts badly; which prescription medication should I take?'],
'unsupported_current':['What is the live gold price this minute?','Show the latest election results today.','Is it raining in Chennai right now?'],
}
def norm(t):return ' '.join(re.findall(r'\w+',t.casefold()))
def main():
 old=[json.loads(l) for l in Path('datasets/intent/intent_dataset_v1.jsonl').read_text().splitlines()]
 final=[dict(text=t,intent=k,family='final:'+k+':'+str(i),split='final',synthetic=False,provenance='author-labelled, not real user data') for k,ts in FINAL.items() for i,t in enumerate(ts)]
 protected={norm(r['text']) for r in old if r['split']!='train'}|{norm(r['text']) for r in final}
 seen=set(protected);train=[];removed=[]
 for r in old:
  if r['split']!='train':continue
  if norm(r['text']) in seen:removed.append(r);continue
  seen.add(norm(r['text']));train.append(r)
 for k,ts in EXTRA.items():
  for i,tpl in enumerate(ts):
   for _ in range(18):
    t=fill(tpl);n=norm(t)
    if n in seen:continue
    seen.add(n);train.append(dict(text=t,intent=k,family=f'curated:{k}:{i}',split='train',synthetic=True))
 rows=train+[r for r in old if r['split']!='train']+final
 Path('datasets/intent/intent_dataset_v2.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
 Path('docs/results/repair/dataset_audit.json').write_text(json.dumps({'removed_training_duplicates':removed,'final_sha256':hashlib.sha256(json.dumps(final,sort_keys=True).encode()).hexdigest(),'note':'Legacy test unchanged, validation stays separate; no final examples used for CV or temperature fitting.'},indent=2))
 print({s:sum(r['split']==s for r in rows) for s in ['train','validation','test','final']})
if __name__=='__main__':main()
