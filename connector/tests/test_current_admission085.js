const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('fs'),path=require('path');
const read=n=>fs.readFileSync(path.join(__dirname,'..',n),'utf8');
const origin='https://mock.invalid',mrn='0000001',day='2026-12-17';
async function probe(basic,hint='',verified='',summary='',ctxArg=null){
 let now=0,after=false;
 const old={readyState:'complete',location:{origin},getElementById:()=>null};
 const basicEl={innerText:basic,querySelectorAll:()=>[]};
 const root={innerText:basic+'\n'+summary,querySelector:()=>basicEl,querySelectorAll:sel=>sel.includes('TableDischargeSummary')&&summary?[{id:'TableDischargeSummary1',innerText:summary}]:[]};
 const doc={readyState:'complete',location:{origin},getElementById:()=>root};
 const item={type:'Admission',hint,el:{click(){after=true}},signature:'unique'};
 class Clock extends Date{static now(){return now;}}
 const ctx={Date:Clock,location:{origin},document:{getElementById:()=>({contentDocument:after?doc:old})},setTimeout:fn=>{now+=250;fn();},__clinicalTimeline040:{mrn,items:[item],collect:()=>[item]}};
 vm.createContext(ctx);vm.runInContext(read('timeline.js'),ctx);return ctx.readTimelineEvent(origin,mrn,0,verified,ctxArg);
}
(async()=>{
 const cases=[
  ['exact verified admission','MRN: '+mrn+'\n入院日期:2026/12/17\n出院日期:',day,'','',day],
  ['ward date from unique tooltip','MRN: '+mrn+'\n出院日期:—','',day,'',day],
  ['missing admission and date','MRN: '+mrn+'\n出院日期:—','','','','timeline_no_completed_discharge'],
  ['unparseable admission date','MRN: '+mrn+'\n入院日期:2026/99/17\n出院日期:—','',day,'','timeline_no_completed_discharge'],
  ['explicit ongoing with draft','MRN: '+mrn+'\n住院日期:2026/12/17\n出院日期:尚未出院','',day,'draft',day],
  ['blank end and draft','MRN: '+mrn+'\n入院日期:2026/12/17\n出院日期:\n醫師: mock','',day,'draft',day],
  ['malformed nonempty end','MRN: '+mrn+'\n入院日期:2026/12/17\n出院日期:2026/99/99','',day,'','timeline_no_completed_discharge'],
  ['wrong patient','MRN: 0000002\n入院日期:2026/12/17\n出院日期:',day,'','','timeline_patient_mismatch'],
  ['conflicting event date','MRN: '+mrn+'\n入院日期:2026/12/17\n出院日期:','2026/12/16','2026-12-16','','timeline_no_completed_discharge'],
  ['actual discharge without summary','MRN: '+mrn+'\n入院日期:2026/11/17\n出院日期:2026/11/18','','','','timeline_no_completed_discharge'],
 ];
 for(const [name,...args] of cases){const expected=args.pop();const r=await probe(...args);assert.equal(r.ongoingAdmission||r.code,expected,name);}
 const first={first:true,wardDate:day,today:'2026-12-18'};
 const firstCases=[
  ['same line following label','MRN: '+mrn+'\n入院日期:2026/12/17 出院日期: 主治醫師: mock','','','',first,day],
  ['known ward fallback','MRN: '+mrn+'\n出院日期: 未出院','','','',first,day],
  ['scheduled/future discharge without completed note','MRN: '+mrn+'\n入院日期:2026/12/17 出院日期:9999/12/31','','','',first,day],
  ['today with no completed discharge note','MRN: '+mrn+'\n入院日期:2026/12/17 出院日期:2026/12/18','','','',first,day],
  ['no dates available','MRN: '+mrn+'\n無出院病摘','','','',{...first,wardDate:''},'undated'],
  ['historical discharge missing note','MRN: '+mrn+'\n入院日期:2026/11/01 出院日期:2026/11/03','','','',first,'timeline_no_completed_discharge'],
  ['older admission conflict','MRN: '+mrn+'\n入院日期:2026/11/01 出院日期:','','','',first,'not_current'],
  ['different patient','MRN: 0000002\n入院日期:2026/12/17 出院日期:','','','',first,'timeline_patient_mismatch'],
  ['nonfirst same line','MRN: '+mrn+'\n入院日期:2026/12/17 出院日期: 主治醫師: mock','','','',{...first,first:false},'timeline_no_completed_discharge'],
 ];
 for(const [name,b,h,v,s,c,expected] of firstCases){const r=await probe(b,h,v,s,c);const outcome=r.code||(r.firstCurrent?(r.ongoingAdmission||'undated'):'not_current');assert.equal(outcome,expected,name);}
 const ctx={Date,chrome:{tabs:{onRemoved:{addListener(){}}}}};vm.createContext(ctx);vm.runInContext(read('timeline-background.js'),ctx);
 const a={date:day,index:1},old={date:'2026-11-01',index:2},confirmed={...a,explicitOngoing:true};
 const fn=ctx.confirmedOngoingAdmission;
 assert.equal(fn([a,old],[],[day],day),a);
 assert.equal(fn([a,old],[],['2026-11-01'],day),null);
 assert.equal(fn([a],[],[],day),null);
 assert.equal(fn([confirmed],[],[],day),confirmed);
 assert.equal(fn([a,{...a}],[],[day],day),null);
 assert.equal(fn([a],[{admit:day,discharge:day}],[day],day),null);
 const firstNoDate={date:'',firstCurrent:true,index:1};
 assert.equal(fn([firstNoDate],[],[],day),firstNoDate);
 assert.equal(fn([firstNoDate],[],[day],day),null);
 const firstWithDate={...a,firstCurrent:true};
 assert.equal(fn([firstWithDate],[],[],day),firstWithDate);
 console.log('PASS 10 current-stay record cases + 6 cross-checks; old missing/wrong MRN/invalid dates remain errors');
})().catch(e=>{console.error(e);process.exit(1)});
