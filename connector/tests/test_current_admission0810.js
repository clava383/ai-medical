// Reproduce the 23/23 completed scan with a single ordinary current-admission
// no-discharge result, through the real job aggregation and import path.
const assert=require('node:assert/strict'), vm=require('node:vm'),fs=require('node:fs'),path=require('node:path');
const read=name=>fs.readFileSync(path.join(__dirname,'..',name),'utf8');
const day='2026-12-18',ward={origin:'https://mock.invalid',path:'/ward'},workspace={origin:'https://workspace.invalid',path:'/'},url=ward.origin+'/WebApplication/OtherIndependentProj/PatientBasicInfoEdit/EMRTimeLine.aspx';
const mrn='0000001',caseId='test-case';
async function scenario(kind){
 const calls=[],payloads=[];
 let opened=false;
 const events=[{type:'Admission'},...Array.from({length:22},(_,i)=>({type:i===1&&kind==='oldMissing'?'Admission':'OPD'}))];
 if(kind==='firstNotGlobal'){events.splice(0,2,{type:'OPD'},{type:'Admission'});}
 const first=events.findIndex(e=>e.type==='Admission');
 const tabs=[{id:1,url:ward.origin+ward.path},{id:9,url:workspace.origin+'/'}];
 const sandbox={URL,Date,Intl,wait:async()=>{},isLocal:()=>false,bad:code=>({ok:false,code}),config:async()=>({his:ward,workspace}),matches:()=>true,
   extractPatient(){},openTimelineEntry(){},probeTimeline(){},prepareTimeline(){},readTimelineEvent(){},clearTimelineState(){},
   crypto:require('node:crypto').webcrypto,clearCaptureCache:async()=>{},saveCaptureCache:async()=>true,ensurePDFOffscreen:async()=>false,closePDFOffscreen:async()=>{},makeForegroundGuard:async()=>({track(){},restoreIfStolen:async()=>{},dispose(){}}),
   chrome:{tabs:{get:async id=>({id,url:id===9?workspace.origin+'/':ward.origin+ward.path}),query:async()=>opened?[...tabs,{id:3,url}]:tabs,onRemoved:{addListener(){}}},runtime:{getURL:s=>'extension://mock/'+s}},
   run:async(id,fn,args,doc)=>{
     switch(fn.name){
      case 'extractPatient':return {result:{ok:true,patient:{mrn},dates:[day.replaceAll('-','/')]}}
      case 'workspaceImportTarget':{const mode=args[5];calls.push(mode);if(args[3])payloads.push(JSON.parse(args[3]));return {documentId:'wd',result:{ok:true,caseId,submitted:mode==='apply',applied:mode==='verify'}};}
      case 'openTimelineEntry':opened=true;return {result:{ok:true}};
      case 'probeTimeline':return {documentId:'td',result:{ok:true}};
      case 'prepareTimeline':return {result:{ok:true,events}};
      case 'readTimelineEvent':{
       const i=args[2],type=events[i].type;
       if(i===first){
        if(kind==='identity')return {result:{ok:false,code:'timeline_patient_mismatch'}};
        if(kind==='permission')return {result:{ok:false,code:'restricted'}};
        if(kind==='dateConflict')return {result:{ok:false,code:'timeline_date_conflict'}};
        if(kind==='pendingConflict')return {result:{ok:true,ongoingAdmission:'2026-12-17',firstCurrent:true}};
        if(kind==='confirmedPending')return {result:{ok:true,ongoingAdmission:day,firstCurrent:true}};
        if(kind==='completedStay')return {result:{ok:true,record:{type:'Admission',admit:'2026-11-01',discharge:'2026-11-03',date:'2026-11-03',sections:[{label:'出院病摘',text:'verified prior note'}]}}};
        return {result:{ok:false,code:'timeline_no_completed_discharge'}};
       }
       if(type==='Admission')return {result:{ok:false,code:'timeline_no_completed_discharge'}};
       if(kind==='otherError'&&i===2)return {result:{ok:false,code:'timeline_record_empty'}};
       return {result:{ok:true,record:{type:'OPD',date:'2026-12-10',sections:[{label:'Subjective',text:'synthetic verified note '+i}]}}};
      }
      case 'clearTimelineState':return {result:true};
      default:throw Error(fn.name);
     }
   }};
 vm.createContext(sandbox);
 for(const filename of ['timeline-background.js','record-map.js','record-import.js','workspace-status-data.js'])vm.runInContext(read(filename),sandbox);
 const settings=vm.runInContext('RETRIEVAL_DEFAULTS080',sandbox);
 // FIXED synthetic client clock. Personal settings normally call Intl/Date.
 vm.runInContext("retrievalBounds080=()=>({today:'2026-12-18',half:'2026-06-18',year:'2025-12-18',month:'2026-11-18',view:'1Y',lower:Object.fromEntries(Object.keys(RETRIEVAL_DEFAULTS080).map(k=>[k,'2025-12-18'])),settings:RETRIEVAL_DEFAULTS080})",sandbox);
 await sandbox.timelineWorkflow({documentId:'wd',tab:{id:9}},{mrn,hisTabId:1,hisDocumentId:'hd',workspaceDocumentId:'wd',existingCaseId:caseId,manualInitial:kind!=='refresh',settings});
 const job=vm.runInContext('[...previews.values()][0]',sandbox),status=sandbox.workspaceStatusSnapshot(job);
 const errorExpected=['oldMissing','otherError','identity','permission','dateConflict'].includes(kind);
 if(errorExpected){
  assert(!calls.includes('apply'),kind);assert(status.errors.length>0,kind);assert.equal(status.importOutcome,'import_review_required');
  if(kind==='oldMissing')assert.deepEqual(JSON.parse(JSON.stringify(status.errors)),[{code:'timeline_no_completed_discharge',index:3,type:'Admission'}]);
  if(kind==='dateConflict')assert(status.errors.some(e=>e.code==='timeline_date_conflict'));
  if(kind==='identity')assert(status.errors.some(e=>e.code==='timeline_patient_mismatch'));
 }else{
  assert.equal(status.done,23);assert.equal(status.total,23);assert.equal(status.errors.length,0);
  assert.equal(status.status,'done');assert.equal(status.importOutcome,'ok');assert.equal(status.importVerified,true);
  assert(calls.includes('apply'),kind);const payload=payloads.at(-1);assert(payload.records.outpatient_notes.includes('synthetic verified note'));
  assert.equal(status.ongoingExcluded,kind==='completedStay'?0:1);
  if(kind==='confirmedPending')assert.equal(payload.records.admission_date,'2026/12/18');
  else assert(!('admission_date' in payload),kind);
  if(kind==='completedStay')assert(payload.records.history_text.includes('verified prior note'));else assert(!('history_text' in payload));
  if(kind==='refresh')assert(payload.refresh===true&&!payload.manual_initial);else assert(payload.manual_initial===true&&!payload.refresh);
 }
}
(async()=>{for(const k of ['rawNoDischarge','pendingConflict','confirmedPending','firstNotGlobal','completedStay','refresh','oldMissing','otherError','identity','permission','dateConflict'])await scenario(k);console.log('PASS 23/23 scan → true auto-import with first no-discharge or unconfirmed candidate; other errors block, completed prior summary preserved, refresh independent');})().catch(e=>{console.error(e);process.exit(1)});
