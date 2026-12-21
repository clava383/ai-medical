const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs'),path=require('node:path');
const origin='https://mock.invalid',site={origin,path:'/ward'},timeline=origin+'/WebApplication/OtherIndependentProj/PatientBasicInfoEdit/EMRTimeLine.aspx';
async function test(scenario){
 let now=0;const priorTab={id:2,url:timeline,openerTabId:99},wrong={id:4,url:timeline,openerTabId:99},source={id:1,url:origin+'/ward'};
 const tabs=[source,priorTab,wrong];if(scenario==='ambiguous')tabs.push({id:3,url:timeline});
 const calls=[];const sb={URL,Date:{now:()=>now},wait:async()=>{now+=4000},isLocal:()=>false,bad:code=>({ok:false,code}),probeTimeline(){},chrome:{tabs:{query:async()=>tabs,onRemoved:{addListener(){}}}},run:async(id,fn,args)=>{calls.push([id,fn.name]);if(fn.name==='timelineDocumentProbe')return {documentId:'old-'+id,result:true};assert.equal(args[1],'0000002');return {documentId:(scenario==='stale'||id===4)?'old-'+id:'new-'+id,result:scenario==='mismatch'?{ok:false,code:'timeline_patient_mismatch'}:scenario==='restricted'?{ok:false,code:'restricted'}:{ok:true}};}};
 vm.createContext(sb);vm.runInContext(fs.readFileSync(path.join(__dirname,'../timeline-background.js'),'utf8'),sb);
 const prior=await sb.snapshotTimelineTabs([source,priorTab,wrong],1,site);assert.equal(prior.size,2);assert.equal(prior.get(2),'old-2');
 const result=await sb.findTimeline(1,new Set([1,2,4]),site,'0000002',{cancelled:false},prior);
 const expected={reuse:{ok:true,tabId:2,documentId:'new-2'},stale:{ok:false,code:'timeline_no_navigation'},mismatch:{ok:false,code:'timeline_patient_mismatch'},restricted:{ok:false,code:'restricted'},ambiguous:{ok:false,code:'timeline_tab_ambiguous'}}[scenario];assert.deepEqual(JSON.parse(JSON.stringify(result)),expected);assert(calls.some(([id])=>id===4));
 const rec=(type,date,sections)=>({type,date,sections});const sec=(label,text)=>({label,text});
 const scan=sb.inspectERConsultOrders([rec('OPD','2026-01-01',[sec('Physician orders','Consult')]),rec('ER','2026-01-02',[sec('Physician orders','照會 神經外科')]),rec('ER','2026-01-03',[sec('Physician orders','CBC'),sec('Chief complaint','consult')]),rec('ER','2026-01-04',[sec('Diagnosis','consult')]),rec('ER','2026-01-05',[sec('Physician orders','Consultation neurology')])]);
 assert.equal(scan.status,'candidate');assert.equal(scan.date,'2026-01-05');
 assert.equal(sb.inspectERConsultOrders([]).status,'no_er');
}
(async()=>{for(const s of ['reuse','stale','mismatch','restricted','ambiguous'])await test(s);console.log('PASS reused document, unchanged document rejected, MRN mismatch, restricted, ambiguous tabs, ER order-only candidates and missing orders');})().catch(e=>{console.error(e);process.exit(1)});
