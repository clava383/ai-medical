const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs'),path=require('node:path');
const origin='https://mock.invalid',site={origin,path:'/ward'},timeline=origin+'/WebApplication/OtherIndependentProj/PatientBasicInfoEdit/EMRTimeLine.aspx';
async function test(tabs,probes,expected){
 let now=0;const calls=[];const sandbox={URL,Date:{now:()=>now},wait:async()=>{now+=4000;},isLocal:()=>false,bad:code=>({ok:false,code}),probeTimeline(){},chrome:{tabs:{query:async()=>tabs,onRemoved:{addListener(){}}}},run:async(id,fn,args)=>{calls.push(id);assert.equal(args[1],'0000001');return {documentId:'doc-'+id,result:probes[id]||{ok:false,code:'timeline_header'}};}};
 vm.createContext(sandbox);vm.runInContext(fs.readFileSync(path.join(__dirname,'../timeline-background.js'),'utf8'),sandbox);
 const r=await sandbox.findTimeline(1,new Set([1,2]),site,'0000001',{cancelled:false});assert.deepEqual(JSON.parse(JSON.stringify(r)),expected);return calls;
}
(async()=>{
 const old={id:2,url:timeline,openerTabId:1};const source={id:1,url:origin+'/ward'};
 const fresh={id:3,url:timeline};const unrelated={id:4,url:origin+'/unrelated'};const wrongOpener={id:5,url:timeline,openerTabId:99};
 let calls=await test([source,old,fresh,unrelated,wrongOpener],{3:{ok:true}},{ok:true,tabId:3,documentId:'doc-3'});assert.deepEqual(calls,[3,5]);
 await test([source,old,{...fresh,openerTabId:1}],{3:{ok:true}},{ok:true,tabId:3,documentId:'doc-3'});
 await test([source,old,fresh],{3:{ok:false,code:'timeline_patient_mismatch'}},{ok:false,code:'timeline_patient_mismatch'});
 await test([source,old,unrelated],{},{ok:false,code:'timeline_no_navigation'});
 await test([source,old,unrelated,wrongOpener],{5:{ok:true}},{ok:true,tabId:5,documentId:'doc-5'});
 await test([source,old,unrelated,wrongOpener],{5:{ok:false,code:'timeline_patient_mismatch'}},{ok:false,code:'timeline_patient_mismatch'});
 await test([source,old,fresh,{id:6,url:timeline}],{3:{ok:true},6:{ok:true}},{ok:false,code:'timeline_tab_ambiguous'});
 await test([{id:1,url:timeline}],{1:{ok:true}},{ok:true,tabId:1,documentId:'doc-1'});
 console.log('PASS simulated tab discovery: with/without opener, old/other tab ignored, mismatch, no navigation, ambiguity, same tab');
})().catch(e=>{console.error(e);process.exit(1)});
