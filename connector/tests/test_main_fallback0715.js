const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'../background.js'),'utf8');
const ward={origin:'https://ihisaw.ntuh.gov.tw',path:'/WebApplication/InPatient/Ward/OpenWard.aspx'},workspace={origin:'https://workspace.invalid',path:'/'};
async function scenario(kind){
 const tabs=[{id:1,url:workspace.origin+'/'},{id:3,url:ward.origin+'/EMRTimeLine.aspx'},{id:4,url:'https://ehisaw.ntuh.gov.tw/consult'}];
 if(kind==='ward')tabs.push({id:2,url:ward.origin+ward.path});
 if(['home','ambiguous','return_fail','ward'].includes(kind))tabs.push({id:5,url:'https://portal.ntuh.gov.tw/General/NewRedirect.aspx'});
 if(['er','ambiguous'].includes(kind))tabs.push({id:6,url:'https://ehisaw.ntuh.gov.tw/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx'});
 const calls=[];const ctx={URL,Map,Set,setTimeout,importScripts(){},fillWorkspace(){},readWorkspaceMRN(){},extractPatient(){},chrome:{storage:{local:{get:async()=>({sites:{his:ward,workspace}})}},tabs:{get:async id=>tabs.find(t=>t.id===id),query:async()=>tabs},runtime:{onInstalled:{addListener(){}},onStartup:{addListener(){}},onMessage:{addListener(){}}}},ER_PORTAL:ward.origin,ER_WARD_PATH:ward.path,erStartKind(u){if(u.origin===ward.origin&&u.pathname===ward.path)return 'ward';if(u.origin==='https://portal.ntuh.gov.tw'&&u.pathname==='/General/NewRedirect.aspx')return 'home';if(u.origin==='https://ehisaw.ntuh.gov.tw'&&u.pathname==='/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx')return 'er';return '';},routePortalMain:async(id,target)=>{calls.push(['route',id,target]);if(kind==='return_fail')throw Error('failed');tabs.find(t=>t.id===id).url=ward.origin+ward.path;return {id,doc:'new'};}};
 vm.createContext(ctx);vm.runInContext(source,ctx);
 vm.runInContext(`run=async(id,func,args)=>({documentId:'workspace-doc',result:{ok:true}});lookup=async(id,mrn)=>{testCalls.push(['lookup',id]);return {ok:true,documentId:'ward-doc',patient:{mrn,name:'Mock',age:'1y',sex:'F'}}}`,Object.assign(ctx,{testCalls:calls}));
 const r=await ctx.workflow(1,'0000001',false,'workspace-doc');
 if(['home','er','ward'].includes(kind)){assert(r.ok);assert.equal(r.timelineTicket.hisTabId,kind==='home'?5:kind==='er'?6:2);assert.deepEqual(JSON.parse(JSON.stringify(calls)),kind==='ward'?[['lookup',2]]:[['route',kind==='home'?5:6,'ward'],['lookup',kind==='home'?5:6]]);}
 else{assert.equal(r.code,kind==='return_fail'?'his_return_ward':'his_tab');assert(!calls.some(c=>c[0]==='lookup'));if(kind!=='return_fail')assert.equal(calls.length,0);}
}
(async()=>{for(const k of ['ward','home','er','ambiguous','none','return_fail'])await scenario(k);console.log('PASS next import main-page fallback; timeline/consult excluded, existing ward preferred, ambiguous and failed return stopped')})().catch(e=>{console.error(e);process.exit(1)});
