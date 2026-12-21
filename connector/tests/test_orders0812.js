const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs'),path=require('node:path');
const src=fs.readFileSync(path.join(__dirname,'..','orders.js'),'utf8');
const origin='https://mock.invalid',mrn='0000001',day='2026-12-21',admit='2026-12-14',request='synthetic';
const prefix='NTUHWeb1_DisplayPatientOrdersUI1_';
class Input {
 constructor(type,value){this.type=type;this._value=value;this.isConnected=true;this.checked=false;this.clicks=0;}
 get value(){return this._value;}set value(v){this._value=v;}
 click(){this.clicks++;if(this.type==='radio')this.checked=true;}
 dispatchEvent(){}
}
function row(category,num,fields){
 const base=prefix+category+'_lvwOrders_ctrl'+num+'_',nodes={};
 for(const [key,value] of Object.entries(fields))nodes[base+key]={id:base+key,textContent:value,title:key==='lblOrderName'?'synthetic code':''};
 return {innerText:Object.values(fields).join(' '),querySelectorAll:()=>[nodes[base+'lblOrderName']].filter(Boolean),querySelector:s=>nodes[s.slice(5,-2)]||null};
}
function fixture(){
 const r=new Input('radio','PlanDate'),d=new Input('text','2026/12/20'),n=new Input('text','7'),q=new Input('submit','查詢');
 const ids={[prefix+'rblSearchType_2']:r,[prefix+'txbStartDate']:d,[prefix+'txbQueryDays']:n,[prefix+'btnQuery']:q};
 const lab=[row('PatientLabOrders1',0,{lblOrderName:'CBC',lblSpecimen:'Blood',lblOrderType:'檢驗',lblOrderStatus:'執行',lblOrderStage:'LAB',lblPlanExecuteDateTime:'2026/12/21 06:00'}),row('PatientLabOrders1',1,{lblOrderName:'Creatinine',lblSpecimen:'Blood',lblOrderStatus:'取消',lblPlanExecuteDateTime:'2026/12/20 08:00'})];
 const img=[row('PatientRadOrders1',0,{lblOrderName:'Chest PA',lblRequestSheetNo:'TEST-1',lblOrderStatus:'執行',lblOrderStage:'PAT',lblPlanExecuteDateTime:'2026/12/21 08:00',lblSpecialNote:'test'})];
 for(const [cat,rows] of [['PatientLabOrders1',lab],['PatientRadOrders1',img]])ids[prefix+cat+'_uPnlOrders']={querySelector:()=>({querySelectorAll:()=>rows})};
 const document={readyState:'complete',documentElement:{},body:{innerText:'Synthetic (F, 1960/01/01, 66y) 0000001 入: 2026/12/14'},getElementById:id=>ids[id]};
 let mutation;
 const c={document,location:{origin},Date,URL,window:{},HTMLInputElement:Input,Event:class{},setTimeout:f=>f(),MutationObserver:class{constructor(cb){mutation=cb;}observe(){}disconnect(){}},getComputedStyle:()=>({display:'block',visibility:'visible'})};
 vm.createContext(c);vm.runInContext(src,c);
 const run=mode=>c.treatOrderPage(origin,mrn,admit,day,request,mode);
 return {c,ids,r,d,n,q,document,run,mutate:()=>mutation()};
}
const f=fixture();
assert.equal(f.run('probe').ok,true);
assert.equal(f.run('query').ok,true);assert.equal(f.r.checked,true);assert.equal(f.d.value,'2026/12/21');assert.equal(f.n.value,'1');assert.equal(f.q.clicks,1);
let result=f.run('read');assert.equal(result.ok,true);assert.equal(result.changed,false);
assert.equal(result.lab.length,2);assert.equal(result.lab[0].specimen,'Blood');assert.equal(result.lab[1].status,'取消');assert.match(result.lab[1].dateWarning,/範圍/);
assert.equal(result.image.length,1);assert.equal(result.image[0].number,'TEST-1');assert.equal(result.image[0].note,'test');
assert.equal(result.image[0].planned,'2026/12/21 08:00');
assert.equal(result.warnings.length,1);
const panelId=prefix+'PatientLabOrders1_uPnlOrders';f.ids[panelId]={...f.ids[panelId]};f.mutate();assert.equal(f.run('read').changed,true);
delete f.ids[panelId];assert.match(f.run('read').warnings[0],/不能判定/);
f.document.body.innerText='Synthetic (F, 1960/01/01, 66y) 0000002 入: 2026/12/14';assert.equal(f.run('read').code,'orders_patient_mismatch');
f.document.body.innerText='Synthetic (F, 1960/01/01, 66y) 0000001 入: 2026/12/13';assert.equal(f.run('read').code,'orders_stay_mismatch');
f.document.body.innerText='Unverified patient';assert.equal(f.run('read').code,'orders_header');
const other=fixture();other.run('query');other.r.checked=false;assert.equal(other.run('read').code,'orders_query_controls');
const wardPrefix='NTUHWeb1_QueryInPatientPersonAccountControl1_DataGridAccountList_ctl02_LinkTreatOrder';
const link={id:wardPrefix,title:'診療醫令',innerText:'診',isConnected:true,getClientRects:()=>[1],getAttribute:()=>"javascript:__doPostBack('"+wardPrefix.replaceAll('_','$')+"','')",click(){this.clicked=true;}};
const cells=[mrn,admit].map(innerText=>({innerText,getClientRects:()=>[1],closest:()=>null}));
const wardRow={cells,innerText:mrn+' '+admit}; link.closest=s=>s==='tr'?wardRow:null;
const w=fixture().c;w.document.querySelectorAll=()=>[link];w.window.__doPostBack=()=>{};
assert.equal(w.openTreatOrder(origin,mrn,admit).ok,true);assert.equal(link.clicked,true);
link.clicked=false;assert.equal(w.openTreatOrder(origin,'9999',admit).code,'orders_link');assert.equal(link.clicked,false);
console.log('Progress orders: query controls, exact fields, missing/changed panel, out-of-range, cancellation, patient/admission mismatch and ward link tests passed.');
// Exercise orchestration without hospital access. Native windows may have an
// arbitrary opener and index. New document or verified reused-document change
// is required; the Workspace must remain bound throughout.
async function workflowTest(kind){
 const c=fixture().c,caseId='9cbe3292-5215-4b00-a0ba-0d3d89e36f11';
 let opened=false,submitted=false,checks=0,clock=0,restored=0;
 const existing=kind==='reuse'||kind==='stale';
 const tabs=()=>[{id:1,url:'https://workspace.invalid/'},{id:2,url:origin+'/ward'},...(existing||opened?[{id:3,url:origin+'/orders',openerTabId:1,index:2,status:'complete'}]:[])];
 c.chrome={tabs:{query:async()=>tabs(),get:async id=>tabs().find(t=>t.id===id)}};
 c.bad=code=>({ok:false,code});c.findWardTab=async()=>({ok:true,tabId:2});
 c.makeForegroundGuard=async()=>({track(){},restoreIfStolen:async()=>{restored++;},dispose(){}});
 c.lookup=async()=>({ok:true,patient:{mrn},dates:[admit],documentId:'ward'});
 c.wait=async()=>{clock+=1000;};c.Date=class extends Date{static now(){return clock;}};
 c.run=async(id,fn,args,doc)=>{
  if(id===1){checks++;return {documentId:'workspace',result:kind==='switch'&&checks>3?{ok:false,code:'orders_case'}:{ok:true,caseId,mrn,date:day}};}
  if(id===2){opened=true;return {documentId:'ward',result:{ok:true,admissionDate:admit}};}
  const mode=args[5];
  if(mode==='arm-open')return {documentId:'old',result:{ok:true}};
  if(mode==='probe')return {documentId:existing?'old':'new',result:{ok:true,changed:kind==='reuse'}};
  if(mode==='query'){submitted=true;return {documentId:existing?'old':'new',result:{ok:true}};}
  if(mode==='read')return {documentId:'query-doc',result:{ok:true,lab:[{name:'CBC'}],image:[],warnings:[]}};
  return {documentId:doc,result:{ok:true}};
 };
 const result=await c.ordersWorkflow({tab:{id:1},documentId:'workspace'},request,{workspace:{origin:'https://workspace.invalid'},his:{origin}});
 if(kind==='stale'){assert.equal(result.code,'orders_stale');assert.equal(submitted,false);}
 else if(kind==='switch'){assert.equal(result.code,'orders_case');}
 else {assert.equal(result.ok,true);assert.equal(result.lab[0].name,'CBC');assert.equal(submitted,true);assert.ok(restored);}
}
(async()=>{for(const mode of ['new','reuse','stale','switch'])await workflowTest(mode);console.log('Progress order workflow: new/reused tab, stale refusal and Case switch passed.');})().catch(e=>{console.error(e);process.exitCode=1;});
