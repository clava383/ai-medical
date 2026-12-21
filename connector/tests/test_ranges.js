const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs'),path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'../timeline-background.js'),'utf8');
(async()=>{
 let attempts=0,focuses=0,active=false;
 const sandbox={Date,wait:async()=>{},chrome:{tabs:{onRemoved:{addListener(){}},update:async()=>{attempts++;active=attempts>=2;return {windowId:7}},get:async()=>({id:3,active,windowId:7})},windows:{update:async()=>{focuses++},get:async()=>({focused:true})}}};vm.createContext(sandbox);vm.runInContext(source,sandbox);
 const bounds=sandbox.calendarBounds(new Date(2026,7,31));assert.deepEqual(JSON.parse(JSON.stringify(bounds)),{half:'2026-02-28',year:'2025-08-31',today:'2026-08-31'});
 const admission=(admit,discharge,sections=[])=>({type:'Admission',date:discharge,admit,discharge,sections});
 const eligible=[admission('2026-01-01','2026-02-28'),admission('2026-04-01','2026-04-05'),admission('2026-07-01','2026-07-05')];
 const tooOld=admission('2026-01-01','2026-02-27');assert.equal(sandbox.inRange(tooOld,bounds),false);assert(eligible.every(r=>sandbox.inRange(r,bounds)));
 assert.equal(sandbox.inRange({type:'OPD',date:'2025-08-31'},bounds),true);assert.equal(sandbox.inRange({type:'ER',date:'2025-08-30'},bounds),false);assert.equal(sandbox.inRange({type:'ER',date:'2026-09-01'},bounds),false);
 const extra=admission('2026-07-01','2026-07-05',[{label:'出院病摘',text:'虛構版本'}]);
 const records=sandbox.summarizeRecords([...eligible,eligible[0],extra,{type:'ER',date:'2026-03-01'},{type:'OPD',date:'2025-09-01'}]);assert.equal(records.length,6);assert.equal(records[0].discharge,'2026-07-05');assert.equal(records[3].discharge,'2026-02-28');assert.equal(records[4].type,'OPD');
 assert.equal(await sandbox.activateTab(3),true);assert.equal(attempts,2);assert.equal(focuses,2);
 sandbox.chrome.tabs.get=async()=>({id:3,active:false,windowId:7});assert.equal(await sandbox.activateTab(3),false);assert.equal(attempts,5);
 console.log('PASS six calendar months (inclusive, month-end clamp), one year OPD/ER, all distinct completed stays and versions, exact duplicate removal, focus retry and bounded failure');
})().catch(e=>{console.error(e);process.exit(1)});
