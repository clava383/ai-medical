from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
origin='null'
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
 c=b.new_context();page=c.new_page()
 def load(name, query=''):
  page.goto('about:blank');html=(root/name).read_text().replace('location.search',repr(query));page.set_content(html)
 load('mock_timeline.html','?mrn=0000001')
 template=(root/'mock_record.html').read_text()
 page.evaluate('(template)=>{renderRecord=r=>{const params=new URLSearchParams({mrn,type:r.type,start:r.start||"",end:r.end||"",date:r.date||""});document.getElementById("iframe1").srcdoc=template.replace("location.search",JSON.stringify("?"+params));}}',template)
 page.add_script_tag(path=str(root/'timeline.js'))
 r=page.evaluate('(origin)=>prepareTimeline(origin,"0000001")',origin);assert r['ok'] and len(r['events'])==6,r
 print('PASS 1Y / Stack / event classification',r)
 rec=[]
 for i in range(6):
  r=page.evaluate('([o,i])=>readTimelineEvent(o,"0000001",i)',[origin,i]);print('event',i,r.get('code') or r.get('ongoingAdmission') or (r['record']['type'],r['record']['date']))
  if i==0:assert r['ok'] and r.get('ongoingAdmission'),r
  else:assert r['ok'],r;rec.append(r['record'])
 assert len([s for r in rec if r['type']=='ER' for s in r['sections'] if s['label']=='Physician orders'])==2
 assert len([s for r in rec if r['type']=='Admission' for s in r['sections'] if s['label']=='出院病摘'])==4
 print('PASS pending admission excluded; duplicate ER order tables and discharge versions kept')
 page.evaluate('globalThis.chrome={tabs:{onRemoved:{addListener(){}}}}');page.add_script_tag(path=str(root/'timeline-background.js'))
 result=page.evaluate('records=>summarizeRecords(records)',rec)
 assert len(result)==5 and len([r for r in result if r['type']=='Admission'])==2 and result[0]['date']==max(r['date'] for r in rec if r['type']=='Admission') and [r['date'] for r in result[2:]]==sorted(r['date'] for r in result[2:])
 print('PASS all completed admissions; OPD and ER ascending date')
 r=page.evaluate('(o)=>readTimelineEvent(o,"9999999",1)',origin);assert r['code']=='timeline_patient_mismatch',r
 print('PASS mismatched patient blocked')
 # A verified timeline is sufficient when the OPD/ER header omits MRN.
 page.evaluate('''()=>{const original=renderRecord;window.originalRecord=original;renderRecord=r=>{original(r);const f=document.getElementById("iframe1");f.srcdoc=f.srcdoc.replace("病歷號:${mrn} ","");};}''')
 for i in [3,5]:
  r=page.evaluate('([o,i])=>readTimelineEvent(o,"0000001",i)',[origin,i]);assert r['ok'],r
 print('PASS missing MRN in OPD and ER accepted within verified timeline')
 page.evaluate('''()=>{renderRecord=r=>{originalRecord(r);const f=document.getElementById("iframe1");f.srcdoc=f.srcdoc.replace("病歷號:${mrn}","病歷號:9999999");};}''')
 r=page.evaluate('(o)=>readTimelineEvent(o,"0000001",4)',origin);assert r['code']=='timeline_patient_mismatch',r
 print('PASS explicitly conflicting OPD MRN blocked')
 page.evaluate('''()=>{renderRecord=r=>{originalRecord(r);const f=document.getElementById("iframe1");f.srcdoc=f.srcdoc.replace("${mrn} 入院日:","入院日:");};}''')
 r=page.evaluate('(o)=>readTimelineEvent(o,"0000001",1)',origin);assert r['code']=='timeline_admission_mrn_missing',r
 print('PASS admission without MRN blocked')
 page.evaluate('()=>{renderRecord=originalRecord;}')
 page.evaluate('document.querySelectorAll(".vis-item")[0].onclick=()=>{}; let n=Date.now();Date.now=()=>n+=1000');r=page.evaluate('(o)=>readTimelineEvent(o,"0000001",0)',origin);assert r['code']=='timeline_record_timeout',r
 print('PASS unchanged iframe blocked')
 # New: no date on the ER event or basic header, date only in movement history.
 load('mock_timeline.html','?mrn=0000001')
 page.evaluate('(template)=>{renderRecord=r=>{const params=new URLSearchParams({mrn,type:r.type,start:r.start||"",end:r.end||"",date:r.date||""});document.getElementById("iframe1").srcdoc=template.replace("location.search",JSON.stringify("?"+params));}}',template.replace("${type==='OPD'?'門診日':'急診日'}:${date}","${type==='OPD'?'門診日:'+date:''}").replace("table('DrChiefCompliantTable'", "table('MovementContentTable',`${date} 11:01 檢傷 ${date} 11:07 來診 ${date} 11:08 看診 2099/01/01 14:34 已離部`);table('DrChiefCompliantTable'"))
 page.evaluate("""()=>{const original=draw;draw=list=>{original(list);const er=document.querySelector('.lightred');if(er){er.removeAttribute('title');er.textContent='ER';}const old=document.createElement('div');old.className='vis-item vis-box lightorange';old.title='2000/01/01';old.textContent='Old OPD';old.onclick=()=>{throw Error('old event must not be clicked')};document.getElementById('items').append(old);};}""")
 page.add_script_tag(path=str(root/'timeline.js'))
 r=page.evaluate('(o)=>prepareTimeline(o,"0000001")',origin);assert r['ok'] and len(r['events'])==6 and r['skipped']['OPD']==1 and r['unknown']['ER']==1 and r['raw']['OPD']==3,r
 print('PASS old dated OPD excluded before opening; unknown ER retained')
 r=page.evaluate('(o)=>readTimelineEvent(o,"0000001",5)',origin);assert r['ok'] and r['record']['date']!='2099-01-01' and r['record']['date']==page.evaluate('ago(45)').replace('/','-').replace('/','-'),r
 print('PASS ER arrival date parsed from movement history without basic or event date; departure ignored')

 # Prior extraction and fill regression
 load('mock_his.html','?mrn=0000001');page.add_script_tag(path=str(root/'extract.js'));r=page.evaluate('()=>extractPatient("0000001")');assert r['ok'] and r['count']==2,r
 print('PASS existing repeated identical MRN lookup')
 for mrn,code in [('0000002','ambiguous'),('0000003','restricted'),('9999999','not_found')]:
  load('mock_his.html','?mrn='+mrn);page.add_script_tag(path=str(root/'extract.js'));r=page.evaluate('m=>extractPatient(m)',mrn);assert r['code']==code,r
 print('PASS existing conflicting, explicit restriction, missing MRN rejection')
 load('mock_his.html','?mrn=0000005');page.add_script_tag(path=str(root/'extract.js'));r=page.evaluate('()=>extractPatient("0000005")');assert r['ok'] and r['patient']['name']=='測試標記',r
 print('PASS standalone display label does not block readable authorized fixture')
 load('mock_workspace.html');page.add_script_tag(path=str(root/'workspace.js'));page.locator('#his-create-mrn input').fill('0000001');page.locator('input[value="F"]').check();r=page.evaluate('(o)=>fillWorkspace({mrn:"0000001",name:"測試",age:"65y3m",sex:"M"},o,false,"0000001")',origin);assert r['ok'] and page.locator('input[value="M"]').is_checked() and page.locator('#his-create-name textarea').input_value()=='測試',r
 print('PASS existing native radio and basic field filling')
 b.close()
