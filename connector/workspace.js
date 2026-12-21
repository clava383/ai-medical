// Self-contained function injected only in the registered Workspace document.
async function fillWorkspace(patient, origin, dryRun, expectedMrn=null) {
  const fail=code=>({ok:false,code});
  const norm=s=>String(s??'').normalize('NFKC').trim();
  const visible=el=>!!el?.getClientRects().length&&!el.closest('[hidden],[aria-hidden="true"]')&&getComputedStyle(el).visibility==='visible';
  const editable=el=>visible(el)&&!el.disabled&&!el.readOnly;
  if(location.origin!==origin||document.title.trim()!=='Clinical AI Workspace')return fail('destination');
  if(!patient||!/^\d{1,32}$/.test(patient.mrn)||!norm(patient.name)||!norm(patient.age)||!['M','F'].includes(patient.sex))return fail('incomplete');
  function textField(id){const root=document.getElementById(id);if(!root)return null;const options=[...(root.matches('input[type="text"],textarea')?[root]:[]),...root.querySelectorAll('input[type="text"],textarea')].filter(editable);return options.length===1?options[0]:null;}
  function fields(){const mrn=textField('his-create-mrn'),name=textField('his-create-name'),age=textField('his-create-age');const group=document.getElementById('his-create-sex');const radios=group?[...group.querySelectorAll('input[type="radio"]')].filter(el=>!el.disabled&&visible(el.closest('label')||el)):[];const sex={};for(const r of radios){const value=norm(r.value);const label=norm(r.closest('label')?.innerText);const k=['M','F'].includes(value)?value:label;if(!['M','F'].includes(k)||sex[k])return null;sex[k]=r;}const create=document.getElementById('his-create-case');if(!mrn||!name||!age||radios.length!==2||!sex.M||!sex.F||!visible(create))return null;return {mrn,name,age,sex};}
  let f=fields();if(!f)return fail('form');
  function safe(x){return x&&(expectedMrn===null?(!norm(x.mrn.value)||norm(x.mrn.value)===patient.mrn):norm(x.mrn.value)===expectedMrn)&&!norm(x.name.value)&&!norm(x.age.value);}
  if(!safe(f))return fail('nonempty');if(dryRun)return {ok:true};
  const originalSex=f.sex.M.checked?'M':f.sex.F.checked?'F':null;
  const setText=(el,v)=>{const proto=el instanceof HTMLTextAreaElement?HTMLTextAreaElement.prototype:HTMLInputElement.prototype;Object.getOwnPropertyDescriptor(proto,'value').set.call(el,v);el.dispatchEvent(new Event('input',{bubbles:true}));el.dispatchEvent(new Event('change',{bubbles:true}));};
  // Native radio activation updates both DOM and Gradio's bound value.
  if(!f.sex[patient.sex].checked)f.sex[patient.sex].click();
  await new Promise(r=>setTimeout(r,120));f=fields();
  if(!f||!f.sex[patient.sex].checked||f.sex[patient.sex==='M'?'F':'M'].checked)return fail('sex');
  if(!safe(f))return fail('nonempty');
  const keys=['mrn','name','age'];const original=keys.map(k=>f[k].value);const changed=[];
  try{for(const k of keys){if(norm(f[k].value)!==norm(patient[k])){setText(f[k],patient[k]);changed.push(k);}}
    await new Promise(r=>setTimeout(r,150));const v=fields();if(!v||!v.sex[patient.sex].checked||keys.some(k=>norm(v[k].value)!==norm(patient[k])))throw Error('verify');return {ok:true};
  }catch{for(const k of changed){if(f[k].isConnected&&norm(f[k].value)===norm(patient[k]))setText(f[k],original[keys.indexOf(k)]);}if(originalSex&&f.sex[originalSex].isConnected&&!f.sex[originalSex].checked)f.sex[originalSex].click();return fail('verify');}
}
function readWorkspaceMRN(origin){
  if(location.origin!==origin||document.title.trim()!=='Clinical AI Workspace')return {ok:false,code:'destination'};
  const root=document.getElementById('his-create-mrn');const fields=root?[...root.querySelectorAll('input[type="text"],textarea'),...(root.matches('input[type="text"],textarea')?[root]:[])].filter(e=>!e.disabled&&!e.readOnly&&e.getClientRects().length):[];
  if(fields.length!==1)return {ok:false,code:'form'};const mrn=fields[0].value.normalize('NFKC').trim();return /^\d{1,32}$/.test(mrn)?{ok:true,mrn}:{ok:false,code:'invalid'};
}

function readRetrievalSettings080(origin){
 if(location.origin!==origin||document.title.trim()!=='Clinical AI Workspace')return {ok:false,code:'destination'};
 const nodes=document.querySelectorAll('#his-retrieval-config');
 if(nodes.length!==1||nodes[0].dataset.state!=='ready'||nodes[0].dataset.version!=='1')return {ok:false,code:'retrieval_settings'};
 try{return {ok:true,settings:JSON.parse(nodes[0].dataset.settings)};}catch{return {ok:false,code:'retrieval_settings'};}
}
