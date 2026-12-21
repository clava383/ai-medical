/* This function is injected only on explicit user action; it is self-contained. */
function extractPatient(mrn) {
  const clean = s => String(s ?? '').normalize('NFKC').replace(/\s+/g, ' ').trim();
  const key = s => clean(s).replace(/\s+/g, '').toLowerCase();
  const target = clean(mrn);
  const fail = code => ({ok:false, code});
  if (!/^\d{1,32}$/.test(target)) return fail('invalid');
  const aliases = {
    mrn: ['病','病歷號','病歷號碼','mrn','medicalrecordnumber'],
    name: ['姓名','病人姓名','name','patientname'],
    age: ['齡','年齡','age'],
    sex: ['性','性別','sex','gender']
  };
  function visible(el) {
    if (!el || !el.getClientRects().length) return false;
    for (let p=el; p; p=p.parentElement) {
      const s=getComputedStyle(p);
      if (p.hidden || s.display==='none' || s.visibility==='hidden' || s.visibility==='collapse' || s.opacity==='0' || p.getAttribute('aria-hidden')==='true') return false;
    }
    return true;
  }
  function plainCells(row) {
    const cells=Array.from(row.cells);
    if (cells.some(c=>c.colSpan!==1 || c.rowSpan!==1 || c.querySelector('table'))) return null;
    return cells;
  }
  function mapHeader(cells) {
    if (!cells || !cells.every(visible)) return null;
    const labels=cells.map(c=>key(c.innerText));
    const map={};
    for (const [field, synonyms] of Object.entries(aliases)) {
      const hits=labels.flatMap((label,i)=>synonyms.includes(label)?[i]:[]);
      if (hits.length!==1) return null;
      map[field]=hits[0];
    }
    return map;
  }
  let hasHeader=false, matches=[];
  for (const table of document.querySelectorAll('table')) {
    if (!visible(table)) continue;
    let header=null, width=0;
    for (const row of Array.from(table.rows)) {
      if (row.closest('table')!==table || !visible(row)) continue;
      const cells=plainCells(row);
      const next=mapHeader(cells);
      if (next) {
        const dates=cells.map((c,i)=>['入','入院日期','住院日期','admissiondate'].includes(key(c.innerText))?i:-1).filter(i=>i>=0);
        header={...next,date:dates.length===1?dates[0]:null}; width=cells.length; hasHeader=true; continue;
      }
      if (!header || !cells || cells.length!==width || !visible(cells[header.mrn])) continue;
      if (clean(cells[header.mrn].innerText)!==target) continue;
      if (!['name','age','sex'].every(f=>visible(cells[header[f]]))) {matches.push({blocked:true}); continue;}
      const rawName=clean(cells[header.name].innerText);
      // Standalone display label only; actual Portal restrictions remain authoritative.
      const name=clean(rawName.replace(/(?:\[\s*禁\s*\]|【\s*禁\s*】|\(\s*禁\s*\))/g,''));
      const age=clean(cells[header.age].innerText);
      const rawSex=key(cells[header.sex].innerText);
      if (/禁止|限制查閱/.test(rawName)) {matches.push({blocked:true}); continue;}
      const sex=({m:'M',male:'M','男':'M','男性':'M',f:'F',female:'F','女':'F','女性':'F',other:'Other','其他':'Other'})[rawSex];
      if (!name || !age || !sex || !/\d/.test(age)) {matches.push({invalid:true}); continue;}
      let date='';
      if(header.date!==null && visible(cells[header.date])) {
        const raw=clean(cells[header.date].innerText);
        const m=raw.match(/^(\d{4})[/-](\d{1,2})[/-](\d{1,2})$/);
        if(m){const y=+m[1],mo=+m[2],d=+m[3];const t=new Date(Date.UTC(y,mo-1,d));if(t.getUTCFullYear()===y&&t.getUTCMonth()===mo-1&&t.getUTCDate()===d)date=`${m[1]}/${String(mo).padStart(2,'0')}/${String(d).padStart(2,'0')}`;}
      }
      matches.push({mrn:target,name,age,sex,date});
    }
  }
  if (!hasHeader) return fail('header');
  if (!matches.length) return fail('not_found');
  if (matches.some(m=>m.blocked)) return fail('restricted');
  if (matches.some(m=>m.invalid)) return fail('incomplete');
  const first=matches[0];
  if(matches.some(m=>m.name!==first.name||m.age!==first.age||m.sex!==first.sex)) return fail('ambiguous');
  return {ok:true, patient:{mrn:first.mrn,name:first.name,age:first.age,sex:first.sex}, count:matches.length, dates:[...new Set(matches.map(m=>m.date).filter(Boolean))].sort().reverse()};
}
