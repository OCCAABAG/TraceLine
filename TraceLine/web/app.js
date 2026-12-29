'use strict';
const $ = s => document.querySelector(s);
const all = s => [...document.querySelectorAll(s)];
const esc = str => String(str).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
let info, metrics, audit, version = 0;
const field = $('#query');
const fmt = x => x == null ? '—' : x.toFixed(2)+'%';
const chip = (s, warn=false) => '<span class="chip'+(warn?' warn':'')+'">'+esc(s)+'</span>';
function show(tab) {
  all('section').forEach(s=>s.hidden=s.id!==tab);
  all('nav button').forEach(b=>b.classList.toggle('on',b.dataset.tab===tab));
  window.scrollTo(0,0);
}
all('nav button').forEach(b=>b.onclick=()=>show(b.dataset.tab));
function fail(e) {
  $('#error').hidden=false;
  $('#error').textContent=e.message || '请求失败，请检查 Python 服务。';
}
async function get(url, options={}) {
  const res = await fetch(url,options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error);
  return data;
}

function conveyor(code) {
  const points={F01:[74,102], F02:[42,111], F03:[211,68], F04:[25,61], F05:[291,39], F06:[102,110]};
  const [x,y]=points[code] || [0,0];
  return `<svg viewBox="0 0 320 146" fill="none" stroke="#87b9be" stroke-width="1.5" aria-hidden="true">
    <defs><pattern id="dot" width="12" height="12" patternUnits="userSpaceOnUse"><circle cx="6" cy="6" r="1" fill="#a4dee0" stroke="none"/></pattern></defs>
    <rect width="320" height="146" fill="url(#dot)" opacity=".23" stroke="none"/>
    <path d="M17 125H306M23 130H288M25 91V49H51M270 60V25H303V92M278 34H296V56" opacity=".7"/>
    <rect x="42" y="65" width="245" height="35" rx="17" fill="#0f3645"/>
    ${Array.from({length:9},(_,i)=>`<circle cx="${60+26*i}" cy="82.5" r="10"/><circle cx="${60+26*i}" cy="82.5" r="3" fill="#87b9be"/>`).join('')}
    <path d="M119 100V125M126 100V125M239 100V125M246 100V125M126 100L158 125M206 125L239 100"/>
    ${[81,144,207].map(i=>`<g transform="translate(${i} 26)"><rect width="45" height="38" rx="2" fill="#44767d"/><path d="M17 0V16L23 12L28 16V0M5 31H17"/></g>`).join('')}
    <path d="M28 101H61V121H28Z M34 104V118M40 104V118M46 104V118M52 104V118M61 110H108V99M74 100V110" fill="#163e4b"/>
    <path d="M109 14H216L208 9M216 14L208 19" stroke="#5de4c6"/>
    ${code?`<circle cx="${x}" cy="${y}" r="13" stroke="#5df4c9" fill="#53ecbf38"/><circle cx="${x}" cy="${y}" r="5" stroke="white" fill="#16ce9c"/>`:''}
  </svg>`;
}
function support(id) {
  const [code,n]=id.split('-');
  return info.cards[code][0]+'　'+id+'<b>'+[...info.support[code][n-1]].map(k=>info.signals[k]).join('、')+'</b>';
}
function render(r,index=0) {
  const c=r.candidates[index];
  const status=r.code?'证据支持　'+r.code:'保留判断';
  let html=`<article class="summary ${r.code?'':'hold'}"><div><span class="state">${status}</span>
  <div class="decision">${r.name}</div><p>${r.reason}</p></div>${conveyor(r.code)}</article>
  <article><div class="row"><h2><span>02</span> ${r.code && !index?'推理路径':'候选路径'}</h2>
  <span class="badge">A*　展开 ${r.expanded} 个状态</span></div>
  <div class="chips">${r.terms.map(t=>chip(t.word+(t.source==='标准词'?'':t.signal?' → '+t.signal:' · 未匹配'),!t.signal||t.neg)).join('')}</div>`;
  if(c){
    html+='<div class="path">'+[c.path[0][0],...c.path.map(t=>t[2])].map((name,i)=>
      (i?'<div class="edge">'+c.path[i-1][1]+'</div>':'')+
      '<div class="node"><b>'+String(i+1).padStart(2,'0')+'</b>'+name+'</div>').join('')+'</div>';
    html+=`<div class="note">${r.code&&!index?'':'仅供比较。'}${c.note}</div></article>
    <article><div class="row"><h2><span>03</span> 对比检索</h2><small>路径分数为排序依据，不能解释为概率</small></div>
    <div class="tabs">${r.candidates.map((item,i)=>`<button class="${i===index?'active':''}" data-index="${i}">${item.name}　${item.score.toFixed(3)}</button>`).join('')}</div>
    <div class="detail"><div><small>同类近邻</small>　${support(c.support)}</div><div><small>异类近邻</small>　${support(c.against)}</div></div>
    <p>命中 ${c.hit.length} 项　 ·　相似度差 ${c.contrast.toFixed(3)}　 ·　最低分 ${r.floor}　 ·　最低分差 ${r.margin}</p>
    <small>覆盖度 ${c.features[0]}　 核心规则 ${c.features[1]?'满足':'未满足'}　 原型相似度 ${c.features[2]}　 前两名分差 ${r.gap??'—'}</small></article>`;
  }else{
    html+='<p class="empty">没有候选路径。请从标准信号区选择记录，或载入样例。</p></article>';
  }
  $('#out').innerHTML=html;
  all('[data-index]').forEach(b=>b.onclick=()=>render(r,Number(b.dataset.index)));
}
function edit() {
  version++;
  $('#error').hidden=true;
  $('#out').innerHTML='<article class="empty"><h2>等待推理</h2><p>选择观测信号后点击“开始推理”，或直接载入样例。</p></article>';
  all('#examples button').forEach((b,i)=>b.classList.toggle('active',field.value===info.examples[i][1]));
  all('#signals button').forEach(b=>b.classList.toggle('active',field.value.split(/[，,、；;。\n]/).map(s=>s.trim()).includes(b.textContent)));
}
async function infer(){
  const current=++version;
  $('#error').hidden=true;
  try{
    const r=await get('/api/infer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:field.value})});
    if(current===version) render(r);
  }catch(e){if(current===version)fail(e)}
}
function load(text) {field.value=text;edit();infer()}
function table(rows) {
  return `<div class="scroller"><table><thead><tr><th>方法 / 分组</th><th>记录数</th><th>决策准确率</th><th>回答覆盖率</th><th>已答错误率</th><th>应拒误答率</th><th>平均展开数</th></tr></thead><tbody>${
  Object.entries(rows).map(([k,m])=>`<tr class="${k==='full'?'emph':''}"><td>${m.label||k}</td><td>${m.n}</td><td><span class="bar"><i style="width:${m.accuracy}%"></i></span>${fmt(m.accuracy)}</td>
  <td>${fmt(m.coverage)}</td><td>${fmt(m.risk)}</td><td>${fmt(m.false_rate)}</td><td>${m.expanded.toFixed(2)}</td></tr>`).join('')}</tbody></table></div>`;
}
function panels(){
  const m=metrics.methods.full;
  $('#experiments').innerHTML=`<div class="title"><div><h1>对比实验</h1><p>固定语义缓存与样本划分，比较每个模块对判断的影响。</p></div><a download href="/predictions.csv">下载逐条预测 CSV　↓</a></div>
  <div class="counts">${[['主测试记录',m.n+' 条'],['决策准确率',fmt(m.accuracy)],['正确回答',m.hits+' / '+m.known],['正确拒答',(m.correct-m.hits)+' / '+(m.n-m.known)]].map(([a,b])=>`<div class="stat"><p>${a}</p><div class="number">${b}</div></div>`).join('')}</div>
  <article><h2>方法对比</h2>${table(metrics.methods)}
  <p>正确归因与正确拒答均计入准确率。已答错误率只统计给出类别的记录，应拒误答率只统计本应拒答的记录。</p></article>
  <article><h2>完整方法的分组表现</h2>${table(metrics.groups)}<p>“—”表示分母为零。另用 ${audit.methods.full.n} 条独立措辞的简化记录复核，正确 ${audit.methods.full.correct} 条，不计入主测试。</p></article>`;
  $('#library').innerHTML=`<div class="title"><div><h1>故障知识库</h1><p>每张卡的前两项组成核心规则，另外两项提供辅助线索。选择一张卡即可测试。</p></div></div><div class="grid">${Object.entries(info.cards).map(([id,[name,part,keys,note]])=>
    `<article><h2><span>${id}</span>${name}</h2><p>${part}　·　${note}</p><div class="chips">${[...keys].map(k=>chip(info.signals[k])).join('')}</div><button data-card="${id}">测试核心规则 →</button></article>`).join('')}</div>`;
  all('[data-card]').forEach(b=>b.onclick=()=>{show('desk');load([...info.cards[b.dataset.card][2].slice(0,2)].map(k=>info.signals[k]).join('，'))});
}
async function init(){
  [info,metrics,audit]=await Promise.all(['/api/info','/api/metrics','/api/holdout'].map(url=>get(url)));
  panels();
  $('#examples').innerHTML=info.examples.map(([s])=>'<button>'+s+'</button>').join('');
  all('#examples button').forEach((b,i)=>b.onclick=()=>load(info.examples[i][1]));
  $('#signals').innerHTML=Object.values(info.signals).map(s=>'<button>'+s+'</button>').join('');
  all('#signals button').forEach(b=>b.onclick=()=>{
    let terms=field.value.split(/[，,、；;。\n]/).map(s=>s.trim()).filter(Boolean);
    const signal=b.textContent;
    terms=terms.includes(signal)?terms.filter(s=>s!==signal):[...terms,signal];
    field.value=terms.join('，');edit();
  });
  field.oninput=edit;
  field.onkeydown=e=>{if(e.ctrlKey&&e.key==='Enter')infer()};
  $('#clear').onclick=()=>{field.value='';edit();field.focus()};
  $('#infer').onclick=infer;
  load(info.examples[0][1]);
}
init().catch(fail);
