/* My Reads bookshelf for danvatterott.com
   Usage: <div id="reads-shelf" data-src="URL"></div>, then load d3 v7 and this file.
   data-src can be the Google Sheet published as CSV (File > Share > Publish to web > CSV)
   or a books.json file. Needs these sheet columns: Year, Month, Day, End Year, End Month,
   End Day, Headline, Text, Media, Media Caption, Genre, Subgenre, Color Group, Pages (approx.). */
(function(){
const root=document.getElementById('reads-shelf');
if(!root||!window.d3)return;

// Solarized accents — the same palette as the code blocks on the site.
// ink = text color that reads best on that fill.
const GROUPS=[
  ['Epic fantasy','#6c71c4','#fff'],
  ['Other fantasy','#d33682','#fff'],
  ['Science fiction','#268bd2','#002b36'],
  ['Horror','#dc322f','#fff'],
  ['Literary, historical & mystery','#b58900','#002b36'],
  ['True stories & ideas','#859900','#002b36'],
  ['Data science & ML','#cb4b16','#fff'],
  ['Programming','#2aa198','#002b36']];
const FILL=new Map(GROUPS.map(g=>[g[0],g[1]])),INK=new Map(GROUPS.map(g=>[g[0],g[2]]));
const fill=b=>FILL.get(b.g)||'#93a1a1',ink=b=>INK.get(b.g)||'#002b36';
const MIN_AUTHOR=4; // authors with this many books get initials + a thread automatically
const ALWAYS=['J.K. Rowling','Terry Pratchett']; // always highlighted, even below MIN_AUTHOR (must match Media Caption exactly)

const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const day=s=>{const[y,m,d]=s.split('-').map(Number);return new Date(y,m-1,d)};
const fmt=d=>d.toLocaleDateString(undefined,{month:'short',day:'numeric',year:'numeric'});
const doy=d=>(d-new Date(d.getFullYear(),0,1))/864e5;
const ylen=y=>(new Date(y+1,0,1)-new Date(y,0,1))/864e5;
const k=n=>n>=1000?(n/1000).toFixed(n>=10000?0:1).replace(/\.0$/,'')+'k':String(Math.round(n));
const ini=a=>{const w=a.replace(/[^A-Za-z .]/g,'').split(/[ .]+/).filter(Boolean);return(w[0][0]+(w.length>1?w.at(-1)[0]:'')).toUpperCase()};
const pad=n=>String(+n||1).padStart(2,'0');

function fromRow(r){
  if(!r.Headline||!r.Year)return null;
  const s=`${r.Year}-${pad(r.Month)}-${pad(r.Day)}`;
  let e=r['End Year']?`${r['End Year']}-${pad(r['End Month'])}-${pad(r['End Day'])}`:s;if(e<s)e=s;
  const t=(r.Text||'').split(' | ')[0].trim();
  return{t:r.Headline.trim(),a:(r['Media Caption']||'').trim(),s,e,c:(r.Media||'').trim(),
    d:t.length>240?t.slice(0,240)+'…':t,g:r['Color Group'],gn:r.Genre,sub:r.Subgenre,p:+(r['Pages (approx.)']||r.Pages||0)};
}

let books=[],segs=[],years=[],lanes=new Map(),ypages=new Map(),TOP=[],TOPSET=new Set();
let sel=null,selA=null,only=null,q='',lastW=0;

root.classList.add('rs');
root.innerHTML=`<p class="rs-sum">Loading books…</p>
<div class="rs-row rs-lg"></div>
<div class="rs-row rs-ak"></div>
<input type="search" placeholder="Search title, author or genre" aria-label="Search title, author or genre">
<p class="rs-tally" aria-live="polite" hidden></p>
<svg role="img" aria-label="Bookshelf chart of books read by year"></svg>
<section class="rs-card"><p class="rs-hint">Tap a spine to see the book and trace its author.</p></section>`;
const $=s=>root.querySelector(s);

function prep(){
  books.forEach((b,i)=>{
    const s=day(b.s),e=day(b.e),days=(e-s)/864e5+1;
    for(let y=s.getFullYear();y<=e.getFullYear();y++){
      const a=y===s.getFullYear()?doy(s):0,z=y===e.getFullYear()?doy(e)+1:ylen(y);
      segs.push({i,y,a:a/ylen(y),z:z/ylen(y),cont:y>s.getFullYear(),pg:b.p*(z-a)/days}); // pages split by days read in each year
    }
  });
  years=[...new Set(segs.map(s=>s.y))].sort((a,b)=>b-a);
  for(const y of years){
    const ys=segs.filter(s=>s.y===y).sort((p,r)=>p.a-r.a),ends=[];
    for(const s of ys){let l=ends.findIndex(e=>e<=s.a+1e-4);if(l<0){l=ends.length;ends.push(0)}ends[l]=s.z;s.lane=l}
    lanes.set(y,ends.length);ypages.set(y,d3.sum(ys,s=>s.pg));
  }
  const ac=d3.rollup(books,v=>v.length,b=>b.a);
  TOP=[...ac].filter(([a,n])=>n>=MIN_AUTHOR||ALWAYS.includes(a)).sort((p,r)=>r[1]-p[1]).map(([a])=>a);TOPSET=new Set(TOP);
  return ac;
}

function draw(){
  const svg=d3.select(root).select('svg'),W=svg.node().clientWidth;
  if(!W||W===lastW)return;lastW=W;
  const narrow=W<560,L=narrow?58:92,R=4,LH=narrow?16:20,gap=3,top=22,CW=narrow?15:19;
  const x=d3.scaleLinear([0,1],[L,W-R]),maxP=d3.max(years,y=>ypages.get(y));
  let y0=top;const rows=years.map(y=>{const h=Math.max(74,lanes.get(y)*(LH+gap)+8);const r={y,t:y0,h};y0+=h+24;return r});
  svg.attr('height',y0).attr('viewBox',`0 0 ${W} ${y0}`).selectAll('*').remove();
  const mon=d3.range(12).map(m=>({m,f:doy(new Date(2023,m,1))/365}));
  svg.append('g').selectAll('text').data(mon.filter((d,i)=>!narrow||i%3===0)).join('text').attr('class','mo')
    .attr('x',d=>x(d.f)+2).attr('y',14).text(d=>new Date(2023,d.m,1).toLocaleDateString(undefined,{month:'short'}));
  const g=svg.append('g').selectAll('g').data(rows).join('g').attr('class','row').attr('transform',r=>`translate(0,${r.t})`);
  g.selectAll('line').data(mon).join('line').attr('class','grid').attr('x1',d=>x(d.f)).attr('x2',d=>x(d.f)).attr('y1',0).attr('y2',function(){return d3.select(this.parentNode).datum().h});
  g.append('rect').attr('class','plank').attr('x',L).attr('width',W-L-R).attr('y',r=>r.h-6).attr('height',6).attr('rx',2);
  // Year label, counts, and a pages bar: length = pages that year, segments = genre share of pages
  g.append('text').attr('class','yr').attr('x',0).attr('y',20).text(r=>r.y);
  // Counts and bar are filled in by yrs(), which switches them to the current selection.
  g.each(r=>{r.narrow=narrow;r.bw=(L-12)*ypages.get(r.y)/maxP});
  g.append('text').attr('class','cnt cb').attr('x',0).attr('y',37);
  g.append('text').attr('class','cnt cp').attr('x',0).attr('y',52);
  g.append('g').attr('class','gb');
  g.append('rect').attr('class','selbar').attr('x',0).attr('y',58).attr('height',6).attr('width',0);
  g.each(function(r){
    const ys=segs.filter(s=>s.y===r.y),bw=r.bw;let acc=0;
    for(const[gname,col]of GROUPS){const pg=d3.sum(ys.filter(s=>books[s.i].g===gname),s=>s.pg);if(!pg)continue;const w=bw*pg/ypages.get(r.y);
      d3.select(this).select('.gb').append('rect').attr('x',acc).attr('y',58).attr('width',w).attr('height',6).attr('fill',col).append('title').text(`${gname}: ~${Math.round(pg).toLocaleString()} pages`);acc+=w}
  });
  const sp=g.selectAll('g.sp').data(r=>segs.filter(s=>s.y===r.y).map(s=>({...s,h:r.h}))).join('g').attr('class','sp')
    .attr('tabindex',0).attr('role','button').attr('aria-label',s=>`${books[s.i].t} by ${books[s.i].a}`)
    .attr('transform',s=>`translate(${x(s.a)},${s.h-8-(s.lane+1)*(LH+gap)})`);
  const sw=s=>Math.max(3,x(s.z)-x(s.a)-1),top4=s=>TOPSET.has(books[s.i].a);
  sp.append('rect').attr('width',sw).attr('height',LH).attr('rx',2).attr('fill',s=>fill(books[s.i]));
  const cp=sp.filter(top4);
  cp.append('rect').attr('class','cap').attr('width',s=>Math.min(CW,sw(s))).attr('height',LH).attr('rx',2);
  cp.append('text').attr('class','ini').attr('x',CW/2).attr('y',LH/2+3).attr('text-anchor','middle').text(s=>sw(s)>=CW+6?ini(books[s.i].a):'');
  sp.append('title').text(s=>`${books[s.i].t} — ${books[s.i].a}`);
  sp.append('text').attr('x',s=>top4(s)?CW+4:4).attr('y',LH/2+4).attr('fill',s=>ink(books[s.i])).text(s=>{
    const w=sw(s)-6-(top4(s)?CW:0),t=books[s.i].t.replace(/\s*\(.*\)$/,'').replace(/:.*/,'');
    if(w<24)return'';const n=Math.floor(w/6.2);return t.length>n?t.slice(0,Math.max(1,n-1))+'…':t;
  });
  // Author threads
  const pos=new Map();
  sp.each(s=>{if(s.cont)return;const r=rows.find(r=>r.y===s.y);pos.set(s.i,[x(s.a)+Math.min(CW,sw(s))/2,r.t+s.h-8-(s.lane+1)*(LH+gap)+LH/2])});
  const th=TOP.map(a=>({a,pts:books.map((b,i)=>i).filter(i=>books[i].a===a).sort((p,r)=>books[p].s<books[r].s?-1:1).map(i=>pos.get(i)).filter(Boolean)}));
  const ln=d3.line().curve(d3.curveBumpY);
  svg.insert('g','g').attr('class','thr').selectAll('path').data(th).join('path').attr('d',d=>ln(d.pts));
  const on=svg.append('g').attr('class','thr-on');
  on.selectAll('path').data(th).join('path').attr('d',d=>ln(d.pts));
  on.selectAll('circle').data(th.flatMap(d=>d.pts.map(p=>({a:d.a,p})))).join('circle').attr('cx',d=>d.p[0]).attr('cy',d=>d.p[1]).attr('r',2.5);
  sp.on('click',(e,s)=>pick(s.i)).on('keydown',(e,s)=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();pick(s.i)}});
  style();
}

function style(){
  const R=d3.select(root);
  R.selectAll('.thr-on path,.thr-on circle').classed('on',d=>d.a===selA);
  root.querySelectorAll('.rs-ak button').forEach(x=>x.setAttribute('aria-pressed',x.dataset.a===selA));
  root.querySelectorAll('.rs-lg button').forEach(x=>x.setAttribute('aria-pressed',x.dataset.g===only));
  R.selectAll('.sp').classed('dim',s=>!match(books[s.i])).classed('on',s=>s.i===sel);
  tally();yrs();
}

// Per-year breakdown in each row's labels: the whole year, or just the selection.
function yrs(){
  const on=!!(only||selA||q);
  d3.select(root).selectAll('g.row').each(function(r){
    const row=d3.select(this),ys=segs.filter(s=>s.y===r.y),n=ys.filter(s=>!s.cont).length,pg=ypages.get(r.y);
    const m=on?ys.filter(s=>match(books[s.i])):ys,mn=m.filter(s=>!s.cont).length,mp=d3.sum(m,s=>s.pg);
    const bk=(a,b)=>r.narrow?(on?`${a}/${b} bks`:`${a} bks`):(on?`${a} of ${b} book${b===1?'':'s'}`:`${a} book${a===1?'':'s'}`);
    row.classed('sel',on).classed('none',on&&!mp);
    row.select('.cb').text(bk(mn,n));
    row.select('.cp').text(`${k(mp)} ${r.narrow?'pp':'pages'}`);
    row.select('.selbar').attr('width',on?r.bw*mp/pg:0).attr('fill',only?FILL.get(only):'var(--trace)')
      .selectAll('title').data(on?[0]:[]).join('title').text(`~${Math.round(mp).toLocaleString()} of ~${Math.round(pg).toLocaleString()} pages`);
  });
}
function match(b){return!((selA&&b.a!==selA)||(only&&b.g!==only)||(q&&!(b.t+' '+b.a+' '+b.sub+' '+b.gn).toLowerCase().includes(q)))}

// Books and pages for whatever genre, author or search is selected.
function tally(){
  const t=$('.rs-tally');
  if(!only&&!selA&&!q){t.hidden=true;return}
  const m=books.filter(match),pg=d3.sum(m,b=>b.p),all=d3.sum(books,b=>b.p);
  // e.g. "Epic fantasy by Brandon Sanderson", "Brandon Sanderson", "Matching “dune”"
  let what=[only&&esc(only),selA&&(only?'by ':'')+esc(selA)].filter(Boolean).join(' ');
  if(q)what=what?`${what} matching “${esc(q)}”`:`Matching “${esc(q)}”`;
  t.hidden=false;
  if(!m.length){t.innerHTML=`${what}: no books.`;return}
  const ys=d3.extent(m,b=>+b.s.slice(0,4)),pct=all?Math.round(100*pg/all):0;
  t.innerHTML=`${what}: <b>${m.length}</b> book${m.length>1?'s':''} · about <b>${Math.round(pg).toLocaleString()}</b> pages`+
    ` · ${pct<1&&pg?'under 1':pct}% of all the pages I've read · ${ys[0]===ys[1]?ys[0]:ys[0]+'–'+ys[1]}`;
}

function au(a){
  const mine=books.filter(b=>b.a===a);if(mine.length<2)return'';const ys=mine.map(b=>+b.s.slice(0,4));
  return`<div class="rs-au">Tracing ${mine.length} books by ${esc(a)} · ${Math.min(...ys)}–${Math.max(...ys)} · ~${d3.sum(mine,b=>b.p).toLocaleString()} pages <button type="button">Clear</button></div>`;
}
function clear(){selA=null;sel=null;style();$('.rs-card').innerHTML='<p class="rs-hint">Tap a spine to see the book and trace its author.</p>'}

function pick(i){
  const b=books[i];selA=(sel===i&&selA===b.a)?null:b.a;sel=i;style();
  const c=$('.rs-card'),s=day(b.s),e=day(b.e),n=Math.round((e-s)/864e5)+1;
  c.style.setProperty('--c',fill(b));
  c.innerHTML=`<article><div class="rs-cov">${esc(b.t)}</div><div><h3>${esc(b.t)}</h3><div class="rs-meta">${esc(b.a)} · ${esc(b.gn)} › ${esc(b.sub)}${b.p?` · ~${b.p.toLocaleString()} pages`:''}<br>${fmt(s)} → ${fmt(e)} · ${n} day${n>1?'s':''}</div><p>${esc(b.d)}</p>${au(b.a)}</div></article>`;
  c.querySelector('.rs-au button')?.addEventListener('click',clear);
  if(b.c){const cv=c.querySelector('.rs-cov'),img=new Image();img.alt='';img.referrerPolicy='no-referrer';img.onload=()=>{cv.textContent='';cv.appendChild(img)};img.src=b.c}
}

function start(data){
  books=data.filter(Boolean).sort((p,r)=>p.s<r.s?-1:1);
  const ac=prep();
  const total=d3.sum(books,b=>b.p),ys=d3.extent(books,b=>+b.s.slice(0,4));
  $('.rs-sum').innerHTML=`<b>${books.length}</b> books and about <b>${Math.round(total/1000)*1000>0?(Math.round(total/1000)*1000).toLocaleString():total}</b> pages, ${ys[0]}–${ys[1]}. Each shelf is a year from January to December, and each spine spans the days I was reading that book.`;
  const gc=d3.rollup(books,v=>v.length,b=>b.g);
  $('.rs-lg').innerHTML=GROUPS.filter(([n])=>gc.get(n)).map(([n,c])=>`<button type="button" data-g="${esc(n)}" aria-pressed="false" style="--c:${c}"><i></i>${esc(n)} <small>${gc.get(n)}</small></button>`).join('');
  $('.rs-ak').innerHTML='<span>Authors I keep returning to:</span>'+TOP.map(a=>`<button type="button" data-a="${esc(a)}" aria-pressed="false"><b>${esc(ini(a))}</b>${esc(a.split(' ').at(-1))} ${ac.get(a)}</button>`).join('');
  $('.rs-lg').addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;only=only===b.dataset.g?null:b.dataset.g;style()});
  $('.rs-ak').addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;selA=selA===b.dataset.a?null:b.dataset.a;sel=null;style()});
  $('input').addEventListener('input',e=>{q=e.target.value.trim().toLowerCase();style()});
  draw();
  new ResizeObserver(draw).observe(root.querySelector('svg'));
}

// data-src: where to read books (the sheet's published CSV, or a books.json).
// data-fallback: used if data-src fails or comes back empty (e.g. Google is down).
const load=u=>(/\.json($|\?)/.test(u)?d3.json(u):d3.csv(u).then(rows=>rows.map(fromRow)))
  .then(d=>{if(!d||!d.filter(Boolean).length)throw new Error('no books in '+u);return d});
const src=root.dataset.src||'books.json',fb=root.dataset.fallback;
load(src).catch(err=>{if(!fb||fb===src)throw err;console.warn('My Reads: using fallback,',err);return load(fb)})
  .then(start).catch(()=>{$('.rs-sum').textContent='Could not load the reading list.'});
})();
