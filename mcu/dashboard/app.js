const $=id=>document.getElementById(id), BLUE='#3567bd', ORANGE='#ce631a', THRESHOLD=Math.log(.45/.55);
const FLASH=256*1024, RAM=64*1024, runs=$('run');
let cached='', current=null, busy=false;
const fmt=(v,p=0)=>v==null||!Number.isFinite(v)?'—':v.toLocaleString('en-US',{maximumFractionDigits:p,minimumFractionDigits:p});
const median=a=>{if(!a.length)return null;const s=[...a].sort((x,y)=>x-y),k=s.length>>1;return s.length%2?s[k]:(s[k-1]+s[k])/2};
const split=s=>({test:'test segments',train:'training segments',all:'all segments'})[s]||s;
function metric(label,num,unit,note,share){
 return '<div class="metric"><label>'+label+'</label><strong>'+num+' <em>'+unit+'</em></strong>'+(share==null?'':'<div class="meter"><i style="width:'+(100*share).toFixed(1)+'%"></i></div>')+'<small>'+note+'</small></div>';
}
function table(title,cols,rows,note=''){
 return '<section class="panel"><div class="panelhead"><h2>'+title+'</h2><span>'+note+'</span></div><table><thead><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></section>';
}
function step(range){const p=10**Math.floor(Math.log10(range/4));return [1,2,2.5,5,10].map(k=>k*p).find(s=>range/s<=5)}
/* points: {x,y,color,tip}; o: {xLabel,xMax,line,lineLabel,legend,empty,zero} */
function scatter(title,points,o){
 const el=document.createElement('section');el.className='panel';
 el.innerHTML='<div class="panelhead"><h2>'+title+'</h2><span>'+(o.legend||[]).map(([t,c])=>'<i class="dot" style="background:'+c+'"></i>'+t).join('')+(o.lineLabel?'<i class="key" style="background:#112d3b"></i>'+o.lineLabel:'')+'</span></div><div class="plot"><svg role="img" aria-label="'+title+'"></svg></div>';
 $('plots').append(el);
 const box=el.lastChild,svg=box.firstChild,w=box.clientWidth,h=svg.clientHeight,L=48,B=h-38,W=w-L-16,T=10;
 if(!points.length){box.insertAdjacentHTML('beforeend','<div class="empty">'+o.empty+'</div>');return}
 const ys=points.map(p=>p.y).concat(o.line??[]);let lo=o.zero?0:Math.min(...ys),hi=Math.max(...ys);
 const st=step(hi-lo||1);lo=Math.floor(lo/st)*st;hi=Math.ceil(hi/st)*st;if(hi===lo)hi+=st;
 const sx=step(o.xMax),x=v=>L+W*v/o.xMax,y=v=>B-(B-T)*(v-lo)/(hi-lo);let out='';
 for(let v=lo;v<=hi+st/2;v+=st)out+='<path stroke="#e3eaef" d="M'+L+' '+y(v)+'h'+W+'"/><text text-anchor="end" x="'+(L-9)+'" y="'+(y(v)+4)+'">'+fmt(v)+'</text>';
 for(let v=0;v<=o.xMax;v+=sx)out+='<text text-anchor="middle" x="'+x(v)+'" y="'+(B+16)+'">'+fmt(v)+'</text>';
 out+='<text text-anchor="middle" x="'+(L+W/2)+'" y="'+(h-3)+'">'+o.xLabel+'</text>';
 for(const p of points)out+='<circle r="3.2" fill="'+p.color+'" fill-opacity=".72" stroke="#fff" stroke-width=".6" cx="'+x(p.x).toFixed(1)+'" cy="'+y(p.y).toFixed(1)+'"/>';
 if(o.line!=null)out+='<path stroke="#112d3b" stroke-width="1.3" d="M'+L+' '+y(o.line)+'h'+W+'"/>';
 svg.innerHTML=out;
 const tip=document.createElement('div');tip.className='tip';tip.hidden=true;box.append(tip);
 box.onpointermove=e=>{
  const b=box.getBoundingClientRect(),mx=e.clientX-b.left,my=e.clientY-b.top;let best=null,d=400;
  for(const p of points){const q=(x(p.x)-mx)**2+(y(p.y)-my)**2;if(q<d){d=q;best=p}}
  tip.hidden=!best;if(!best)return;
  tip.innerHTML=best.tip;tip.style.left=Math.max(110,Math.min(w-110,x(best.x)))+'px';tip.style.top=Math.max(80,y(best.y))+'px';
 };
 box.onpointerleave=()=>tip.hidden=true;
}
function render(s){
 current=s;const m=s.meta,q=s.summary,r=s.rows,n=r.length,board=m.source!=='emulator';
 const options='<option value="">Follow latest</option>'+s.runs.map(a=>'<option value="'+a.key+'">'+a.key.slice(6,8)+'/'+a.key.slice(4,6)+' '+a.key.slice(9,11)+':'+a.key.slice(11,13)+' · '+a.source+' · '+a.precision+' · '+split(a.split)+'</option>').join('');
 if(runs.innerHTML!==options){const old=runs.value;runs.innerHTML=options;runs.value=s.runs.some(a=>a.key===old)?old:''}
 $('subtitle').textContent=(board?'NUCLEO-WL55JC1':'Emulated Cortex-M4 (no timing)')+'   ·   STM32WL55, Cortex-M4, 48 MHz, no floating-point unit   ·   '+(m.precision||'—')+' precision';
 const wrong=r.filter(a=>a[5]!==a[6]).length;
 $('badge').textContent=s.status+(n?' · '+(wrong?wrong+' different decision'+(wrong>1?'s':''):'all decisions match'):'');
 $('badge').className=!n?'':wrong||s.status==='Stopped early'?'warn':'good';
 const ms=r.map(a=>a[7]).filter(v=>v!=null),ram=m.static_ram_bytes+(q.stack_bytes||0);
 $('metrics').innerHTML=metric('Segments tested',fmt(n||null),m.segments?'/ '+fmt(m.segments):'',n?fmt(n-wrong)+' decisions equal the Python model':'Waiting',m.segments?n/m.segments:null)+
  metric('Time per segment',fmt(median(ms),1),'ms','Median'+(ms.length?' · slowest '+fmt(Math.max(...ms),0)+' ms':' · measured on the board only'))+
  metric('Flash',fmt(m.flash_bytes/1024,1),'KB','of 256 KB · model '+fmt(m.model_bytes/1024,1)+' KB',m.flash_bytes/FLASH)+
  metric('RAM',fmt(ram/1024,1),'KB','of 64 KB · '+(q.stack_bytes?'including peak stack':'stack after completion'),ram/RAM);
 $('plots').replaceChildren();
 const tip=a=>'<b>'+a[0]+'</b><br>'+a[2]+' samples · expert label: '+(a[3]?'anomalous':'nominal')+'<br>score '+fmt(a[4],2)+' → '+(a[5]?'anomalous':'nominal')+(a[7]==null?'':' · '+fmt(a[7],1)+' ms');
 scatter('Anomaly score of each segment',r.map((a,i)=>({x:i+1,y:a[4],color:a[3]?ORANGE:BLUE,tip:tip(a)})),{xLabel:'Segment, in order of testing',xMax:Math.max(m.segments||1,5),line:THRESHOLD,lineLabel:'Threshold',legend:[['Labelled nominal',BLUE],['Labelled anomalous',ORANGE]],empty:'Waiting for segments'});
 scatter('Computing time and segment length (ms)',r.filter(a=>a[7]!=null).map(a=>({x:a[2],y:a[7],color:BLUE,tip:tip(a)})),{xLabel:'Samples in the segment',xMax:1040,zero:true,empty:n?'The emulator does not measure time':'Waiting for segments'});
 $('tables').innerHTML=table('Runs',['Run','Precision','Segments','Different decisions','Test F1','Median (ms)','95th percentile (ms)','Slowest (ms)','Flash (KB)','RAM (KB)'],s.runs.map(a=>[(a.source==='board'?'Board':'Emulator')+' · '+split(a.split),a.precision,fmt(a.segments),a.complete?fmt(a.decisions_different_from_reference):'running',fmt(a.test_f1,4),fmt(a.time_ms_median,1),fmt(a.time_ms_p95,1),fmt(a.time_ms_max,1),fmt(a.flash_bytes/1024,1),a.complete?fmt((a.static_ram_bytes+a.stack_bytes)/1024,1):'—']),'compared with the frozen Python model')+
  table('Latest segments',['Segment','Channel','Samples','Score','Decision','Expert label','Same as Python','Time (ms)'],r.slice(-8).reverse().map(a=>[a[0],a[1],fmt(a[2]),fmt(a[4],3),a[5]?'Anomalous':'Nominal',a[3]?'Anomalous':'Nominal',a[5]===a[6]?'Yes':'No',fmt(a[7],1)]));
}
async function refresh(){
 if(busy)return;busy=true;
 try{const res=await fetch('/api?run='+encodeURIComponent(runs.value));if(!res.ok)throw Error();const raw=await res.text();if(raw!==cached){render(JSON.parse(raw));cached=raw}$('watch').textContent='Read-only'}
 catch(e){cached='';$('watch').textContent='Server not reachable'}finally{busy=false}
}
runs.onchange=()=>{cached='';refresh()};
window.onresize=()=>{if(current)render(current)};
refresh();setInterval(()=>{if(!document.hidden)refresh()},1000);
