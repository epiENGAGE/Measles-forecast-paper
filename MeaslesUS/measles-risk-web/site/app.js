'use strict';
const $ = id => document.getElementById(id);
const bins = [0,.0001,.0005,.001,.0025,.005,.01,.02,.05,.10,Infinity];
const binLabels=['0–0.01%','0.01–0.05%','0.05–0.1%','0.1–0.25%','0.25–0.5%','0.5–1%','1–2%','2–5%','5–10%','10%+'];
const palette=['#fff0a6','#fce69b','#f9d47d','#f5bb59','#ef9644','#e77b3e','#db5d3b','#ca4440','#a9334b','#822657'];
const pct=x => x==null?'—':`${(x*100).toFixed(x<.001?4:2)}%`;
const state={timeline:[],idx:0,scenario:'original',metric:'risk',playing:false,timer:null,loaded:null,mapReady:false,geometryReady:false,cache:new Map(),previous:new Map(),sequence:0,frame:null};
function fmt(d){const t=new Date(d);return Number.isNaN(+t)?String(d).slice(0,16):t.toLocaleDateString('en-US',{year:'numeric',month:'short',day:'numeric'});}
function rgb(h){const n=parseInt(h.slice(1),16);return [(n>>16)&255,(n>>8)&255,n&255,255];}
const grey='#e4e7eb', previousColor='#59616e';
let countyMeta=new Map();
let map;
function fixedColor(v){if(v==null||!Number.isFinite(v))return '#666c76';for(let i=0;i<10;i++)if(v<bins[i+1])return palette[i];return palette[9];}
function mappedColors(metric, data){
  const valid=data.filter(r=>r[1]!=null && Number.isFinite(r[1]));
  let ranks;
  if(metric==='percentile'){ranks=valid.slice().sort((a,b)=>b[1]-a[1]);ranks=new Map(ranks.map((r,i)=>[r[0],100*(1-i/Math.max(1,valid.length))]));}
  const maxU=0.05;
  return new Map(data.map(r=>{
    let col;
    if(metric==='risk')col=fixedColor(r[1]);
    else if(metric==='percentile'){const score=ranks.get(r[0]);col=score==null?grey:palette[Math.max(0,Math.min(9,Math.floor(score/10)))];}
    else if(metric==='uncertainty'){const d=(r[5]!=null&&r[4]!=null)?Math.max(0,r[5]-r[4]):null;col=d==null?grey:palette[Math.max(0,Math.min(9,Math.floor(d/maxU*10)))];}
    else {const v=r[3];col=v==null?grey:palette[Math.max(0,Math.min(9,Math.floor(v*10)))];}
    return [r[0],col];
  }));
}
function legend(){const mode=state.metric;let ls=binLabels;
 if(mode==='percentile') ls=Array.from({length:10},(_,i)=>`${i*10}–${(i+1)*10}th`);
 if(mode==='atRisk')ls=Array.from({length:10},(_,i)=>`${i*10}–${(i+1)*10}%`);
 if(mode==='uncertainty')ls=Array.from({length:10},(_,i)=>`${(i*.5).toFixed(1)}–${((i+1)*.5).toFixed(1)} pp`);
 $('legend').innerHTML=ls.map((v,i)=>`<div class="legend-item"><span class="swatch" style="background:${palette[i]}"></span>${v}</div>`).join('');
}
function initMap(){if(typeof maplibregl==='undefined'){ $('mapLoading').textContent='Map library unavailable. Check internet connection.';return;}
 map=new maplibregl.Map({container:'map',style:{version:8,sources:{},layers:[{id:'background',type:'background',paint:{'background-color':'#eaf0f2'}}]},center:[-97,38.5],zoom:3.5,minZoom:2,maxZoom:11,attributionControl:false});
 map.addControl(new maplibregl.NavigationControl({showCompass:false}),'top-right');
 map.on('load',async()=>{try{
  const response=await fetch('data/counties.geojson');if(!response.ok)throw Error('County GeoJSON not found');
  const geo=await response.json();if(!geo.features?.length)throw Error('County geometry is empty');for(const feature of geo.features){const p=feature.properties||{};const code=String(feature.id??p.GEO_ID??'').slice(-5);if(!/^\d{5}$/.test(code))continue;feature.id=code;countyMeta.set(code,p);}
  map.addSource('counties',{type:'geojson',data:geo});
  map.addLayer({id:'county-fill',type:'fill',source:'counties',paint:{'fill-color':['coalesce',['feature-state','color'],grey],'fill-opacity':.88}});
  map.addLayer({id:'county-border',type:'line',source:'counties',paint:{'line-color':'#fff','line-opacity':.75,'line-width':['interpolate',['linear'],['zoom'],3,.13,7,.8]}});
  map.on('click','county-fill',e=>{let f=e.features?.[0];if(!f)return;let key=String(f.id);let r=state.frame?.find(x=>x[0]===key);let p=countyMeta.get(key)||{};let name=r?.[7]||p.NAME||key;let extra=r?.[6]?'Exploratory out-of-panel estimate':'Original analytic panel';let text=`<strong>${escapeHTML(name)} ${escapeHTML(r?.[8]||'')}</strong><br>FIPS: ${key}<br>Weekly first-report probability: ${r?pct(r[1]):'Unavailable'}<br>Risk rank: ${r?.[2]??'—'}<br>At-risk probability: ${r?.[3]!=null?pct(r[3]):'—'}<br>Allocation q05–q95: ${r?.[4]!=null&&r?.[5]!=null?pct(r[4])+' – '+pct(r[5]):'—'}<br>${r?extra:'No displayed estimate for this vintage'}`;
    new maplibregl.Popup({maxWidth:'320px'}).setLngLat(e.lngLat).setHTML(text).addTo(map);
  });
  map.on('mouseenter','county-fill',()=>map.getCanvas().style.cursor='pointer');map.on('mouseleave','county-fill',()=>map.getCanvas().style.cursor='');
  if(!countyMeta.size)throw Error('No valid county FIPS IDs in geometry');state.geometryReady=true;$('mapLoading').style.display='none';if(state.timeline.length)await showFrame();
 }catch(e){$('mapLoading').textContent='Map error: '+e.message;console.error(e);}});
}
function escapeHTML(x){return String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
async function fetchFrame(index,scenario){const t=state.timeline[index];if(!t)return null;const info=t.scenarios?.[scenario];if(!info)return null;const key=`${index}_${scenario}`;if(state.cache.has(key))return state.cache.get(key);
 const response=await fetch(info.file);if(!response.ok)throw new Error('Forecast file unavailable: '+info.file);const data=await response.json();state.cache.set(key,data);
 if(state.cache.size>14)state.cache.delete(state.cache.keys().next().value);return data;
}
async function showFrame(){if(!state.timeline.length)return;const seq=++state.sequence;const t=state.timeline[state.idx];const sa=state.scenario;
 $('vintageDate').textContent=fmt(t.timestamp);$('vintageType').textContent=t.phase==='simulated_precommit'?'SIMULATED · PRE-ARCHIVE':'ACTUAL · JHU COMMIT';$('forecastWeek').textContent='Forecast week ending: '+(t.forecastWeek||'—');$('commitId').textContent=t.phase==='simulated_precommit'?'Historical reconstruction':'Commit: '+String(t.commit).slice(0,12);$('timelineLabel').textContent=fmt(t.timestamp);$('frameCount').textContent=`${state.idx+1} of ${state.timeline.length}`;$('vintage').value=state.idx;
 if(!t.scenarios?.[sa]){$('loadStatus').textContent=`No ${sa} forecast available for this date`;return;}
 try{const data=await fetchFrame(state.idx,sa);if(seq!==state.sequence)return;state.frame=data;
 const colors=mappedColors(state.metric,data);const wanted=new Map();
 for(const [key,color] of colors)wanted.set(key,color);
 if(sa==='original'){
   // For panel counties missing from baseline forecast, preserve distinct previous-case status.
   for(const f of window.panelFips||[])if(!wanted.has(f))wanted.set(f,previousColor);
 }
 if(state.geometryReady){for(const [key,col] of state.previous)if(!wanted.has(key))map.setFeatureState({source:'counties',id:key},{color:grey});
 for(const [key,col] of wanted)if(state.previous.get(key)!==col)map.setFeatureState({source:'counties',id:key},{color:col});
 state.previous=wanted;}
 $('loadStatus').textContent=`${data.length.toLocaleString()} county estimates · ${sa==='original'?'Original fit':'Allocation sensitivity'}`;
 renderRankings(data);
 const next=(state.idx+1)%state.timeline.length;if(t.scenarios?.[sa])fetchFrame(next,sa).catch(()=>{});
 }catch(e){if(seq!==state.sequence)return;$('loadStatus').textContent='Could not load forecasts: '+e.message;console.error(e);}
}
function renderRankings(data){const ranked=data.filter(r=>Number.isFinite(r[1])).slice().sort((a,b)=>b[1]-a[1]).slice(0,20);$('rankTotal').textContent=`Top ${ranked.length} county estimates`;$('rankRows').innerHTML=ranked.map((r,i)=>`<tr><td>${escapeHTML(r[7]||countyMeta.get(r[0])?.NAME||r[0])}</td><td>${escapeHTML(r[8]||'—')}</td><td>${pct(r[1])}</td><td>${r[2]??(i+1)}</td><td>${r[6]?'Exploratory':'Panel'}</td></tr>`).join('')||'<tr><td colspan="5">No predictions available</td></tr>';}
function stop(){state.playing=false;clearInterval(state.timer);state.timer=null;$('play').textContent='▶ Play';}
function play(){if(state.playing){stop();return;}state.playing=true;$('play').textContent='Ⅱ Pause';state.timer=setInterval(()=>{if(state.idx>=state.timeline.length-1){stop();return;}state.idx++;showFrame();},Number($('speed').value));}
function downloadCSV(){const d=state.frame;if(!d)return;const header=['fips','forecast_probability','risk_rank','probability_still_at_risk','lower_q05','upper_q95','excluded_out_of_panel','county','state'];const esc=x=>x==null?'':`"${String(x).replaceAll('"','""')}"`;const csv=[header.join(','),...d.map(r=>r.map(esc).join(','))].join('\n');const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));link.download=`measles_${state.idx+1}_${state.scenario}.csv`;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),2500);}
async function init(){legend();initMap();
 try{const res=await fetch('data/timeline.json');if(!res.ok)throw new Error('Forecast timeline has not been exported');const payload=await res.json();state.timeline=payload.frames||[];if(!state.timeline.length)throw new Error('No historical forecasts found');state.idx=state.timeline.length-1;$('vintage').max=state.idx;
 const shapes=await fetch('data/counties.csv').then(r=>r.text());const lines=shapes.trim().split(/\r?\n/);const header=lines[0].split(',');let col=header.findIndex(x=>['fips','FIPS','location_id'].includes(x.trim().replaceAll('"','')));if(col!==-1)window.panelFips=new Set(lines.slice(1).map(x=>String(x.split(',')[col]).replaceAll('"','').padStart(5,'0')));
 $('loadStatus').textContent=`${state.timeline.length} forecast vintages available`;await showFrame();
 }catch(e){$('loadStatus').textContent='Setup needed: '+e.message;$('vintageDate').textContent='Run data exporter first';console.warn(e);}
 $('scenario').addEventListener('change',e=>{state.scenario=e.target.value;showFrame();});$('metric').addEventListener('change',e=>{state.metric=e.target.value;legend();showFrame();});$('vintage').addEventListener('input',e=>{state.idx=Number(e.target.value);showFrame();});$('previous').addEventListener('click',()=>{stop();state.idx=Math.max(0,state.idx-1);showFrame();});$('next').addEventListener('click',()=>{stop();state.idx=Math.min(state.timeline.length-1,state.idx+1);showFrame();});$('play').addEventListener('click',play);$('speed').addEventListener('change',()=>{if(state.playing){stop();play();}});$('download').addEventListener('click',downloadCSV);
}
init();
