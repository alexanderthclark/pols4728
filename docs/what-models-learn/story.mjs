import {recapChapter} from './recap.mjs';
import {attentionChapter} from './attention.mjs';
import {representationChapter,saeChapter} from './representations.mjs';
import {evidenceChapter} from './evidence.mjs';
import {clamp,tex,esc} from './shared.mjs';

const chapters=[recapChapter,attentionChapter,representationChapter,saeChapter,evidenceChapter];
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
const small=matchMedia('(max-width: 760px)');
const sourcesHTML=sources=>(sources||[]).map(s=>`<a href="${esc(s.url)}">${esc(s.label)}</a>`).join('');
const links=[...document.querySelectorAll('.chapter-nav a')];
const states=chapters.map(chapter=>{
  const section=document.getElementById(chapter.id);
  const get=name=>section.querySelector(`[data-field="${name}"]`);
  return {chapter,section,get,svg:get('diagram'),last:-1,lastMobile:null,lastDrawKey:null};
});
let scheduled=false,activeId='';
document.documentElement.classList.add('js');
document.querySelectorAll('[data-scene-link]').forEach(link=>{
  link.href=`#scene-${link.dataset.sceneLink}`;
});

function layoutSceneAnchors(){
  const navHeight=document.querySelector('.chapter-nav').getBoundingClientRect().height;
  const viewHeight=innerHeight-navHeight;
  for(const {chapter,section} of states){
    const range=Math.max(1,section.getBoundingClientRect().height-viewHeight);
    section.querySelectorAll('[data-scene-index]').forEach(anchor=>{
      // Contents links arrive in the readable hold of the named scene.
      const progress=(Number(anchor.dataset.sceneIndex)+.76)/chapter.scenes.length;
      anchor.style.top=`${progress*range}px`;
    });
  }
}

function render(){
  scheduled=false;
  const navHeight=document.querySelector('.chapter-nav').getBoundingClientRect().height;
  const viewHeight=innerHeight-navHeight;
  let visible='';
  for(const state of states){
    const {chapter,section,get,svg}=state;
    const r=section.getBoundingClientRect();
    const range=Math.max(1,r.height-viewHeight);
    const total=clamp((navHeight-r.top)/range)*chapter.scenes.length;
    const index=Math.min(chapter.scenes.length-1,Math.floor(total));
    const local=clamp(total-index);
    const scene=chapter.scenes[index];
    // The first 60% transforms the diagram; the remainder holds it for reading.
    // Reduced motion displays the completed state at the same scene thresholds.
    const t=reduced.matches?1:clamp(local/.6);
    const mobile=small.matches;
    const inView=r.top<innerHeight&&r.bottom>navHeight;
    if(r.top<=navHeight+2&&r.bottom>navHeight+viewHeight*.45) visible=chapter.id;
    if(state.last!==index){
      const context=scene.ideaNumber?`Big idea ${scene.ideaNumber} of 9`:(scene.paper||'');
      get('context').textContent=context;
      get('context').hidden=!context;
      get('title').textContent=scene.title;
      get('body').textContent=scene.body;
      get('equation').innerHTML=scene.formula?tex(scene.formula,true):'';
      get('equation').hidden=!scene.formula;
      get('detail').textContent=scene.detail||'';
      get('detail').hidden=!scene.detail;
      get('sources').innerHTML=sourcesHTML(scene.sources);
      get('notes').href=`./reading.html#reading-${scene.id}`;
      get('counter').textContent=`${index+1} / ${chapter.scenes.length}`;
      svg.setAttribute('aria-label',scene.visual);
      section.dataset.sceneId=scene.id;
      section.dataset.scene=String(index);
      state.last=index;
    }
    if(inView||state.lastMobile!==mobile){
      // Holds and reduced motion keep the same geometry across many scroll frames.
      // Preserve its DOM while progress and narration continue to track scrolling.
      const drawKey=`${index}:${t}:${mobile}:${reduced.matches}`;
      if(state.lastDrawKey!==drawKey){
        const ctx={mobile,reducedMotion:reduced.matches,width:mobile?420:720,height:mobile?400:480};
        svg.setAttribute('viewBox',`0 0 ${ctx.width} ${ctx.height}`);
        svg.innerHTML=scene.draw(t,ctx);
        state.lastDrawKey=drawKey;
      }
      // Subtle text arrival tracks scroll position, never a timer.
      get('narration').style.opacity=reduced.matches?'1':String(.8+.2*clamp(local/.15));
      get('narration').style.transform=reduced.matches?'none':`translateY(${4*(1-clamp(local/.16))}px)`;
      section.dataset.phase=t.toFixed(4);
      state.lastMobile=mobile;
    }
    get('progress').style.transform=`scaleX(${clamp(total/chapter.scenes.length)})`;
  }
  if(visible!==activeId){
    links.forEach(link=>{
      const current=link.hash===`#${visible}`;
      if(current)link.setAttribute('aria-current','true');else link.removeAttribute('aria-current');
    });
    activeId=visible;
  }
}
function schedule(){if(!scheduled){scheduled=true;requestAnimationFrame(render)}}
addEventListener('scroll',schedule,{passive:true});
addEventListener('resize',()=>{layoutSceneAnchors();schedule();});
reduced.addEventListener('change',schedule);
small.addEventListener('change',schedule);
addEventListener('hashchange',schedule);
addEventListener('pageshow',schedule);
layoutSceneAnchors();
render();
// Deep links are aligned after enhancement establishes the scroll lengths.
if(location.hash){const target=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(target)requestAnimationFrame(()=>target.scrollIntoView({block:'start'}));}
